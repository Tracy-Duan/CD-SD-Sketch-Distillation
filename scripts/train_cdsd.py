import os
"""SCI Phase 2/3 Core Trainer: Cross-Resolution & Cross-Domain Sketch Distillation (CD-SD).
Supports:
  - Pure supervised baseline (E0)
  - GPU Morphology & Affine Sketch Augmentation (E1)
  - Offline CLIP Teacher Logit KD (E2)
  - Offline CLIP Teacher 512-d Visual Feature Alignment (E3)
  - CLIP Multi-Prompt Text-Prototype Alignment (TPA, InfoNCE over 125 text anchors) (E4: Full CD-SD)
  - Few-shot TU-Berlin subsampling (--tu-shots 5/10/20) for Phase 3 Table 3
  - Multi-seed reproducibility (--seed 6302/2025/42)
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ORIG_ROOT = Path(os.environ.get('DOODLE_ROOT', Path(__file__).resolve().parent.parent / 'data_prep'))
SCI_ROOT = Path(os.environ.get('CDSD_ROOT', Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ORIG_ROOT))

from train import CATS, SEED, splits
from train_scale import as_uint8
from train_research import SketchResNet, gpu_sketch_augment


class StudentWithProjector(nn.Module):
    """Lightweight 28x28 SketchResNet with training-only 384->512 semantic projector for CLIP KD & TPA."""

    def __init__(self, num_classes: int = 125, width: int = 64, dropout: float = 0.25, proj_dim: int = 512):
        super().__init__()
        self.backbone = SketchResNet(num_classes=num_classes, width=width, dropout=dropout)
        feat_dim = width * 6
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, proj_dim, bias=False),
            nn.BatchNorm1d(proj_dim),
            nn.SiLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor, return_feat: bool = False):
        h = self.backbone.stem(x)
        h = self.backbone.stage1(h)
        h = self.backbone.stage2(h)
        h = self.backbone.stage3(h)
        h = self.backbone.stage4(h)
        pooled = F.adaptive_avg_pool2d(h, 1).flatten(1)
        logits = self.backbone.fc(self.backbone.drop(pooled))
        if not return_feat:
            return logits
        v = F.normalize(self.projector(pooled), dim=-1)
        return logits, v


@torch.inference_mode()
def evaluate_split(model: StudentWithProjector, x_cpu: torch.Tensor, y_cpu: torch.Tensor, device: torch.device, tta: bool = False):
    model.eval()
    n = len(y_cpu)
    preds, top3_ok = [], 0
    for i in range(0, n, 512):
        xb = x_cpu[i:i + 512].to(device, non_blocking=True)
        yb = y_cpu[i:i + 512].to(device, non_blocking=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            logits = model(xb)
            if tta:
                logits = 0.5 * (logits.softmax(-1) + model(torch.flip(xb, dims=[-1])).softmax(-1))
        preds.append(logits.argmax(-1).cpu())
        top3_ok += (logits.topk(3, dim=-1).indices == yb[:, None]).any(1).sum().item()
    p = torch.cat(preds)
    cm = torch.bincount(y_cpu * len(CATS) + p, minlength=len(CATS) ** 2).reshape(len(CATS), -1).numpy()
    d = 2.0 * cm.diagonal()
    denom = cm.sum(0) + cm.sum(1)
    f1 = float(np.divide(d, denom, out=np.zeros_like(d, dtype=float), where=denom > 0).mean())
    return {
        'n': int(n),
        'top1': round(float((p == y_cpu).float().mean()) * 100.0, 2),
        'top3': round(float(top3_ok / n) * 100.0, 2),
        'macro_f1': round(f1 * 100.0, 2),
    }


def run_experiment(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True

    out_dir = SCI_ROOT / 'experiments' / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load base splits from doodle_project (exact same 105k QD + 7k TU) & verify SHA-256
    import os
    old_cwd = os.getcwd()
    os.chdir(ORIG_ROOT)
    try:
        ds = splits()
        ref = json.loads((ORIG_ROOT / 'result' / 'metrics-10k.json').read_text(encoding='utf-8'))
    finally:
        os.chdir(old_cwd)

    cur_hashes = {
        f'{k}/{s}': hashlib.sha256(as_uint8(x).tobytes()).hexdigest()
        for k, z in ds.items() for s, (x, _) in z.items() if s in ('val', 'test')
    }
    assert cur_hashes == ref['holdout_tensor_payload_sha256'], 'Holdout SHA-256 mismatch!'

    # 2. Load offline Phase 1 CLIP teacher cache
    cache_dir = SCI_ROOT / 'phase1_cache'
    proto_pack = torch.load(cache_dir / 'text_prototypes.pt', map_location=device, weights_only=True)
    text_prototypes = F.normalize(proto_pack['prototypes'].float().to(device), dim=-1)  # [125, 512]

    t_qd_logits = np.load(cache_dir / 'teacher_qd_train_logits.npy')  # [105000, 125] fp16
    t_qd_feats = np.load(cache_dir / 'teacher_qd_train_feats.npy')    # [105000, 512] fp16
    t_tu_logits = torch.from_numpy(np.load(cache_dir / 'teacher_tu_train_logits.npy')).float().to(device)
    t_tu_feats = F.normalize(torch.from_numpy(np.load(cache_dir / 'teacher_tu_train_feats.npy')).float().to(device), dim=-1)

    qd_x_cpu, qd_y_cpu = ds['quick']['train']
    tu_x_all, tu_y_all = ds['tu']['train']

    # Optional few-shot subsampling of TU-Berlin training set (for Phase 3 Table 3)
    if args.tu_shots > 0:
        rng_fs = np.random.default_rng(args.seed)
        keep_ids = []
        y_np = tu_y_all.numpy()
        for c in range(len(CATS)):
            c_ids = np.where(y_np == c)[0]
            rng_fs.shuffle(c_ids)
            keep_ids.extend(c_ids[:args.tu_shots].tolist())
        keep_t = torch.tensor(keep_ids, dtype=torch.long)
        tu_x_gpu = tu_x_all[keep_t].to(device)
        tu_y_gpu = tu_y_all[keep_t].to(device)
        t_tu_logits = t_tu_logits[keep_t.to(device)]
        t_tu_feats = t_tu_feats[keep_t.to(device)]
    else:
        tu_x_gpu = tu_x_all.to(device)
        tu_y_gpu = tu_y_all.to(device)

    # 3. Build Student model
    model = StudentWithProjector(num_classes=len(CATS), width=args.width, dropout=args.dropout).to(device)
    n_infer_params = sum(p.numel() for p in model.backbone.parameters())

    nt = round(args.batch_size * args.tu_ratio)
    nq = args.batch_size - nt
    steps_per_ep = math.ceil(len(qd_y_cpu) / nq)
    total_steps = steps_per_ep * args.epochs
    warmup_steps = min(steps_per_ep, 300)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / max(1, warmup_steps) if s < warmup_steps
        else 0.005 + 0.995 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))
    )

    rng = np.random.default_rng(args.seed)
    best_val, best_ep = -1.0, 0
    best_path = out_dir / 'best.pt'
    history = []
    t0 = time.monotonic()

    print(
        f"\n=== [{args.name}] seed={args.seed} | aug={args.use_aug} | "
        f"lam_kl={args.lam_kl} | lam_feat={args.lam_feat} | lam_tpa={args.lam_tpa} | tu_shots={args.tu_shots or 'all(56)'} ===",
        flush=True,
    )

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(qd_y_cpu))
        run_loss, nb = 0.0, 0

        for start in range(0, len(perm), nq):
            idx = perm[start:start + nq]
            cur_nq = len(idx)
            cur_nt = nt if cur_nq == nq else max(1, round(cur_nq * args.tu_ratio / (1.0 - args.tu_ratio)))

            qx = qd_x_cpu[idx].to(device, non_blocking=True)
            qy = qd_y_cpu[idx].to(device, non_blocking=True)
            ti = torch.randint(len(tu_y_gpu), (cur_nt,), device=device)
            tx = tu_x_gpu[ti]
            ty = tu_y_gpu[ti]

            if args.use_aug:
                qx = gpu_sketch_augment(qx, max_deg=15.0, scale_range=(0.86, 1.14), shift_frac=0.08, shear_deg=8.0, morph_p=0.35, cutout_p=0.20)
                tx = gpu_sketch_augment(tx, max_deg=18.0, scale_range=(0.82, 1.18), shift_frac=0.10, shear_deg=10.0, morph_p=0.45, cutout_p=0.30)

            x = torch.cat((qx, tx), dim=0)
            y = torch.cat((qy, ty), dim=0)

            need_kd = (args.lam_kl > 0) or (args.lam_feat > 0)
            if need_kd:
                t_lg = torch.cat((torch.from_numpy(t_qd_logits[idx]).float().to(device, non_blocking=True), t_tu_logits[ti]), dim=0)
                t_ft = torch.cat((F.normalize(torch.from_numpy(t_qd_feats[idx]).float().to(device, non_blocking=True), dim=-1), t_tu_feats[ti]), dim=0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                if (args.lam_feat > 0) or (args.lam_tpa > 0):
                    logits, v_s = model(x, return_feat=True)
                else:
                    logits = model(x, return_feat=False)
                    v_s = None

                loss = F.cross_entropy(logits, y, label_smoothing=args.label_smoothing)

                if args.lam_kl > 0:
                    T = args.temp
                    loss_kl = F.kl_div(
                        F.log_softmax(logits.float() / T, dim=-1),
                        F.softmax(t_lg / T, dim=-1),
                        reduction='batchmean',
                    ) * (T * T)
                    loss = loss + args.lam_kl * loss_kl

                if args.lam_feat > 0:
                    loss_feat = (1.0 - F.cosine_similarity(v_s.float(), t_ft, dim=-1)).mean()
                    loss = loss + args.lam_feat * loss_feat

                if args.lam_tpa > 0:
                    tpa_logits = (v_s.float() @ text_prototypes.T) / args.tpa_temp
                    loss_tpa = F.cross_entropy(tpa_logits, y)
                    loss = loss + args.lam_tpa * loss_tpa

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            run_loss += loss.item()
            nb += 1

        if ep % 5 == 0 or ep >= args.epochs - 3:
            vq = evaluate_split(model, ds['quick']['val'][0], ds['quick']['val'][1], device, tta=False)
            vt = evaluate_split(model, ds['tu']['val'][0], ds['tu']['val'][1], device, tta=False)
            vscore = 0.5 * (vq['top1'] + vt['top1'])
            mark = ''
            if vscore > best_val:
                best_val, best_ep = vscore, ep
                torch.save(model.state_dict(), best_path)
                mark = ' *BEST*'
            history.append({'epoch': ep, 'loss': round(run_loss / nb, 4), 'val_qd': vq['top1'], 'val_tu': vt['top1']})
            print(f"  Ep {ep:02d}/{args.epochs} | loss={run_loss/nb:.4f} | QD val={vq['top1']:.2f}% | TU val={vt['top1']:.2f}% | {time.monotonic()-t0:.1f}s{mark}", flush=True)

    # Final evaluation on locked holdout TEST sets
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_std = {
        'quick': evaluate_split(model, ds['quick']['test'][0], ds['quick']['test'][1], device, tta=False),
        'tu': evaluate_split(model, ds['tu']['test'][0], ds['tu']['test'][1], device, tta=False),
    }
    test_tta = {
        'quick': evaluate_split(model, ds['quick']['test'][0], ds['quick']['test'][1], device, tta=True),
        'tu': evaluate_split(model, ds['tu']['test'][0], ds['tu']['test'][1], device, tta=True),
    }
    elapsed = round(time.monotonic() - t0, 1)
    print(
        f"  -> TEST [Std] QD={test_std['quick']['top1']:.2f}% (top3 {test_std['quick']['top3']:.2f}%) | "
        f"TU={test_std['tu']['top1']:.2f}% (top3 {test_std['tu']['top3']:.2f}%)  ||  "
        f"[TTA] QD={test_tta['quick']['top1']:.2f}% | TU={test_tta['tu']['top1']:.2f}% ({elapsed}s)",
        flush=True,
    )

    report = {
        'name': args.name,
        'config': vars(args),
        'infer_params': n_infer_params,
        'best_epoch': best_ep,
        'train_seconds': elapsed,
        'holdout_sha256_verified': True,
        'history': history,
        'test_standard': test_std,
        'test_tta': test_tta,
    }
    (out_dir / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--batch-size', type=int, default=512)
    ap.add_argument('--tu-ratio', type=float, default=0.20)
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--dropout', type=float, default=0.25)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--label-smoothing', type=float, default=0.05)
    ap.add_argument('--use-aug', action='store_true')
    ap.add_argument('--lam-kl', type=float, default=0.0)
    ap.add_argument('--temp', type=float, default=3.0)
    ap.add_argument('--lam-feat', type=float, default=0.0)
    ap.add_argument('--lam-tpa', type=float, default=0.0)
    ap.add_argument('--tpa-temp', type=float, default=0.07)
    ap.add_argument('--tu-shots', type=int, default=0, help='0 = all 56 shots/class')
    ap.add_argument('--seed', type=int, default=SEED)
    return ap.parse_args()


if __name__ == '__main__':
    run_experiment(parse_args())
