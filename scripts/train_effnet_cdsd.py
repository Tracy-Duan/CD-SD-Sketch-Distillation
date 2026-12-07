"""SCI Revision: Cross-Architecture Family Verification (Non-Residual MBConv: EfficientNet-B0 + CD-SD).
Uses the exact same 28x28 stem, optimizer, schedule, and augmentation as B_efficientnet_b0 in train_backbones.py,
adding only offline CLIP ViT-B/16 Logit KD (lam_kl=1.0, T=3.0) + 512-d Feature Alignment (lam_feat=2.0).
"""
from pathlib import Path
import hashlib
import json
import math
import os
import sys
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torchvision.models as tvm

ORIG_ROOT = Path(os.environ.get('DOODLE_ROOT', Path(__file__).resolve().parent.parent / 'data_prep'))
SCI_ROOT = Path(os.environ.get('CDSD_ROOT', Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ORIG_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(SCI_ROOT))

from train import CATS, SEED, splits
from train_scale import as_uint8
from train_research import gpu_sketch_augment
from train_backbones import evaluate_split


class EfficientNetB0WithProjector(nn.Module):
    def __init__(self, num_classes: int = 125, proj_dim: int = 512):
        super().__init__()
        m = tvm.efficientnet_b0(weights=None)
        old = m.features[0][0]
        m.features[0][0] = nn.Conv2d(1, old.out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        feat_dim = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(feat_dim, num_classes)
        self.backbone = m
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, proj_dim, bias=False),
            nn.BatchNorm1d(proj_dim),
            nn.SiLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor, return_feat: bool = False):
        b = self.backbone
        h = b.features(x)
        pooled = torch.flatten(b.avgpool(h), 1)
        logits = b.classifier(pooled)
        if not return_feat:
            return logits
        v = F.normalize(self.projector(pooled), dim=-1)
        return logits, v


def main():
    out_dir = SCI_ROOT / 'experiments' / 'B_efficientnet_b0_cdsd'
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'metrics.json').exists():
        print('[CACHED] B_efficientnet_b0_cdsd already exists.', flush=True)
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True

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
    assert cur_hashes == ref['holdout_tensor_payload_sha256']

    cache_dir = SCI_ROOT / 'phase1_cache'
    t_qd_logits = np.load(cache_dir / 'teacher_qd_train_logits.npy')
    t_qd_feats = np.load(cache_dir / 'teacher_qd_train_feats.npy')
    t_tu_logits = torch.from_numpy(np.load(cache_dir / 'teacher_tu_train_logits.npy')).float().to(device)
    t_tu_feats = F.normalize(torch.from_numpy(np.load(cache_dir / 'teacher_tu_train_feats.npy')).float().to(device), dim=-1)

    qd_x_cpu, qd_y_cpu = ds['quick']['train']
    tu_x_gpu, tu_y_gpu = ds['tu']['train'][0].to(device), ds['tu']['train'][1].to(device)

    model = EfficientNetB0WithProjector(num_classes=len(CATS)).to(device)
    n_infer_params = sum(p.numel() for p in model.backbone.parameters())

    epochs, batch_size = 25, 512
    nt = round(batch_size * 0.20)
    nq = batch_size - nt
    steps_per_ep = math.ceil(len(qd_y_cpu) / nq)
    total_steps = steps_per_ep * epochs
    warmup_steps = min(steps_per_ep, 300)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / max(1, warmup_steps) if s < warmup_steps
        else 0.005 + 0.995 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))
    )

    rng = np.random.default_rng(SEED)
    best_val, best_ep = -1.0, 0
    best_path = out_dir / 'best.pt'
    t0 = time.monotonic()
    print(f'\n=== [Cross-Arch CD-SD: EfficientNet-B0] infer_params={n_infer_params:,} ===', flush=True)

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(qd_y_cpu))
        run_loss, nb = 0.0, 0
        for start in range(0, len(perm), nq):
            idx = perm[start:start + nq]
            cur_nq = len(idx)
            cur_nt = nt if cur_nq == nq else max(1, round(cur_nq * 0.25))
            qx = gpu_sketch_augment(qd_x_cpu[idx].to(device, non_blocking=True), max_deg=15.0, morph_p=0.35, cutout_p=0.20)
            ti = torch.randint(len(tu_y_gpu), (cur_nt,), device=device)
            tx = gpu_sketch_augment(tu_x_gpu[ti], max_deg=18.0, morph_p=0.45, cutout_p=0.30)
            x = torch.cat((qx, tx), dim=0)
            y = torch.cat((qd_y_cpu[idx].to(device, non_blocking=True), tu_y_gpu[ti]), dim=0)

            t_lg = torch.cat((torch.from_numpy(t_qd_logits[idx]).float().to(device, non_blocking=True), t_tu_logits[ti]), dim=0)
            t_ft = torch.cat((F.normalize(torch.from_numpy(t_qd_feats[idx]).float().to(device, non_blocking=True), dim=-1), t_tu_feats[ti]), dim=0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                logits, v_s = model(x, return_feat=True)
                loss_ce = F.cross_entropy(logits, y, label_smoothing=0.05)
                T = 3.0
                loss_kl = F.kl_div(
                    F.log_softmax(logits.float() / T, dim=-1),
                    F.softmax(t_lg / T, dim=-1),
                    reduction='batchmean',
                ) * (T * T)
                loss_feat = (1.0 - F.cosine_similarity(v_s.float(), t_ft, dim=-1)).mean()
                loss = loss_ce + 1.0 * loss_kl + 2.0 * loss_feat

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step()
            run_loss += loss.item(); nb += 1

        if ep % 5 == 0 or ep >= epochs - 2:
            vq = evaluate_split(model, ds['quick']['val'][0], ds['quick']['val'][1], device, tta=False)
            vt = evaluate_split(model, ds['tu']['val'][0], ds['tu']['val'][1], device, tta=False)
            vscore = 0.5 * (vq['top1'] + vt['top1'])
            mark = ''
            if vscore > best_val:
                best_val, best_ep = vscore, ep
                torch.save(model.state_dict(), best_path)
                mark = ' *BEST*'
            print(f'  Ep {ep:02d}/{epochs} | loss={run_loss/nb:.4f} | QD val={vq["top1"]:.2f}% | TU val={vt["top1"]:.2f}% | {time.monotonic()-t0:.1f}s{mark}', flush=True)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_std = {'quick': evaluate_split(model, ds['quick']['test'][0], ds['quick']['test'][1], device, False),
                'tu': evaluate_split(model, ds['tu']['test'][0], ds['tu']['test'][1], device, False)}
    test_tta = {'quick': evaluate_split(model, ds['quick']['test'][0], ds['quick']['test'][1], device, True),
                'tu': evaluate_split(model, ds['tu']['test'][0], ds['tu']['test'][1], device, True)}
    elapsed = round(time.monotonic() - t0, 1)
    print(f'  -> TEST [Std] QD={test_std["quick"]["top1"]:.2f}% TU={test_std["tu"]["top1"]:.2f}% | [TTA] QD={test_tta["quick"]["top1"]:.2f}% TU={test_tta["tu"]["top1"]:.2f}% ({elapsed}s)', flush=True)

    report = {
        'arch': 'efficientnet_b0_cdsd', 'infer_params': n_infer_params,
        'best_epoch': best_ep, 'train_seconds': elapsed, 'holdout_sha256_verified': True,
        'test_standard': test_std, 'test_tta': test_tta,
    }
    (out_dir / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
