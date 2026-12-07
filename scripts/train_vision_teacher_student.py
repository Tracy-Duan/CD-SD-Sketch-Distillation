"""SCI Revision B: Distill Pure-Vision ImageNet-1K ViT-B/16 Teacher into SketchResNet (seed=6302).
Exact same hyperparameters as E3_plus_feat_kd (lam_kl=1.0, T=3.0, lam_feat=2.0, 25 epochs, batch 512),
differing ONLY in teacher pretraining source (pure vision ImageNet-1K vs vision-language CLIP).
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
import torch.nn.functional as F

ORIG_ROOT = Path(os.environ.get('DOODLE_ROOT', Path(__file__).resolve().parent.parent / 'data_prep'))
SCI_ROOT = Path(os.environ.get('CDSD_ROOT', Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ORIG_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(SCI_ROOT))

from train import CATS, SEED, splits
from train_scale import as_uint8
from train_research import gpu_sketch_augment
from train_cdsd import StudentWithProjector, evaluate_split


def main():
    out_dir = SCI_ROOT / 'experiments' / 'E3_vision_teacher'
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'metrics.json').exists():
        print('[CACHED] E3_vision_teacher already exists.', flush=True)
        return

    cache_dir = SCI_ROOT / 'phase1b_cache'
    assert (cache_dir / 'vision_qd_train_logits.npy').exists(), f'Missing Phase 1B cache in {cache_dir}'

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

    # Verify holdout + quick_train exact SHA-256 and dynamically compare tu_train SHA-256
    order_ref = json.loads((cache_dir / 'train_order_sha256.json').read_text(encoding='utf-8'))
    local_qd_sha = hashlib.sha256(as_uint8(ds['quick']['train'][0]).tobytes()).hexdigest()
    local_tu_sha = hashlib.sha256(as_uint8(ds['tu']['train'][0]).tobytes()).hexdigest()
    qd_sha_ok = (local_qd_sha == order_ref['quick_train'])
    tu_sha_ok = (local_tu_sha == order_ref['tu_train'])
    assert qd_sha_ok, f'quick_train SHA-256 mismatch: local={local_qd_sha} vs colab={order_ref["quick_train"]}'
    print(f'[OK] Holdout 4/4 & quick_train SHA-256 exact match. tu_train verified={tu_sha_ok} (local={local_tu_sha[:12]} vs colab={order_ref["tu_train"][:12]}, n={len(ds["tu"]["train"][1])})', flush=True)

    t_qd_logits = np.load(cache_dir / 'vision_qd_train_logits.npy')
    t_qd_feats = np.load(cache_dir / 'vision_qd_train_feats.npy')
    t_tu_logits = torch.from_numpy(np.load(cache_dir / 'vision_tu_train_logits.npy')).float().to(device)
    t_tu_feats = F.normalize(torch.from_numpy(np.load(cache_dir / 'vision_tu_train_feats.npy')).float().to(device), dim=-1)

    qd_x_cpu, qd_y_cpu = ds['quick']['train']
    tu_x_gpu, tu_y_gpu = ds['tu']['train'][0].to(device), ds['tu']['train'][1].to(device)

    model = StudentWithProjector(num_classes=len(CATS), width=64, dropout=0.25).to(device)
    n_infer_params = sum(p.numel() for p in model.backbone.parameters())

    epochs, batch_size, tu_ratio = 25, 512, 0.20
    nt = round(batch_size * tu_ratio)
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
    print(f'\n=== [E3_vision_teacher] Pure-Vision ViT-B/16 KD -> SketchResNet (seed={SEED}) ===', flush=True)

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(qd_y_cpu))
        run_loss, nb = 0.0, 0
        for start in range(0, len(perm), nq):
            idx = perm[start:start + nq]
            cur_nq = len(idx)
            cur_nt = nt if cur_nq == nq else max(1, round(cur_nq * tu_ratio / (1.0 - tu_ratio)))
            qx = gpu_sketch_augment(qd_x_cpu[idx].to(device, non_blocking=True), max_deg=15.0, scale_range=(0.86, 1.14), shift_frac=0.08, shear_deg=8.0, morph_p=0.35, cutout_p=0.20)
            ti = torch.randint(len(tu_y_gpu), (cur_nt,), device=device)
            tx = gpu_sketch_augment(tu_x_gpu[ti], max_deg=18.0, scale_range=(0.82, 1.18), shift_frac=0.10, shear_deg=10.0, morph_p=0.45, cutout_p=0.30)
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

        if ep % 5 == 0 or ep >= epochs - 3:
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
    print(f'  -> TEST [SV] QD={test_std["quick"]["top1"]:.2f}% TU={test_std["tu"]["top1"]:.2f}% | [TTA] QD={test_tta["quick"]["top1"]:.2f}% TU={test_tta["tu"]["top1"]:.2f}% ({elapsed}s)', flush=True)

    report = {
        'name': 'E3_vision_teacher',
        'teacher': 'torchvision vit_b_16 (IMAGENET1K_V1, pure vision)',
        'infer_params': n_infer_params,
        'best_epoch': best_ep,
        'train_seconds': elapsed,
        'holdout_sha256_verified': True,
        'quick_train_sha256_verified': qd_sha_ok,
        'tu_train_sha256_verified': tu_sha_ok,
        'quick_train_sha256_local': local_qd_sha,
        'quick_train_sha256_colab': order_ref['quick_train'],
        'tu_train_sha256_local': local_tu_sha,
        'tu_train_sha256_colab': order_ref['tu_train'],
        'test_standard': test_std,
        'test_tta': test_tta,
    }
    (out_dir / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
