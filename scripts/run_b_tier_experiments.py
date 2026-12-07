"""Phase-1 Final Submission B-Tier Strengthening Suite (9 Controlled Local GPU Runs):
  1. External Published Feature-KD Baseline (FitNets [11] L2 hint regression, 3 seeds: 6302, 2025, 42):
       E3_fitnets_s6302, E3_fitnets_s2025, E3_fitnets_s42
       - Exact same SketchResNet (w=64), CLIP cache, augmentation, RNG order, and E2 Logit KD as train_cdsd.py
       - Pre-specified loss: L_CE + 1.0 * T^2 * KL + 1.0 * mean(||W_reg(h_s) - v_t||_2^2)
         (note: for unit-norm vectors ||u - v||_2^2 = 2*(1 - cos), matching E3's 2.0*(1 - cos) scale without cherry-picking)
  2. External Published Sketch Architecture Anchor (Sketch-a-Net [5], 28x28 adapted, seed 6302):
       B_sketchanet (Supervised + Morph), B_sketchanet_cdsd (+ CD-SD)
       - Exact same backbone protocol as train_backbones.py / train_resnet18_cdsd.py
  3. Cross-Backbone 3-Seed Replication for ResNet-18 (seeds 2025, 42; seed 6302 already in B_resnet18 / B_resnet18_cdsd):
       MS_resnet18_sup_s2025, MS_resnet18_sup_s42, MS_resnet18_cdsd_s2025, MS_resnet18_cdsd_s42
Every run verifies 4/4 holdout SHA-256 and saves best.pt + metrics.json for unified deterministic FP32 auditing.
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
from train_backbones import evaluate_split, build_backbone
from train_resnet18_cdsd import ResNet18WithProjector
from models_extra import SketchANet28, SketchANetWithProjector, StudentFitNets


def load_verified_data_and_cache(device: torch.device):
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

    cache_dir = SCI_ROOT / 'phase1_cache'
    cache = {
        'qd_logits': np.load(cache_dir / 'teacher_qd_train_logits.npy'),
        'qd_feats': np.load(cache_dir / 'teacher_qd_train_feats.npy'),
        'tu_logits': torch.from_numpy(np.load(cache_dir / 'teacher_tu_train_logits.npy')).float().to(device),
        'tu_feats': F.normalize(torch.from_numpy(np.load(cache_dir / 'teacher_tu_train_feats.npy')).float().to(device), dim=-1),
    }
    return ds, cache


def run_fitnets(ds, cache, seed: int, device: torch.device):
    name = f'E3_fitnets_s{seed}'
    out_dir = SCI_ROOT / 'experiments' / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'metrics.json').exists():
        print(f'[CACHED] {name} already exists.', flush=True)
        return

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True

    qd_x_cpu, qd_y_cpu = ds['quick']['train']
    tu_x_gpu, tu_y_gpu = ds['tu']['train'][0].to(device), ds['tu']['train'][1].to(device)
    model = StudentFitNets(num_classes=len(CATS), width=64, dropout=0.25, hint_dim=512).to(device)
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

    rng = np.random.default_rng(seed)
    best_val, best_ep = -1.0, 0
    best_path = out_dir / 'best.pt'
    t0 = time.monotonic()
    print(f'\n=== [{name}] FitNets L2 Hint Regression (seed={seed}) | infer_params={n_infer_params:,} ===', flush=True)

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(qd_y_cpu))
        run_loss, nb = 0.0, 0
        for start in range(0, len(perm), nq):
            idx = perm[start:start + nq]
            cur_nq = len(idx)
            cur_nt = nt if cur_nq == nq else max(1, round(cur_nq * tu_ratio / (1.0 - tu_ratio)))

            qx = qd_x_cpu[idx].to(device, non_blocking=True)
            qy = qd_y_cpu[idx].to(device, non_blocking=True)
            ti = torch.randint(len(tu_y_gpu), (cur_nt,), device=device)
            tx = tu_x_gpu[ti]
            ty = tu_y_gpu[ti]

            qx = gpu_sketch_augment(qx, max_deg=15.0, scale_range=(0.86, 1.14), shift_frac=0.08, shear_deg=8.0, morph_p=0.35, cutout_p=0.20)
            tx = gpu_sketch_augment(tx, max_deg=18.0, scale_range=(0.82, 1.18), shift_frac=0.10, shear_deg=10.0, morph_p=0.45, cutout_p=0.30)

            x = torch.cat((qx, tx), dim=0)
            y = torch.cat((qy, ty), dim=0)
            t_lg = torch.cat((torch.from_numpy(cache['qd_logits'][idx]).float().to(device, non_blocking=True), cache['tu_logits'][ti]), dim=0)
            t_ft = torch.cat((F.normalize(torch.from_numpy(cache['qd_feats'][idx]).float().to(device, non_blocking=True), dim=-1), cache['tu_feats'][ti]), dim=0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                logits, h_reg = model(x, return_hint=True)
                loss_ce = F.cross_entropy(logits, y, label_smoothing=0.05)
                T = 3.0
                loss_kl = F.kl_div(
                    F.log_softmax(logits.float() / T, dim=-1),
                    F.softmax(t_lg / T, dim=-1),
                    reduction='batchmean',
                ) * (T * T)
                loss_hint = (h_reg.float() - t_ft).pow(2).sum(dim=-1).mean()
                loss = loss_ce + 1.0 * loss_kl + 1.0 * loss_hint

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
    print(f'  -> [{name}] SV QD={test_std["quick"]["top1"]:.2f}% TU={test_std["tu"]["top1"]:.2f}% | TTA QD={test_tta["quick"]["top1"]:.2f}% TU={test_tta["tu"]["top1"]:.2f}% ({elapsed}s)', flush=True)
    report = {
        'name': name, 'method': 'FitNets L2 hint regression + Logit KD',
        'seed': seed, 'lam_kl': 1.0, 'temp': 3.0, 'lam_hint': 1.0,
        'infer_params': n_infer_params, 'best_epoch': best_ep, 'train_seconds': elapsed,
        'holdout_sha256_verified': True, 'test_standard': test_std, 'test_tta': test_tta,
    }
    (out_dir / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


def run_backbone_pair(ds, cache, name: str, arch: str, use_cdsd: bool, seed: int, device: torch.device):
    out_dir = SCI_ROOT / 'experiments' / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'metrics.json').exists():
        print(f'[CACHED] {name} already exists.', flush=True)
        return

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True

    qd_x_cpu, qd_y_cpu = ds['quick']['train']
    tu_x_gpu, tu_y_gpu = ds['tu']['train'][0].to(device), ds['tu']['train'][1].to(device)

    if arch == 'sketchanet':
        model = SketchANetWithProjector(len(CATS), dropout=0.5).to(device) if use_cdsd else SketchANet28(len(CATS), dropout=0.5).to(device)
        n_infer_params = sum(p.numel() for p in (model.backbone if use_cdsd else model).parameters())
    elif arch == 'resnet18':
        model = ResNet18WithProjector(len(CATS)).to(device) if use_cdsd else build_backbone('resnet18', len(CATS)).to(device)
        n_infer_params = sum(p.numel() for p in (model.backbone if use_cdsd else model).parameters())
    else:
        raise ValueError(arch)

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

    rng = np.random.default_rng(seed)
    best_val, best_ep = -1.0, 0
    best_path = out_dir / 'best.pt'
    t0 = time.monotonic()
    print(f'\n=== [{name}] arch={arch} cdsd={use_cdsd} seed={seed} | infer_params={n_infer_params:,} ===', flush=True)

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

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                if use_cdsd:
                    t_lg = torch.cat((torch.from_numpy(cache['qd_logits'][idx]).float().to(device, non_blocking=True), cache['tu_logits'][ti]), dim=0)
                    t_ft = torch.cat((F.normalize(torch.from_numpy(cache['qd_feats'][idx]).float().to(device, non_blocking=True), dim=-1), cache['tu_feats'][ti]), dim=0)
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
                else:
                    logits = model(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)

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
    print(f'  -> [{name}] SV QD={test_std["quick"]["top1"]:.2f}% TU={test_std["tu"]["top1"]:.2f}% | TTA QD={test_tta["quick"]["top1"]:.2f}% TU={test_tta["tu"]["top1"]:.2f}% ({elapsed}s)', flush=True)
    report = {
        'name': name, 'arch': arch, 'use_cdsd': use_cdsd, 'seed': seed,
        'infer_params': n_infer_params, 'best_epoch': best_ep, 'train_seconds': elapsed,
        'holdout_sha256_verified': True, 'test_standard': test_std, 'test_tta': test_tta,
    }
    (out_dir / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds, cache = load_verified_data_and_cache(device)
    print(f'Loaded verified splits & CLIP cache on {device}', flush=True)

    # 1. Sketch-a-Net (fast ~12 min total)
    run_backbone_pair(ds, cache, 'B_sketchanet', 'sketchanet', False, 6302, device)
    run_backbone_pair(ds, cache, 'B_sketchanet_cdsd', 'sketchanet', True, 6302, device)

    # 2. FitNets External Feature-KD Baseline (3 seeds: 6302, 2025, 42)
    for sd in (6302, 2025, 42):
        run_fitnets(ds, cache, sd, device)

    # 3. ResNet-18 Cross-Backbone 2 Additional Seeds (2025, 42)
    for sd in (2025, 42):
        run_backbone_pair(ds, cache, f'MS_resnet18_sup_s{sd}', 'resnet18', False, sd, device)
        run_backbone_pair(ds, cache, f'MS_resnet18_cdsd_s{sd}', 'resnet18', True, sd, device)

    print('\n=== ALL 9 B-TIER STRENGTHENING RUNS COMPLETE ===', flush=True)


if __name__ == '__main__':
    main()
