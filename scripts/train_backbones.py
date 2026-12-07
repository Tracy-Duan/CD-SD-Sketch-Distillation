"""SCI Phase 3A: Fair Mainstream Vision Backbone Benchmark on 28x28 Cross-Domain Sketches.
Compares ResNet-18, MobileNetV3-Small, EfficientNet-B0, and ConvNeXt-Tiny
with fair 28x28 stem adaptation (no destructive 7x7 stride-2/4 downsampling),
exact same 105k QD + 7k TU data, GPU morphology augmentation, and SHA-256 holdout sets.
"""
from pathlib import Path
import argparse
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ORIG_ROOT))

from train import CATS, SEED, splits
from train_scale import as_uint8
from train_research import SketchResNet, gpu_sketch_augment


def build_backbone(arch: str, num_classes: int = 125) -> nn.Module:
    if arch == 'resnet18':
        m = tvm.resnet18(weights=None)
        m.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if arch == 'mobilenet_v3_small':
        m = tvm.mobilenet_v3_small(weights=None)
        old = m.features[0][0]
        m.features[0][0] = nn.Conv2d(1, old.out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    if arch == 'efficientnet_b0':
        m = tvm.efficientnet_b0(weights=None)
        old = m.features[0][0]
        m.features[0][0] = nn.Conv2d(1, old.out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    if arch == 'convnext_tiny':
        m = tvm.convnext_tiny(weights=None)
        old = m.features[0][0]
        m.features[0][0] = nn.Conv2d(1, old.out_channels, kernel_size=2, stride=2, padding=0)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    if arch == 'sketch_resnet':
        return SketchResNet(num_classes=num_classes, width=64, dropout=0.25)
    raise ValueError(f'Unknown arch: {arch}')


@torch.inference_mode()
def benchmark_cpu_latency_ms(model: nn.Module, runs: int = 100) -> float:
    m_cpu = model.to('cpu').eval()
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    x = torch.randn(1, 1, 28, 28)
    for _ in range(15):
        _ = m_cpu(x)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = m_cpu(x)
        times.append((time.perf_counter() - t0) * 1000.0)
    torch.set_num_threads(prev_threads)
    return round(float(np.median(times)), 2)


@torch.inference_mode()
def evaluate_split(model: nn.Module, x_cpu: torch.Tensor, y_cpu: torch.Tensor, device: torch.device, tta: bool = False):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', required=True, choices=['resnet18', 'mobilenet_v3_small', 'efficientnet_b0', 'convnext_tiny'])
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--batch-size', type=int, default=512)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--seed', type=int, default=SEED)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True

    out_dir = SCI_ROOT / 'experiments' / f'B_{args.arch}'
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'metrics.json').exists():
        print(f'[SKIP] {out_dir / "metrics.json"} already exists.', flush=True)
        return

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

    model = build_backbone(args.arch, num_classes=len(CATS))
    n_params = sum(p.numel() for p in model.parameters())
    cpu_ms = benchmark_cpu_latency_ms(model)
    model = model.to(device)

    qd_x_cpu, qd_y_cpu = ds['quick']['train']
    tu_x_gpu, tu_y_gpu = ds['tu']['train'][0].to(device), ds['tu']['train'][1].to(device)

    nt = round(args.batch_size * 0.20)
    nq = args.batch_size - nt
    steps_per_ep = math.ceil(len(qd_y_cpu) / nq)
    total_steps = steps_per_ep * args.epochs
    warmup_steps = min(steps_per_ep, 300)

    lr = 1e-3 if args.arch == 'convnext_tiny' else args.lr
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / max(1, warmup_steps) if s < warmup_steps
        else 0.005 + 0.995 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))
    )

    rng = np.random.default_rng(args.seed)
    best_val, best_ep = -1.0, 0
    best_path = out_dir / 'best.pt'
    t0 = time.monotonic()
    print(f'\n=== [Backbone: {args.arch}] params={n_params:,} | cpu_ms={cpu_ms:.2f}ms ===', flush=True)

    for ep in range(1, args.epochs + 1):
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
                loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step()
            run_loss += loss.item(); nb += 1

        if ep % 5 == 0 or ep >= args.epochs - 2:
            vq = evaluate_split(model, ds['quick']['val'][0], ds['quick']['val'][1], device, tta=False)
            vt = evaluate_split(model, ds['tu']['val'][0], ds['tu']['val'][1], device, tta=False)
            vscore = 0.5 * (vq['top1'] + vt['top1'])
            mark = ''
            if vscore > best_val:
                best_val, best_ep = vscore, ep
                torch.save(model.state_dict(), best_path)
                mark = ' *BEST*'
            print(f'  Ep {ep:02d}/{args.epochs} | loss={run_loss/nb:.4f} | QD val={vq["top1"]:.2f}% | TU val={vt["top1"]:.2f}% | {time.monotonic()-t0:.1f}s{mark}', flush=True)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_std = {'quick': evaluate_split(model, ds['quick']['test'][0], ds['quick']['test'][1], device, False),
                'tu': evaluate_split(model, ds['tu']['test'][0], ds['tu']['test'][1], device, False)}
    test_tta = {'quick': evaluate_split(model, ds['quick']['test'][0], ds['quick']['test'][1], device, True),
                'tu': evaluate_split(model, ds['tu']['test'][0], ds['tu']['test'][1], device, True)}
    elapsed = round(time.monotonic() - t0, 1)
    print(f'  -> TEST [Std] QD={test_std["quick"]["top1"]:.2f}% TU={test_std["tu"]["top1"]:.2f}% | [TTA] QD={test_tta["quick"]["top1"]:.2f}% TU={test_tta["tu"]["top1"]:.2f}% ({elapsed}s)', flush=True)

    report = {
        'arch': args.arch, 'params': n_params, 'cpu_latency_ms': cpu_ms,
        'best_epoch': best_ep, 'train_seconds': elapsed, 'holdout_sha256_verified': True,
        'test_standard': test_std, 'test_tta': test_tta,
    }
    (out_dir / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
