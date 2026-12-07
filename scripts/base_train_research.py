"""Research training script for 125-class cross-domain sketch recognition (Quick, Draw! + TU-Berlin)."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from train import CATS, SEED, splits
from train_scale import N_PER, as_uint8


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 16)
        self.fc1 = nn.Conv2d(channels, mid, 1)
        self.fc2 = nn.Conv2d(mid, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.silu(self.fc1(w), inplace=True)
        w = torch.sigmoid(self.fc2(w))
        return x * w


class ResSEBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = F.silu(out + self.shortcut(x), inplace=True)
        return out


class SketchResNet(nn.Module):
    """Purpose-built ResNet with SE attention for 28x28 sketches (no aggressive stem downsampling)."""

    def __init__(self, num_classes: int = 125, width: int = 64, dropout: float = 0.25):
        super().__init__()
        c1, c2, c3, c4 = width, width * 2, width * 4, width * 6
        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResSEBlock(c1, c1, 1), ResSEBlock(c1, c1, 1))      # 28x28
        self.stage2 = nn.Sequential(ResSEBlock(c1, c2, 2), ResSEBlock(c2, c2, 1))      # 14x14
        self.stage3 = nn.Sequential(ResSEBlock(c2, c3, 2), ResSEBlock(c3, c3, 1))      # 7x7
        self.stage4 = nn.Sequential(ResSEBlock(c3, c4, 2), ResSEBlock(c4, c4, 1))      # 4x4
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c4, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        x = self.fc(self.drop(x))
        return x


@torch.no_grad()
def gpu_sketch_augment(
    x: torch.Tensor,
    max_deg: float = 15.0,
    scale_range: tuple[float, float] = (0.85, 1.15),
    shift_frac: float = 0.08,
    shear_deg: float = 8.0,
    flip_p: float = 0.5,
    morph_p: float = 0.35,
    cutout_p: float = 0.25,
) -> torch.Tensor:
    """Fast batched sketch augmentation directly on GPU [B, 1, 28, 28] in [0, 1]."""
    B, C, H, W = x.shape
    device = x.device
    dtype = x.dtype

    # 1. Random horizontal flip
    if flip_p > 0:
        flip_mask = (torch.rand(B, 1, 1, 1, device=device) < flip_p)
        x = torch.where(flip_mask, torch.flip(x, dims=[-1]), x)

    # 2. Random affine (rotation, scale, shear, translation) via affine_grid + grid_sample
    angle = (torch.rand(B, device=device) * 2 - 1) * (max_deg * math.pi / 180.0)
    shear = (torch.rand(B, device=device) * 2 - 1) * (shear_deg * math.pi / 180.0)
    scale = torch.empty(B, device=device).uniform_(scale_range[0], scale_range[1])
    tx = (torch.rand(B, device=device) * 2 - 1) * (2.0 * shift_frac)
    ty = (torch.rand(B, device=device) * 2 - 1) * (2.0 * shift_frac)

    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    inv_s = 1.0 / scale
    tan_sh = torch.tan(shear)

    # 2x3 inverse affine matrix for affine_grid
    theta = torch.zeros(B, 2, 3, device=device, dtype=torch.float32)
    theta[:, 0, 0] = inv_s * (cos_a + sin_a * tan_sh)
    theta[:, 0, 1] = inv_s * (-sin_a)
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = inv_s * (sin_a - cos_a * tan_sh)
    theta[:, 1, 1] = inv_s * cos_a
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, x.size(), align_corners=False)
    x = F.grid_sample(x.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=False)

    # 3. Random stroke thickness (soft dilation or erosion)
    if morph_p > 0:
        r = torch.rand(B, 1, 1, 1, device=device)
        alpha = torch.empty(B, 1, 1, 1, device=device).uniform_(0.25, 0.75)
        dil = F.max_pool2d(x, 3, stride=1, padding=1)
        ero = -F.max_pool2d(-x, 3, stride=1, padding=1)
        x = torch.where(r < morph_p * 0.6, x * (1 - alpha) + dil * alpha, x)
        x = torch.where((r >= morph_p * 0.6) & (r < morph_p), x * (1 - alpha) + ero * alpha, x)

    # 4. Mild contrast / stroke intensity jitter
    gain = torch.empty(B, 1, 1, 1, device=device).uniform_(0.85, 1.20)
    x = (x * gain).clamp_(0.0, 1.0)

    # 5. Small random cutout (stroke occlusion)
    if cutout_p > 0:
        apply_cut = torch.rand(B, device=device) < cutout_p
        if apply_cut.any():
            cut_size = 5
            yy = torch.randint(0, H - cut_size + 1, (B,), device=device)
            xx = torch.randint(0, W - cut_size + 1, (B,), device=device)
            gy = torch.arange(H, device=device)[None, :, None]
            gx = torch.arange(W, device=device)[None, None, :]
            mask = (
                (gy >= yy[:, None, None]) & (gy < (yy + cut_size)[:, None, None]) &
                (gx >= xx[:, None, None]) & (gx < (xx + cut_size)[:, None, None]) &
                apply_cut[:, None, None]
            )[:, None, :, :]
            x = x.masked_fill(mask, 0.0)

    return x.to(dtype)


@torch.inference_mode()
def evaluate_split(net: nn.Module, x_cpu: torch.Tensor, y_cpu: torch.Tensor, device: torch.device, tta: bool = False):
    net.eval()
    n = len(y_cpu)
    preds_all = []
    top3_correct = 0
    for i in range(0, n, 512):
        xb = x_cpu[i:i + 512].to(device, non_blocking=True)
        yb = y_cpu[i:i + 512].to(device, non_blocking=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            logits = net(xb)
            if tta:
                logits_flip = net(torch.flip(xb, dims=[-1]))
                logits = 0.5 * (logits.softmax(-1) + logits_flip.softmax(-1))
        preds_all.append(logits.argmax(-1).cpu())
        top3_correct += (logits.topk(3, dim=-1).indices == yb[:, None]).any(1).sum().item()

    p = torch.cat(preds_all)
    cm = torch.bincount(y_cpu * len(CATS) + p, minlength=len(CATS) ** 2).reshape(len(CATS), -1)
    c = cm.numpy()
    d = 2.0 * c.diagonal()
    denom = c.sum(0) + c.sum(1)
    macro_f1 = float(np.divide(d, denom, out=np.zeros_like(d, dtype=float), where=denom > 0).mean())
    acc = float((p == y_cpu).float().mean().item())
    top3 = float(top3_correct / n)
    return {
        'n': int(n),
        'accuracy': acc,
        'top3': top3,
        'macro_f1': macro_f1,
        'confusion': cm.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='sketch_resnet_w64_e12')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--batch-size', type=int, default=512)
    ap.add_argument('--tu-ratio', type=float, default=0.20)
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--dropout', type=float, default=0.25)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--label-smoothing', type=float, default=0.05)
    ap.add_argument('--no-aug', action='store_true')
    ap.add_argument('--seed', type=int, default=SEED)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True

    out_dir = Path('experiments') / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load splits and verify holdout SHA-256
    t0 = time.monotonic()
    ds = splits()
    ref = json.loads(Path('result/metrics-10k.json').read_text(encoding='utf-8'))
    cur_hashes = {
        f'{k}/{s}': hashlib.sha256(as_uint8(x).tobytes()).hexdigest()
        for k, z in ds.items()
        for s, (x, _) in z.items()
        if s in ('val', 'test')
    }
    assert cur_hashes == ref['holdout_tensor_payload_sha256'], 'Holdout SHA-256 mismatch!'

    # 2. Load cached 1,250,000 Quick, Draw! training sketches into RAM (uint8, ~980 MB)
    cache_path = Path('scale10k/training-ink.npy')
    if not cache_path.exists():
        raise FileNotFoundError('Run build_cache.py first to build scale10k/training-ink.npy')
    qd_train = np.array(np.load(cache_path, mmap_mode='r'), copy=True)  # [1250000, 28, 28] uint8
    qd_labels = np.repeat(np.arange(len(CATS), dtype=np.int64), N_PER)
    tu_x_gpu = ds['tu']['train'][0].to(device)  # [7000, 1, 28, 28] float32 (~22 MB on GPU!)
    tu_y_gpu = ds['tu']['train'][1].to(device)
    print(f'Data loaded in {time.monotonic() - t0:.1f}s | QD train: {qd_train.shape} | TU train: {tuple(tu_x_gpu.shape)}', flush=True)

    # 3. Build model
    net = SketchResNet(num_classes=len(CATS), width=args.width, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(f'Model: SketchResNet(width={args.width}) | params: {n_params:,} | device: {device}', flush=True)

    nt = max(1, round(args.batch_size * args.tu_ratio))
    nq = args.batch_size - nt
    steps_per_epoch = math.ceil(len(qd_train) / nq)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(steps_per_epoch // 2, 1000)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.005 + 0.995 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    history = []
    best_score = -1.0
    best_epoch = 0
    best_path = out_dir / 'best.pt'
    global_step = 0
    rng = np.random.default_rng(args.seed)
    t_start = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        net.train()
        ep_t0 = time.monotonic()
        perm = rng.permutation(len(qd_train))
        running_loss = 0.0
        n_batches = 0

        for start in range(0, len(perm), nq):
            idx = perm[start:start + nq]
            cur_nq = len(idx)
            cur_nt = nt if cur_nq == nq else max(1, round(cur_nq * args.tu_ratio / (1.0 - args.tu_ratio)))

            qx = torch.from_numpy(qd_train[idx]).to(device, non_blocking=True)[:, None].float().mul_(1.0 / 255.0)
            qy = torch.from_numpy(qd_labels[idx]).to(device, non_blocking=True)

            t_idx = torch.randint(len(tu_y_gpu), (cur_nt,), device=device)
            tx = tu_x_gpu[t_idx]
            ty = tu_y_gpu[t_idx]

            if not args.no_aug:
                qx = gpu_sketch_augment(qx, max_deg=15.0, scale_range=(0.86, 1.14), shift_frac=0.08, shear_deg=8.0, morph_p=0.35, cutout_p=0.20)
                tx = gpu_sketch_augment(tx, max_deg=18.0, scale_range=(0.82, 1.18), shift_frac=0.10, shear_deg=10.0, morph_p=0.45, cutout_p=0.30)

            x = torch.cat((qx, tx), dim=0)
            y = torch.cat((qy, ty), dim=0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                logits = net(x)
                loss = F.cross_entropy(logits, y, label_smoothing=args.label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()

            running_loss += loss.item()
            n_batches += 1
            global_step += 1

        val_q = evaluate_split(net, ds['quick']['val'][0], ds['quick']['val'][1], device, tta=False)
        val_t = evaluate_split(net, ds['tu']['val'][0], ds['tu']['val'][1], device, tta=False)
        val_score = 0.5 * (val_q['accuracy'] + val_t['accuracy'])
        ep_sec = time.monotonic() - ep_t0
        lr_now = opt.param_groups[0]['lr']

        rec = {
            'epoch': epoch,
            'train_loss': round(running_loss / n_batches, 4),
            'lr': lr_now,
            'epoch_seconds': round(ep_sec, 1),
            'val_quick_top1': round(val_q['accuracy'] * 100, 3),
            'val_quick_top3': round(val_q['top3'] * 100, 3),
            'val_tu_top1': round(val_t['accuracy'] * 100, 3),
            'val_tu_top3': round(val_t['top3'] * 100, 3),
            'val_mean_top1': round(val_score * 100, 3),
        }
        history.append(rec)

        marker = ''
        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            torch.save(net.state_dict(), best_path)
            marker = ' *BEST*'

        print(
            f"Ep {epoch:02d}/{args.epochs} | loss={rec['train_loss']:.4f} | lr={lr_now:.5f} | "
            f"QD val={rec['val_quick_top1']:.2f}% (top3 {rec['val_quick_top3']:.2f}%) | "
            f"TU val={rec['val_tu_top1']:.2f}% (top3 {rec['val_tu_top3']:.2f}%) | "
            f"{ep_sec:.1f}s{marker}",
            flush=True,
        )

    total_sec = time.monotonic() - t_start
    print(f'\nTraining done in {total_sec:.1f}s. Best epoch={best_epoch} (val mean={best_score*100:.2f}%). Evaluating TEST set...', flush=True)

    # 4. Load best validation checkpoint and evaluate holdout TEST sets (standard + 2-view TTA)
    net.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_std = {
        'quick': evaluate_split(net, ds['quick']['test'][0], ds['quick']['test'][1], device, tta=False),
        'tu': evaluate_split(net, ds['tu']['test'][0], ds['tu']['test'][1], device, tta=False),
    }
    test_tta = {
        'quick': evaluate_split(net, ds['quick']['test'][0], ds['quick']['test'][1], device, tta=True),
        'tu': evaluate_split(net, ds['tu']['test'][0], ds['tu']['test'][1], device, tta=True),
    }

    print('\n=== FINAL TEST RESULTS (Exact Same Holdout Test Sets) ===', flush=True)
    for tag, res in [('Standard', test_std), ('2-View TTA', test_tta)]:
        q, t = res['quick'], res['tu']
        print(
            f"[{tag:10s}] Quick,Draw! Top-1={q['accuracy']*100:.2f}% Top-3={q['top3']*100:.2f}% F1={q['macro_f1']*100:.2f}% | "
            f"TU-Berlin Top-1={t['accuracy']*100:.2f}% Top-3={t['top3']*100:.2f}% F1={t['macro_f1']*100:.2f}%",
            flush=True,
        )

    report = {
        'experiment': args.name,
        'config': vars(args),
        'model_params': n_params,
        'best_epoch': best_epoch,
        'total_train_seconds': round(total_sec, 1),
        'holdout_tensor_payload_sha256': cur_hashes,
        'history': history,
        'test_standard': test_std,
        'test_tta': test_tta,
    }
    (out_dir / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Saved report to {out_dir / "metrics.json"}', flush=True)


if __name__ == '__main__':
    main()
