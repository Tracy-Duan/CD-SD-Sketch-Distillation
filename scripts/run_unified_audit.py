"""SCI Revision Master Audit Script (Addresses ALL GPT-6.2 Astra Audit Requirements):
1. Fixed MACs counting (Conv2d + spatially-applied Linear -> ConvNeXt-Tiny exact 209.82M; ViT-B/16 exact 17.56G MACs).
2. Separate Single-View AND TTA (sequential 2-pass & batched-2) CPU latencies (FP32, 4 threads, exact CPU model name).
3. Unified deterministic FP32 per-sample predictions exported for EVERY checkpoint to experiments/unified_preds/*.npz.
4. Exact algebraic identity verification: assert (correct_B - correct_A) == (n01 - n10) on EVERY McNemar test!
5. Full Calibration Diagnostics: NLL, Unsigned ECE, Signed Gap (mean_conf - acc), Mean Confidence,
   AND Post-Hoc Validation-Fitted Temperature Scaling (test NLL & test ECE).
6. Exact Per-Class Gain (both percentage and exact sample count +k/12 on TU-Berlin).
7. Training-order SHA-256 fingerprints for reproducibility.
"""
from pathlib import Path
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ORIG_ROOT = Path(os.environ.get('DOODLE_ROOT', Path(__file__).resolve().parent.parent / 'data_prep'))
SCI_ROOT = Path(os.environ.get('CDSD_ROOT', Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ORIG_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(SCI_ROOT))

from train import CATS, splits
from train_scale import as_uint8
from train_backbones import build_backbone
from train_cdsd import StudentWithProjector
from train_resnet18_cdsd import ResNet18WithProjector
from train_effnet_cdsd import EfficientNetB0WithProjector


def get_cpu_name() -> str:
    try:
        out = subprocess.check_output(
            ['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).Name'],
            timeout=5, text=True, stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            return out.splitlines()[0].strip()
    except Exception:
        pass
    return platform.processor() or 'Unknown CPU'


def count_macs_exact(model: nn.Module, input_shape=(1, 1, 28, 28)) -> int:
    """Exact analytical MACs (1 multiply-add = 1 MAC) for Conv2d and Linear (including spatial Linear in ConvNeXt)."""
    total_macs = [0]
    hooks = []

    def conv_hook(mod: nn.Conv2d, inp, out):
        _, cout, hout, wout = out.shape
        cin = mod.in_channels // mod.groups
        kh, kw = mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size, mod.kernel_size)
        total_macs[0] += int(cout * hout * wout * cin * kh * kw)

    def linear_hook(mod: nn.Linear, inp, out):
        # Account for ALL spatial/token positions (e.g., [B, H, W, C] in ConvNeXt or [B, N, D] in ViT)
        n_pos = out.numel() // mod.out_features
        total_macs[0] += int(n_pos * mod.in_features * mod.out_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    m_cpu = model.to('cpu').eval()
    with torch.inference_mode():
        _ = m_cpu(torch.randn(*input_shape))
    for h in hooks:
        h.remove()
    return total_macs[0]


@torch.inference_mode()
def benchmark_cpu_latencies(model: nn.Module, threads: int = 4, warmup: int = 15, runs: int = 200) -> dict:
    """Measures Single-View, Sequential 2-View TTA, and Batched-2 TTA median CPU latency (ms, FP32)."""
    m_cpu = model.to('cpu').float().eval()
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    x1 = torch.randn(1, 1, 28, 28, dtype=torch.float32)

    # 1. Single-view
    for _ in range(warmup):
        _ = m_cpu(x1)
    sv_times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = m_cpu(x1)
        sv_times.append((time.perf_counter() - t0) * 1000.0)

    # 2. Sequential TTA (2 separate forward passes + flip + softmax avg)
    for _ in range(warmup):
        _ = 0.5 * (m_cpu(x1).softmax(-1) + m_cpu(torch.flip(x1, dims=[-1])).softmax(-1))
    tta_seq_times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = 0.5 * (m_cpu(x1).softmax(-1) + m_cpu(torch.flip(x1, dims=[-1])).softmax(-1))
        tta_seq_times.append((time.perf_counter() - t0) * 1000.0)

    # 3. Batched-2 TTA (concat [x, flip(x)] -> 1 batched forward + softmax avg)
    for _ in range(warmup):
        xb = torch.cat((x1, torch.flip(x1, dims=[-1])), dim=0)
        _ = m_cpu(xb).softmax(-1).mean(dim=0, keepdim=True)
    tta_bat_times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        xb = torch.cat((x1, torch.flip(x1, dims=[-1])), dim=0)
        _ = m_cpu(xb).softmax(-1).mean(dim=0, keepdim=True)
        tta_bat_times.append((time.perf_counter() - t0) * 1000.0)

    torch.set_num_threads(prev_threads)
    return {
        'sv_ms': round(float(np.median(sv_times)), 2),
        'tta_seq_ms': round(float(np.median(tta_seq_times)), 2),
        'tta_batched_ms': round(float(np.median(tta_bat_times)), 2),
    }


@torch.inference_mode()
def collect_logits_fp32(model: nn.Module, x_cpu: torch.Tensor, device: torch.device):
    """Deterministic FP32 inference (no bfloat16 autocast, no cudnn benchmark nondeterminism)."""
    model.eval()
    lg_orig, lg_flip = [], []
    for i in range(0, len(x_cpu), 512):
        xb = x_cpu[i:i + 512].to(device, dtype=torch.float32)
        lg_orig.append(model(xb).float().cpu())
        lg_flip.append(model(torch.flip(xb, dims=[-1])).float().cpu())
    return torch.cat(lg_orig, dim=0), torch.cat(lg_flip, dim=0)


def metrics_from_probs(probs: torch.Tensor, y: torch.Tensor, n_bins: int = 15) -> dict:
    n = len(y)
    confs, preds = probs.max(dim=-1)
    correct = int((preds == y).sum().item())
    top1 = round(correct / n * 100.0, 2)
    top3_ok = int((probs.topk(3, dim=-1).indices == y[:, None]).any(1).sum().item())
    top3 = round(top3_ok / n * 100.0, 2)
    cm = torch.bincount(y * len(CATS) + preds, minlength=len(CATS) ** 2).reshape(len(CATS), -1).numpy()
    d = 2.0 * cm.diagonal()
    denom = cm.sum(0) + cm.sum(1)
    f1 = round(float(np.divide(d, denom, out=np.zeros_like(d, dtype=float), where=denom > 0).mean()) * 100.0, 2)

    accs = (preds == y).float()
    ece = 0.0
    bins_detail = []
    bounds = torch.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = bounds[b].item(), bounds[b + 1].item()
        mask = (confs > lo) & (confs <= hi) if b > 0 else (confs >= lo) & (confs <= hi)
        cnt = int(mask.sum().item())
        if cnt > 0:
            b_acc = float(accs[mask].mean().item())
            b_conf = float(confs[mask].mean().item())
            ece += (cnt / n) * abs(b_acc - b_conf)
            bins_detail.append({'lo': round(lo, 3), 'hi': round(hi, 3), 'n': cnt, 'acc': round(b_acc, 4), 'conf': round(b_conf, 4)})
    true_p = probs[torch.arange(n), y].clamp(min=1e-12)
    nll = float((-true_p.log()).mean().item())
    mean_conf = float(confs.mean().item()) * 100.0
    mean_acc = float(accs.mean().item()) * 100.0
    return {
        'n': n,
        'correct': correct,
        'top1': top1,
        'top3': top3,
        'macro_f1': f1,
        'nll': round(nll, 4),
        'ece_pct': round(ece * 100.0, 3),
        'mean_conf_pct': round(mean_conf, 2),
        'signed_gap_pct': round(mean_conf - mean_acc, 2),  # < 0 means under-confident, > 0 means over-confident
        'reliability_bins': bins_detail,
    }


def fit_temperature_scaling(val_logits: torch.Tensor, val_y: torch.Tensor) -> float:
    """Fit scalar temperature T > 0 on validation logits by minimizing NLL."""
    vl = val_logits.detach().clone()
    vy = val_y.detach().clone()
    log_T = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_T], lr=0.1, max_iter=60)

    def closure():
        opt.zero_grad()
        T = torch.exp(log_T)
        loss = F.cross_entropy(vl / T, vy)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_T).item())


def mcnemar_exact_verified(pred_a: torch.Tensor, pred_b: torch.Tensor, y: torch.Tensor) -> dict:
    ok_a = (pred_a == y)
    ok_b = (pred_b == y)
    corr_a = int(ok_a.sum().item())
    corr_b = int(ok_b.sum().item())
    n10 = int((ok_a & ~ok_b).sum().item())  # A right, B wrong
    n01 = int((~ok_a & ok_b).sum().item())  # A wrong, B right
    # Strict algebraic identity check required by reviewer!
    assert (corr_b - corr_a) == (n01 - n10), f'Identity mismatch: {corr_b - corr_a} vs {n01 - n10}'
    n_disc = n10 + n01
    if n_disc == 0:
        return {'corr_a': corr_a, 'corr_b': corr_b, 'b_wins_n01': 0, 'a_wins_n10': 0, 'net_gain': 0, 'chi2_cc': 0.0, 'p_value': 1.0}
    chi2_cc = ((abs(n01 - n10) - 1.0) ** 2) / n_disc if abs(n01 - n10) >= 1 else 0.0
    p_val = math.erfc(math.sqrt(chi2_cc / 2.0))
    return {
        'corr_a': corr_a,
        'corr_b': corr_b,
        'b_wins_n01': n01,
        'a_wins_n10': n10,
        'net_gain': n01 - n10,
        'chi2_cc': round(chi2_cc, 3),
        'p_value': float(f'{p_val:.3e}'),
    }


def load_student_model(exp_name: str, device: torch.device) -> nn.Module:
    ckpt = SCI_ROOT / 'experiments' / exp_name / 'best.pt'
    if exp_name == 'B_resnet18_cdsd':
        m = ResNet18WithProjector(num_classes=len(CATS))
    elif exp_name == 'B_efficientnet_b0_cdsd':
        m = EfficientNetB0WithProjector(num_classes=len(CATS))
    elif exp_name.startswith('B_'):
        m = build_backbone(exp_name[2:], num_classes=len(CATS))
    else:
        m = StudentWithProjector(num_classes=len(CATS), width=64, dropout=0.25)
    m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    return m.to(device).float().eval()


def main():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cpu_name = get_cpu_name()
    print(f'=== Unified FP32 Master Audit ===\nGPU: {torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU"} | CPU: {cpu_name}', flush=True)

    # 1. Efficiency benchmark (exact MACs + Single-View & TTA CPU latency)
    eff_rows = []
    for arch in ['mobilenet_v3_small', 'efficientnet_b0', 'sketch_resnet', 'resnet18', 'convnext_tiny']:
        m = build_backbone(arch, num_classes=len(CATS))
        n_params = sum(p.numel() for p in m.parameters())
        macs = count_macs_exact(m, (1, 1, 28, 28))
        lat = benchmark_cpu_latencies(m, threads=4, warmup=15, runs=200)
        eff_rows.append({
            'arch': arch,
            'params': n_params,
            'params_M': round(n_params / 1e6, 2),
            'fp32_size_MB': round(n_params * 4 / (1024 ** 2), 2),
            'macs': macs,
            'macs_M': round(macs / 1e6, 2),
            **lat,
        })
        print(f"  [Eff] {arch:20s} | {n_params/1e6:5.2f}M | MACs={macs/1e6:6.2f}M | SV={lat['sv_ms']:5.2f}ms | TTA_seq={lat['tta_seq_ms']:5.2f}ms | TTA_bat={lat['tta_batched_ms']:5.2f}ms", flush=True)

    # Analytical ViT-B/16 (224x224, N=197 tokens, 12 blocks, D=768, MLP=3072) MACs:
    # Patch embed: 14*14*768*3*16*16 = 115.61M; per block: QKV(197*768*2304) + Attn(2*197*197*768) + Out(197*768*768) + MLP(2*197*768*3072) = 1453.91M; x12 = 17446.87M; proj(768*512) + cls(512*125) = 0.46M
    vit_macs = 14 * 14 * 768 * 3 * 16 * 16 + 12 * (197 * 768 * 2304 + 2 * 197 * 197 * 768 + 197 * 768 * 768 + 2 * 197 * 768 * 3072) + 768 * 512 + 512 * 125
    sr_macs = next(r['macs'] for r in eff_rows if r['arch'] == 'sketch_resnet')
    print(f"  [Eff] ViT-B/16 (224px est) | 86.20M | MACs={vit_macs/1e9:.2f}G ({vit_macs/sr_macs:.1f}x SketchResNet)", flush=True)

    # 2. Load locked splits & compute both holdout + train-order SHA-256
    old_cwd = os.getcwd()
    os.chdir(ORIG_ROOT)
    try:
        ds = splits()
        ref = json.loads((ORIG_ROOT / 'result' / 'metrics-10k.json').read_text(encoding='utf-8'))
    finally:
        os.chdir(old_cwd)
    holdout_sha = {
        f'{k}/{s}': hashlib.sha256(as_uint8(x).tobytes()).hexdigest()
        for k, z in ds.items() for s, (x, _) in z.items() if s in ('val', 'test')
    }
    assert holdout_sha == ref['holdout_tensor_payload_sha256']
    train_order_sha = {
        'quick_train': hashlib.sha256(as_uint8(ds['quick']['train'][0]).tobytes()).hexdigest(),
        'tu_train': hashlib.sha256(as_uint8(ds['tu']['train'][0]).tobytes()).hexdigest(),
    }

    qd_val_x, qd_val_y = ds['quick']['val']
    tu_val_x, tu_val_y = ds['tu']['val']
    qd_x, qd_y = ds['quick']['test']
    tu_x, tu_y = ds['tu']['test']

    # 3. Export unified FP32 predictions for ALL completed experiments
    pred_dir = SCI_ROOT / 'experiments' / 'unified_preds'
    pred_dir.mkdir(parents=True, exist_ok=True)

    all_exps = sorted([p.name for p in (SCI_ROOT / 'experiments').iterdir() if p.is_dir() and (p / 'best.pt').exists()])
    unified_metrics = {}
    preds_map = {}

    cal_targets = {'E0_student_base', 'E1_plus_morph', 'E2_plus_logit_kd', 'E3_plus_feat_kd', 'E4_full_cdsd',
                   'MS_E1_s2025', 'MS_E1_s42', 'MS_E2_s2025', 'MS_E2_s42', 'MS_E3_s2025', 'MS_E3_s42', 'E3_vision_teacher'}
    ts_results = {}

    for name in all_exps:
        model = load_student_model(name, device)
        lq_o, lq_f = collect_logits_fp32(model, qd_x, device)
        lt_o, lt_f = collect_logits_fp32(model, tu_x, device)

        pq_sv = lq_o.softmax(dim=-1)
        pt_sv = lt_o.softmax(dim=-1)
        pq_tta = 0.5 * (pq_sv + lq_f.softmax(dim=-1))
        pt_tta = 0.5 * (pt_sv + lt_f.softmax(dim=-1))

        m_q_sv = metrics_from_probs(pq_sv, qd_y)
        m_t_sv = metrics_from_probs(pt_sv, tu_y)
        m_q_tta = metrics_from_probs(pq_tta, qd_y)
        m_t_tta = metrics_from_probs(pt_tta, tu_y)

        # Strip reliability bins from compact summary (keep for key models in ts_results)
        compact = lambda d: {k: v for k, v in d.items() if k != 'reliability_bins'}
        unified_metrics[name] = {
            'sv_qd': compact(m_q_sv), 'sv_tu': compact(m_t_sv),
            'tta_qd': compact(m_q_tta), 'tta_tu': compact(m_t_tta),
        }
        preds_map[name] = {
            'qd_sv': pq_sv.argmax(-1), 'tu_sv': pt_sv.argmax(-1),
            'qd_tta': pq_tta.argmax(-1), 'tu_tta': pt_tta.argmax(-1),
        }
        np.savez_compressed(
            pred_dir / f'{name}.npz',
            qd_id=np.arange(len(qd_y)), qd_y=qd_y.numpy(),
            qd_pred_sv=preds_map[name]['qd_sv'].numpy(), qd_pred_tta=preds_map[name]['qd_tta'].numpy(),
            qd_conf_sv=pq_sv.max(-1).values.numpy().astype(np.float16), qd_conf_tta=pq_tta.max(-1).values.numpy().astype(np.float16),
            tu_id=np.arange(len(tu_y)), tu_y=tu_y.numpy(),
            tu_pred_sv=preds_map[name]['tu_sv'].numpy(), tu_pred_tta=preds_map[name]['tu_tta'].numpy(),
            tu_conf_sv=pt_sv.max(-1).values.numpy().astype(np.float16), tu_conf_tta=pt_tta.max(-1).values.numpy().astype(np.float16),
        )
        print(f"  [FP32] {name:24s} | SV: {m_q_sv['top1']:5.2f}% ({m_q_sv['correct']}) / {m_t_sv['top1']:5.2f}% ({m_t_sv['correct']}) | "
              f"TTA: {m_q_tta['top1']:5.2f}% / {m_t_tta['top1']:5.2f}% | Gap(TTA) QD={m_q_tta['signed_gap_pct']:+.2f} TU={m_t_tta['signed_gap_pct']:+.2f}", flush=True)

        # Post-hoc temperature scaling fitted on validation set
        if name in cal_targets:
            lvq_o, _ = collect_logits_fp32(model, qd_val_x, device)
            lvt_o, _ = collect_logits_fp32(model, tu_val_x, device)
            T_qd = fit_temperature_scaling(lvq_o, qd_val_y)
            T_tu = fit_temperature_scaling(lvt_o, tu_val_y)
            # Also fit single shared T on balanced val (val_qd + val_tu)
            T_joint = fit_temperature_scaling(torch.cat((lvq_o, lvt_o), dim=0), torch.cat((qd_val_y, tu_val_y), dim=0))

            pq_sv_cal = (lq_o / T_qd).softmax(-1)
            pt_sv_cal = (lt_o / T_tu).softmax(-1)
            pq_tta_cal = 0.5 * ((lq_o / T_qd).softmax(-1) + (lq_f / T_qd).softmax(-1))
            pt_tta_cal = 0.5 * ((lt_o / T_tu).softmax(-1) + (lt_f / T_tu).softmax(-1))

            ts_results[name] = {
                'T_qd': round(T_qd, 4), 'T_tu': round(T_tu, 4), 'T_joint': round(T_joint, 4),
                'raw_sv_qd': m_q_sv, 'raw_sv_tu': m_t_sv,
                'raw_tta_qd': m_q_tta, 'raw_tta_tu': m_t_tta,
                'cal_sv_qd': compact(metrics_from_probs(pq_sv_cal, qd_y)),
                'cal_sv_tu': compact(metrics_from_probs(pt_sv_cal, tu_y)),
                'cal_tta_qd': compact(metrics_from_probs(pq_tta_cal, qd_y)),
                'cal_tta_tu': compact(metrics_from_probs(pt_tta_cal, tu_y)),
            }

    # 4. Exact Verified McNemar Tests
    mcnemar_pairs = [
        ('s6302_E3_vs_E0', 'E0_student_base', 'E3_plus_feat_kd'),
        ('s6302_E3_vs_E1', 'E1_plus_morph', 'E3_plus_feat_kd'),
        ('s2025_E3_vs_E1', 'MS_E1_s2025', 'MS_E3_s2025'),
        ('s42_E3_vs_E1', 'MS_E1_s42', 'MS_E3_s42'),
        ('s6302_E2_vs_E1', 'E1_plus_morph', 'E2_plus_logit_kd'),
        ('s2025_E2_vs_E1', 'MS_E1_s2025', 'MS_E2_s2025'),
        ('s42_E2_vs_E1', 'MS_E1_s42', 'MS_E2_s42'),
        ('s6302_E3_vs_E2', 'E2_plus_logit_kd', 'E3_plus_feat_kd'),
        ('s2025_E3_vs_E2', 'MS_E2_s2025', 'MS_E3_s2025'),
        ('s42_E3_vs_E2', 'MS_E2_s42', 'MS_E3_s42'),
        ('s6302_E3_clip_vs_vision', 'E3_vision_teacher', 'E3_plus_feat_kd'),
        ('s6302_E3_vision_vs_E1', 'E1_plus_morph', 'E3_vision_teacher'),
        ('ResNet18_CDSD_vs_Sup', 'B_resnet18', 'B_resnet18_cdsd'),
        ('EffNetB0_CDSD_vs_Sup', 'B_efficientnet_b0', 'B_efficientnet_b0_cdsd'),
    ]
    mcnemar_out = {}
    for label, a, b in mcnemar_pairs:
        if a in preds_map and b in preds_map:
            mcnemar_out[label] = {
                'sv_qd': mcnemar_exact_verified(preds_map[a]['qd_sv'], preds_map[b]['qd_sv'], qd_y),
                'sv_tu': mcnemar_exact_verified(preds_map[a]['tu_sv'], preds_map[b]['tu_sv'], tu_y),
                'tta_qd': mcnemar_exact_verified(preds_map[a]['qd_tta'], preds_map[b]['qd_tta'], qd_y),
                'tta_tu': mcnemar_exact_verified(preds_map[a]['tu_tta'], preds_map[b]['tu_tta'], tu_y),
            }

    # 5. 3-Seed E1 vs E2 vs E3 unified summary (from FP32 unified predictions!)
    ms_summary = {}
    for key, names in [
        ('E1', ['E1_plus_morph', 'MS_E1_s2025', 'MS_E1_s42']),
        ('E2', ['E2_plus_logit_kd', 'MS_E2_s2025', 'MS_E2_s42']),
        ('E3', ['E3_plus_feat_kd', 'MS_E3_s2025', 'MS_E3_s42']),
    ]:
        if all(n in unified_metrics for n in names):
            ms_summary[key] = {}
            for split_k in ('sv_qd', 'sv_tu', 'tta_qd', 'tta_tu'):
                vals = [unified_metrics[n][split_k]['top1'] for n in names]
                nlls = [unified_metrics[n][split_k]['nll'] for n in names]
                eces = [unified_metrics[n][split_k]['ece_pct'] for n in names]
                gaps = [unified_metrics[n][split_k]['signed_gap_pct'] for n in names]
                ms_summary[key][split_k] = {
                    'top1_mean': round(float(np.mean(vals)), 2),
                    'top1_sd': round(float(np.std(vals, ddof=1)), 2),
                    'nll_mean': round(float(np.mean(nlls)), 4),
                    'ece_mean': round(float(np.mean(eces)), 2),
                    'signed_gap_mean': round(float(np.mean(gaps)), 2),
                    'per_seed_top1': vals,
                }

    # 6. Per-class gain analysis (both % and exact sample counts)
    per_class = {}
    for mode, qk, tk in [('sv', 'qd_sv', 'tu_sv'), ('tta', 'qd_tta', 'tu_tta')]:
        per_class[mode] = {}
        for dom, y_true, k in [('quick', qd_y, qk), ('tu', tu_y, tk)]:
            pa = preds_map['E1_plus_morph'][k]
            pb = preds_map['E3_plus_feat_kd'][k]
            gains = []
            for c, cname in enumerate(CATS):
                mask = (y_true == c)
                nc = int(mask.sum().item())
                ca = int((pa[mask] == c).sum().item())
                cb = int((pb[mask] == c).sum().item())
                gains.append({
                    'class': cname, 'n': nc, 'e1_correct': ca, 'e3_correct': cb,
                    'delta_samples': cb - ca,
                    'e1_pct': round(ca / nc * 100.0, 2), 'e3_pct': round(cb / nc * 100.0, 2),
                    'delta_pct': round((cb - ca) / nc * 100.0, 2),
                })
            gs = sorted(gains, key=lambda r: (r['delta_samples'], r['e3_correct']), reverse=True)
            per_class[mode][dom] = {
                'n_improved': sum(1 for r in gains if r['delta_samples'] > 0),
                'n_tied': sum(1 for r in gains if r['delta_samples'] == 0),
                'n_decreased': sum(1 for r in gains if r['delta_samples'] < 0),
                'top10_improved': gs[:10],
                'bottom5': gs[-5:],
            }

    out = {
        'hardware': {'cpu': cpu_name, 'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU', 'eval_dtype': 'fp32', 'cpu_bench': {'threads': 4, 'warmup': 15, 'runs': 200}},
        'holdout_sha256': holdout_sha,
        'train_order_sha256': train_order_sha,
        'efficiency': eff_rows,
        'vit_b16_macs_analytical': {'macs': vit_macs, 'macs_G': round(vit_macs / 1e9, 2), 'ratio_vs_sketch_resnet': round(vit_macs / sr_macs, 1)},
        'unified_fp32_metrics': unified_metrics,
        'multiseed_e1_e2_e3': ms_summary,
        'mcnemar_verified': mcnemar_out,
        'temperature_scaling': ts_results,
        'per_class_e3_vs_e1': per_class,
    }
    out_path = SCI_ROOT / 'experiments' / 'unified_master_audit.json'
    out_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'\n✅ Saved unified master audit to {out_path} (ALL McNemar algebraic identities passed!)', flush=True)


if __name__ == '__main__':
    main()
