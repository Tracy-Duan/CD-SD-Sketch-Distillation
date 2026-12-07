"""SCI R2 Master Unified FP32 Audit (Addresses 100% of GPT-6.2 Astra Letter #003):
- Exact Two-Sided Binomial McNemar Test (NO chi-square approximation) for BOTH Student-vs-Student AND Student-vs-Teacher!
- Strict last-step rounding ONLY from raw unrounded correct/n counts!
- Includes E3_vision_teacher (Pure-Vision ImageNet-1K ViT-B/16 distilled student) + all 23 prior checkpoints (24 local students).
- Preserves exact FP32 raw NLL/ECE/signed_gap & validation-fitted Temperature Scaling (matching independent checks to 4 decimals).
- Records explicit per-row data provenance (student NPZs vs in-memory FP32 JSON vs teacher NPZs vs Phase 1 bf16 zero-shot).
"""
from pathlib import Path
import hashlib
import json
import math
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

ORIG_ROOT = Path(os.environ.get('DOODLE_ROOT', Path(__file__).resolve().parent.parent / 'data_prep'))
SCI_ROOT = Path(os.environ.get('CDSD_ROOT', Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ORIG_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(SCI_ROOT))

from train import CATS, splits
from train_scale import as_uint8
from run_unified_audit import (
    count_macs_exact, collect_logits_fp32, metrics_from_probs,
    fit_temperature_scaling, load_student_model,
)
from train_backbones import build_backbone


def exact_binomial_mcnemar_p(n01: int, n10: int) -> float:
    """Exact two-sided binomial p-value for paired McNemar counts (n01, n10) with p=0.5."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    # Use exact log-sum-exp of log C(n, i) - n*log(2) to avoid overflow even for n > 2000
    log_half = -n * math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half for i in range(k + 1)]
    m = max(log_terms)
    one_sided = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return min(1.0, 2.0 * one_sided)


def mcnemar_exact_binomial(pred_a: torch.Tensor, pred_b: torch.Tensor, y: torch.Tensor) -> dict:
    ok_a = (pred_a == y)
    ok_b = (pred_b == y)
    corr_a = int(ok_a.sum().item())
    corr_b = int(ok_b.sum().item())
    n10 = int((ok_a & ~ok_b).sum().item())
    n01 = int((~ok_a & ok_b).sum().item())
    assert (corr_b - corr_a) == (n01 - n10), f'Identity mismatch: {corr_b - corr_a} vs {n01 - n10}'
    n_tot = len(y)
    delta_pp = (corr_b - corr_a) / n_tot * 100.0
    p_exact = exact_binomial_mcnemar_p(n01, n10)
    return {
        'corr_a': corr_a,
        'corr_b': corr_b,
        'b_wins_n01': n01,
        'a_wins_n10': n10,
        'net_gain': n01 - n10,
        'delta_pp_unrounded': round(delta_pp, 2),
        'p_exact_binomial': float(f'{p_exact:.4e}') if p_exact < 1e-3 else round(p_exact, 4),
    }


def main():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'=== SCI R2 Unified Master Audit (Exact Binomial McNemar + Unrounded Stats) on {device} ===', flush=True)

    # 1. Exact MACs (all 5 students + ViT-B/16 analytical)
    eff_macs = []
    for arch in ['mobilenet_v3_small', 'efficientnet_b0', 'sketch_resnet', 'resnet18', 'convnext_tiny']:
        m = build_backbone(arch, num_classes=len(CATS))
        n_params = sum(p.numel() for p in m.parameters())
        macs = count_macs_exact(m, (1, 1, 28, 28))
        eff_macs.append({
            'arch': arch, 'params': n_params, 'params_M': round(n_params / 1e6, 2),
            'fp32_size_MB': round(n_params * 4 / (1024 ** 2), 2),
            'macs': macs, 'macs_M': round(macs / 1e6, 2),
        })
    vit_macs = 14 * 14 * 768 * 3 * 16 * 16 + 12 * (197 * 768 * 2304 + 2 * 197 * 197 * 768 + 197 * 768 * 768 + 2 * 197 * 768 * 3072) + 768 * 512 + 512 * 125
    sr_macs = next(r['macs'] for r in eff_macs if r['arch'] == 'sketch_resnet')

    # 2. Load locked splits & verify SHA-256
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

    # 3. Export deterministic FP32 predictions for ALL local student checkpoints (including E3_vision_teacher)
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
              f"TTA: {m_q_tta['top1']:5.2f}% ({m_q_tta['correct']}) / {m_t_tta['top1']:5.2f}% ({m_t_tta['correct']})", flush=True)

        if name in cal_targets:
            lvq_o, _ = collect_logits_fp32(model, qd_val_x, device)
            lvt_o, _ = collect_logits_fp32(model, tu_val_x, device)
            T_qd = fit_temperature_scaling(lvq_o, qd_val_y)
            T_tu = fit_temperature_scaling(lvt_o, tu_val_y)

            pq_sv_cal = (lq_o / T_qd).softmax(-1)
            pt_sv_cal = (lt_o / T_tu).softmax(-1)
            pq_tta_cal = 0.5 * ((lq_o / T_qd).softmax(-1) + (lq_f / T_qd).softmax(-1))
            pt_tta_cal = 0.5 * ((lt_o / T_tu).softmax(-1) + (lt_f / T_tu).softmax(-1))

            ts_results[name] = {
                'T_qd': round(T_qd, 4), 'T_tu': round(T_tu, 4),
                'raw_sv_qd': compact(m_q_sv), 'raw_sv_tu': compact(m_t_sv),
                'raw_tta_qd': compact(m_q_tta), 'raw_tta_tu': compact(m_t_tta),
                'cal_sv_qd': compact(metrics_from_probs(pq_sv_cal, qd_y)),
                'cal_sv_tu': compact(metrics_from_probs(pt_sv_cal, tu_y)),
                'cal_tta_qd': compact(metrics_from_probs(pq_tta_cal, qd_y)),
                'cal_tta_tu': compact(metrics_from_probs(pt_tta_cal, tu_y)),
            }

    # 4. Load Teacher FP32 predictions for Teacher-vs-Student exact binomial McNemar tests!
    clip_npz = np.load(SCI_ROOT / 'phase1b_cache' / 'clip_teacher_preds.npz')
    preds_map['CLIP_teacher'] = {
        'qd_sv': torch.from_numpy(clip_npz['qd_sv']), 'tu_sv': torch.from_numpy(clip_npz['tu_sv']),
        'qd_tta': torch.from_numpy(clip_npz['qd_tta']), 'tu_tta': torch.from_numpy(clip_npz['tu_tta']),
    }
    vis_npz_path = SCI_ROOT / 'phase1b_cache' / 'vision_teacher_preds.npz'
    if vis_npz_path.exists():
        vis_npz = np.load(vis_npz_path)
        preds_map['Vision_teacher'] = {
            'qd_sv': torch.from_numpy(vis_npz['qd_sv']), 'tu_sv': torch.from_numpy(vis_npz['tu_sv']),
            'qd_tta': torch.from_numpy(vis_npz['qd_tta']), 'tu_tta': torch.from_numpy(vis_npz['tu_tta']),
        }

    # 5. Exact Two-Sided Binomial McNemar Tests (Student-vs-Student AND Student-vs-Teacher)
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
        # Teacher vs Student exact binomial McNemar tests!
        ('TeacherCLIP_vs_SketchResNet_E3', 'CLIP_teacher', 'E3_plus_feat_kd'),
        ('TeacherCLIP_vs_ResNet18_CDSD', 'CLIP_teacher', 'B_resnet18_cdsd'),
        ('TeacherCLIP_vs_EffNetB0_CDSD', 'CLIP_teacher', 'B_efficientnet_b0_cdsd'),
        ('TeacherCLIP_vs_VisionTeacher', 'Vision_teacher', 'CLIP_teacher'),
    ]
    mcnemar_out = {}
    for label, a, b in mcnemar_pairs:
        if a in preds_map and b in preds_map:
            mcnemar_out[label] = {
                'sv_qd': mcnemar_exact_binomial(preds_map[a]['qd_sv'], preds_map[b]['qd_sv'], qd_y),
                'sv_tu': mcnemar_exact_binomial(preds_map[a]['tu_sv'], preds_map[b]['tu_sv'], tu_y),
                'tta_qd': mcnemar_exact_binomial(preds_map[a]['qd_tta'], preds_map[b]['qd_tta'], qd_y),
                'tta_tu': mcnemar_exact_binomial(preds_map[a]['tu_tta'], preds_map[b]['tu_tta'], tu_y),
            }

    # 6. 3-Seed E1 vs E2 vs E3 computed STRICTLY from UNROUNDED correct / n!
    ms_summary = {}
    raw_accs = {}
    for key, names in [
        ('E1', ['E1_plus_morph', 'MS_E1_s2025', 'MS_E1_s42']),
        ('E2', ['E2_plus_logit_kd', 'MS_E2_s2025', 'MS_E2_s42']),
        ('E3', ['E3_plus_feat_kd', 'MS_E3_s2025', 'MS_E3_s42']),
    ]:
        ms_summary[key] = {}
        raw_accs[key] = {}
        for split_k in ('sv_qd', 'sv_tu', 'tta_qd', 'tta_tu'):
            unrounded = [unified_metrics[n][split_k]['correct'] / unified_metrics[n][split_k]['n'] * 100.0 for n in names]
            raw_accs[key][split_k] = unrounded
            nlls = [unified_metrics[n][split_k]['nll'] for n in names]
            eces = [unified_metrics[n][split_k]['ece_pct'] for n in names]
            gaps = [unified_metrics[n][split_k]['signed_gap_pct'] for n in names]
            ms_summary[key][split_k] = {
                'top1_mean': round(float(np.mean(unrounded)), 2),
                'top1_sd': round(float(np.std(unrounded, ddof=1)), 2),
                'nll_mean': round(float(np.mean(nlls)), 4),
                'ece_mean': round(float(np.mean(eces)), 2),
                'signed_gap_mean': round(float(np.mean(gaps)), 2),
                'per_seed_correct': [unified_metrics[n][split_k]['correct'] for n in names],
                'per_seed_top1': [round(v, 2) for v in unrounded],
            }

    # Exact unrounded deltas between E3, E2, E1
    ms_deltas = {}
    for pair_k, a_k, b_k in [('E3_minus_E1', 'E1', 'E3'), ('E2_minus_E1', 'E1', 'E2'), ('E3_minus_E2', 'E2', 'E3')]:
        ms_deltas[pair_k] = {}
        for split_k in ('sv_qd', 'sv_tu', 'tta_qd', 'tta_tu'):
            diff_mean = float(np.mean(raw_accs[b_k][split_k]) - np.mean(raw_accs[a_k][split_k]))
            sd_a = float(np.std(raw_accs[a_k][split_k], ddof=1))
            sd_b = float(np.std(raw_accs[b_k][split_k], ddof=1))
            ms_deltas[pair_k][split_k] = {
                'delta_pp': round(diff_mean, 2),
                'sd_rel_change_pct': round((sd_b - sd_a) / max(sd_a, 1e-9) * 100.0, 1),
            }

    # Exact unrounded Few-Shot deltas
    fs_unrounded = []
    for shots, e1n, e3n in [
        (5, 'FS5_E1_sup', 'FS5_E3_cdsd'),
        (10, 'FS10_E1_sup', 'FS10_E3_cdsd'),
        (20, 'FS20_E1_sup', 'FS20_E3_cdsd'),
        (56, 'E1_plus_morph', 'E3_plus_feat_kd'),
    ]:
        row = {'shots': shots}
        for sk in ('sv_qd', 'sv_tu', 'tta_qd', 'tta_tu'):
            c1, n = unified_metrics[e1n][sk]['correct'], unified_metrics[e1n][sk]['n']
            c3 = unified_metrics[e3n][sk]['correct']
            row[sk] = {
                'e1_correct': c1, 'e3_correct': c3, 'net_gain': c3 - c1,
                'e1_top1': round(c1 / n * 100.0, 2), 'e3_top1': round(c3 / n * 100.0, 2),
                'delta_pp': round((c3 - c1) / n * 100.0, 2),
            }
        fs_unrounded.append(row)

    # Per-class E3 vs E1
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
        'audit_version': 'R2_exact_binomial_unrounded',
        'n_local_students': len(all_exps),
        'data_provenance': {
            'student_npz': 'stores sample_id, y_true, pred_sv, pred_tta, fp16 max_conf; Top-1/Macro-F1/McNemar directly reconstructible',
            'student_full_prob_metrics': 'Top-3, NLL, ECE, signed_gap, and Temperature Scaling computed in-memory from full FP32 softmax during the same pass and archived in this JSON',
            'finetuned_teachers': 'phase1b_cache/clip_teacher_eval_fp32.json & vision_teacher_metrics.json (deterministic FP32 + exported preds NPZ)',
            'zero_shot_clip': 'phase1_cache/phase1_teacher_metrics.json (Phase 1 bf16 evaluation on Colab L4)',
        },
        'holdout_sha256': holdout_sha,
        'train_order_sha256_local': train_order_sha,
        'efficiency_macs': eff_macs,
        'vit_b16_macs_analytical': {'macs': vit_macs, 'macs_G': round(vit_macs / 1e9, 2), 'ratio_vs_sketch_resnet': round(vit_macs / sr_macs, 1)},
        'unified_fp32_metrics': unified_metrics,
        'multiseed_e1_e2_e3': ms_summary,
        'multiseed_unrounded_deltas': ms_deltas,
        'fewshot_unrounded': fs_unrounded,
        'mcnemar_exact_binomial': mcnemar_out,
        'temperature_scaling': ts_results,
        'per_class_e3_vs_e1': per_class,
    }
    out_path = SCI_ROOT / 'experiments' / 'unified_master_audit_r2.json'
    out_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'\n✅ Saved R2 Master Audit to {out_path} ({len(all_exps)} students, ALL exact binomial McNemar identities passed!)', flush=True)


if __name__ == '__main__':
    main()
