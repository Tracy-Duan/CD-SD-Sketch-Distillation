"""SCI R3 / Phase-1 Final Master Unified Deterministic FP32 Audit:
- Evaluates ALL 33 local student checkpoints (24 prior + 9 new B-tier strengthening runs:
    B_sketchanet, B_sketchanet_cdsd,
    E3_fitnets_s6302, E3_fitnets_s2025, E3_fitnets_s42,
    MS_resnet18_sup_s2025, MS_resnet18_sup_s42, MS_resnet18_cdsd_s2025, MS_resnet18_cdsd_s42)
  + 3 cloud teachers = 36 controlled evaluations total!
- Computes exact analytical MACs for SketchANet28 alongside all prior 5 student backbones + ViT-B/16.
- Runs exact two-sided binomial McNemar tests (with hard assertion correct(B)-correct(A) == n01-n10)
  for ALL Student-vs-Student, FitNets-vs-E3/E2/E1, Sketch-a-Net, ResNet-18 3-seed, and Teacher-vs-Student pairs.
- Strict last-step rounding from raw unrounded correct/n counts for all 3-seed means, SDs, and pp deltas.
- Saves: experiments/unified_master_audit_r3.json + experiments/unified_preds/*.npz
"""
from pathlib import Path
import hashlib
import json
import math
import os
import sys
import numpy as np
import torch

ORIG_ROOT = Path(os.environ.get('DOODLE_ROOT', Path(__file__).resolve().parent.parent / 'data_prep'))
SCI_ROOT = Path(os.environ.get('CDSD_ROOT', Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ORIG_ROOT))
sys.path.insert(0, str(SCI_ROOT))

from train import CATS, splits
from train_scale import as_uint8
from run_unified_audit import (
    count_macs_exact, collect_logits_fp32, metrics_from_probs,
    fit_temperature_scaling, load_student_model as _orig_load_student_model,
)
from run_unified_audit_r2 import mcnemar_exact_binomial
from train_backbones import build_backbone
from train_resnet18_cdsd import ResNet18WithProjector
from models_extra import SketchANet28, SketchANetWithProjector, StudentFitNets


def load_any_student(name: str, device: torch.device):
    ckpt = SCI_ROOT / 'experiments' / name / 'best.pt'
    if name == 'B_sketchanet':
        m = SketchANet28(num_classes=len(CATS), dropout=0.5).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        return m.eval()
    if name == 'B_sketchanet_cdsd':
        m = SketchANetWithProjector(num_classes=len(CATS), dropout=0.5).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        return m.backbone.eval()
    if name.startswith('E3_fitnets_'):
        m = StudentFitNets(num_classes=len(CATS), width=64, dropout=0.25, hint_dim=512).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        return m.backbone.eval()
    if name.startswith('MS_resnet18_sup_'):
        m = build_backbone('resnet18', num_classes=len(CATS)).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        return m.eval()
    if name.startswith('MS_resnet18_cdsd_'):
        m = ResNet18WithProjector(num_classes=len(CATS)).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        return m.backbone.eval()
    return _orig_load_student_model(name, device)


def main():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'=== SCI R3/Phase-1 Final Master Unified FP32 Audit on {device} ===', flush=True)

    # 1. Exact MACs for all 6 student backbones + ViT-B/16 analytical
    eff_macs = []
    for arch, builder in [
        ('mobilenet_v3_small', lambda: build_backbone('mobilenet_v3_small', len(CATS))),
        ('sketchanet_28', lambda: SketchANet28(len(CATS), dropout=0.5)),
        ('efficientnet_b0', lambda: build_backbone('efficientnet_b0', len(CATS))),
        ('convnext_tiny', lambda: build_backbone('convnext_tiny', len(CATS))),
        ('sketch_resnet', lambda: build_backbone('sketch_resnet', len(CATS))),
        ('resnet18', lambda: build_backbone('resnet18', len(CATS))),
    ]:
        m = builder()
        n_params = sum(p.numel() for p in m.parameters())
        macs = count_macs_exact(m, (1, 1, 28, 28))
        eff_macs.append({
            'arch': arch, 'params': n_params, 'params_M': round(n_params / 1e6, 2),
            'fp32_size_MB': round(n_params * 4 / (1024 ** 2), 2),
            'macs': macs, 'macs_M': round(macs / 1e6, 2),
        })
    vit_macs = 14 * 14 * 768 * 3 * 16 * 16 + 12 * (197 * 768 * 2304 + 2 * 197 * 197 * 768 + 197 * 768 * 768 + 2 * 197 * 768 * 3072) + 768 * 512 + 512 * 125
    sr_macs = next(r['macs'] for r in eff_macs if r['arch'] == 'sketch_resnet')

    # 2. Load locked splits & verify 4/4 SHA-256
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

    pred_dir = SCI_ROOT / 'experiments' / 'unified_preds'
    pred_dir.mkdir(parents=True, exist_ok=True)
    all_exps = sorted([p.name for p in (SCI_ROOT / 'experiments').iterdir() if p.is_dir() and (p / 'best.pt').exists()])
    print(f'Found {len(all_exps)} local student checkpoints.', flush=True)

    unified_metrics = {}
    preds_map = {}
    cal_targets = {
        'E0_student_base', 'E1_plus_morph', 'E2_plus_logit_kd', 'E3_plus_feat_kd', 'E4_full_cdsd',
        'MS_E1_s2025', 'MS_E1_s42', 'MS_E2_s2025', 'MS_E2_s42', 'MS_E3_s2025', 'MS_E3_s42',
        'E3_vision_teacher', 'E3_fitnets_s6302', 'E3_fitnets_s2025', 'E3_fitnets_s42',
    }
    ts_results = {}

    for name in all_exps:
        model = load_any_student(name, device)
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

    # Load Teacher FP32 predictions
    clip_npz = np.load(SCI_ROOT / 'phase1b_cache' / 'clip_teacher_preds.npz')
    preds_map['CLIP_teacher'] = {
        'qd_sv': torch.from_numpy(clip_npz['qd_sv']), 'tu_sv': torch.from_numpy(clip_npz['tu_sv']),
        'qd_tta': torch.from_numpy(clip_npz['qd_tta']), 'tu_tta': torch.from_numpy(clip_npz['tu_tta']),
    }
    vis_npz = np.load(SCI_ROOT / 'phase1b_cache' / 'vision_teacher_preds.npz')
    preds_map['Vision_teacher'] = {
        'qd_sv': torch.from_numpy(vis_npz['qd_sv']), 'tu_sv': torch.from_numpy(vis_npz['tu_sv']),
        'qd_tta': torch.from_numpy(vis_npz['qd_tta']), 'tu_tta': torch.from_numpy(vis_npz['tu_tta']),
    }

    # Exact Two-Sided Binomial McNemar Tests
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
        # FitNets external feature-KD baseline pairs (all 3 seeds)
        ('s6302_FitNets_vs_E1', 'E1_plus_morph', 'E3_fitnets_s6302'),
        ('s2025_FitNets_vs_E1', 'MS_E1_s2025', 'E3_fitnets_s2025'),
        ('s42_FitNets_vs_E1', 'MS_E1_s42', 'E3_fitnets_s42'),
        ('s6302_FitNets_vs_E2', 'E2_plus_logit_kd', 'E3_fitnets_s6302'),
        ('s2025_FitNets_vs_E2', 'MS_E2_s2025', 'E3_fitnets_s2025'),
        ('s42_FitNets_vs_E2', 'MS_E2_s42', 'E3_fitnets_s42'),
        ('s6302_E3_vs_FitNets', 'E3_fitnets_s6302', 'E3_plus_feat_kd'),
        ('s2025_E3_vs_FitNets', 'E3_fitnets_s2025', 'MS_E3_s2025'),
        ('s42_E3_vs_FitNets', 'E3_fitnets_s42', 'MS_E3_s42'),
        # Pure-vision teacher control
        ('s6302_E3_clip_vs_vision', 'E3_vision_teacher', 'E3_plus_feat_kd'),
        ('s6302_E3_vision_vs_E1', 'E1_plus_morph', 'E3_vision_teacher'),
        # Cross-backbone pairs (including ResNet-18 all 3 seeds + Sketch-a-Net!)
        ('s6302_ResNet18_CDSD_vs_Sup', 'B_resnet18', 'B_resnet18_cdsd'),
        ('s2025_ResNet18_CDSD_vs_Sup', 'MS_resnet18_sup_s2025', 'MS_resnet18_cdsd_s2025'),
        ('s42_ResNet18_CDSD_vs_Sup', 'MS_resnet18_sup_s42', 'MS_resnet18_cdsd_s42'),
        ('EffNetB0_CDSD_vs_Sup', 'B_efficientnet_b0', 'B_efficientnet_b0_cdsd'),
        ('SketchANet_CDSD_vs_Sup', 'B_sketchanet', 'B_sketchanet_cdsd'),
        # Teacher vs Student exact binomial McNemar tests
        ('TeacherCLIP_vs_SketchResNet_E3', 'CLIP_teacher', 'E3_plus_feat_kd'),
        ('TeacherCLIP_vs_ResNet18_CDSD_s6302', 'CLIP_teacher', 'B_resnet18_cdsd'),
        ('TeacherCLIP_vs_EffNetB0_CDSD', 'CLIP_teacher', 'B_efficientnet_b0_cdsd'),
        ('TeacherCLIP_vs_SketchANet_CDSD', 'CLIP_teacher', 'B_sketchanet_cdsd'),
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

    # 3-Seed unrounded summaries (E1, E2, E3_fitnets, E3, ResNet18_Sup, ResNet18_CDSD)
    ms_summary = {}
    raw_accs = {}
    groups_3seed = [
        ('E1', ['E1_plus_morph', 'MS_E1_s2025', 'MS_E1_s42']),
        ('E2', ['E2_plus_logit_kd', 'MS_E2_s2025', 'MS_E2_s42']),
        ('E3_FitNets', ['E3_fitnets_s6302', 'E3_fitnets_s2025', 'E3_fitnets_s42']),
        ('E3', ['E3_plus_feat_kd', 'MS_E3_s2025', 'MS_E3_s42']),
        ('ResNet18_Sup', ['B_resnet18', 'MS_resnet18_sup_s2025', 'MS_resnet18_sup_s42']),
        ('ResNet18_CDSD', ['B_resnet18_cdsd', 'MS_resnet18_cdsd_s2025', 'MS_resnet18_cdsd_s42']),
    ]
    for key, names in groups_3seed:
        if not all(n in unified_metrics for n in names):
            continue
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

    ms_deltas = {}
    for k1, k2, tag in [
        ('E3', 'E1', 'E3_minus_E1'),
        ('E2', 'E1', 'E2_minus_E1'),
        ('E3', 'E2', 'E3_minus_E2'),
        ('E3_FitNets', 'E1', 'FitNets_minus_E1'),
        ('E3_FitNets', 'E2', 'FitNets_minus_E2'),
        ('E3', 'E3_FitNets', 'E3_minus_FitNets'),
        ('ResNet18_CDSD', 'ResNet18_Sup', 'ResNet18_CDSD_minus_Sup'),
    ]:
        if k1 in raw_accs and k2 in raw_accs:
            ms_deltas[tag] = {}
            for sk in ('sv_qd', 'sv_tu', 'tta_qd', 'tta_tu'):
                diff = float(np.mean(raw_accs[k1][sk]) - np.mean(raw_accs[k2][sk]))
                sd1 = float(np.std(raw_accs[k1][sk], ddof=1))
                sd2 = float(np.std(raw_accs[k2][sk], ddof=1))
                ms_deltas[tag][sk] = {
                    'delta_pp': round(diff, 2),
                    'sd_change_pct': round((sd1 - sd2) / sd2 * 100.0, 1) if sd2 > 0 else 0.0,
                }

    # Unrounded Table 1 helpers (SV Mean, TTA Mean, SV Dom Gap = QD - TU)
    t1_unrounded = {}
    for name, d in unified_metrics.items():
        sq = d['sv_qd']['correct'] / d['sv_qd']['n'] * 100.0
        st = d['sv_tu']['correct'] / d['sv_tu']['n'] * 100.0
        tq = d['tta_qd']['correct'] / d['tta_qd']['n'] * 100.0
        tt = d['tta_tu']['correct'] / d['tta_tu']['n'] * 100.0
        t1_unrounded[name] = {
            'sv_mean': round(0.5 * (sq + st), 2),
            'tta_mean': round(0.5 * (tq + tt), 2),
            'sv_gap_qd_minus_tu': round(sq - st, 2),
        }

    # Few-shot unrounded deltas
    fs_summary = {}
    for shots, e1n, e3n in [
        ('5', 'FS5_E1_sup', 'FS5_E3_cdsd'),
        ('10', 'FS10_E1_sup', 'FS10_E3_cdsd'),
        ('20', 'FS20_E1_sup', 'FS20_E3_cdsd'),
        ('56_full', 'E1_plus_morph', 'E3_plus_feat_kd'),
    ]:
        fs_summary[shots] = {}
        for sk in ('sv_qd', 'sv_tu', 'tta_qd', 'tta_tu'):
            a = unified_metrics[e1n][sk]; b = unified_metrics[e3n][sk]
            fs_summary[shots][sk] = {
                'e1_top1': a['top1'], 'e3_top1': b['top1'],
                'net_gain': b['correct'] - a['correct'],
                'delta_pp_unrounded': round((b['correct'] - a['correct']) / a['n'] * 100.0, 2),
            }

    out = {
        'protocol': {
            'num_local_student_checkpoints': len(all_exps),
            'num_total_controlled_evaluations': len(all_exps) + 3,
            'fp32_deterministic_count': f'{len(all_exps)} students + 2 fine-tuned teachers (CLIP Zero-Shot retains Phase 1 bf16)',
            'paired_test': 'exact_two_sided_binomial_mcnemar_uncorrected',
            'rounding_policy': 'unrounded_correct_over_n_last_step_rounding',
        },
        'holdout_sha256_verified': True,
        'holdout_sha256': holdout_sha,
        'local_train_order_sha256': train_order_sha,
        'exact_macs': eff_macs,
        'vit_b16_analytical_macs': vit_macs,
        'vit_over_sketch_resnet_mac_ratio': round(vit_macs / sr_macs, 1),
        'unified_fp32_metrics': unified_metrics,
        'table1_unrounded_derived': t1_unrounded,
        'exact_binomial_mcnemar': mcnemar_out,
        'multi_seed_3seed_unrounded': ms_summary,
        'multi_seed_deltas_unrounded': ms_deltas,
        'few_shot_unrounded': fs_summary,
        'temperature_scaling_val_fitted': ts_results,
    }
    out_path = SCI_ROOT / 'experiments' / 'unified_master_audit_r3.json'
    out_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'\nSaved R3 Master Audit -> {out_path}', flush=True)
    print('\n=== 3-SEED SUMMARY (UNROUNDED) ===')
    for k, v in ms_summary.items():
        print(f"  {k:15s} | SV QD={v['sv_qd']['top1_mean']:.2f}±{v['sv_qd']['top1_sd']:.2f} TU={v['sv_tu']['top1_mean']:.2f}±{v['sv_tu']['top1_sd']:.2f} | "
              f"TTA QD={v['tta_qd']['top1_mean']:.2f}±{v['tta_qd']['top1_sd']:.2f} TU={v['tta_tu']['top1_mean']:.2f}±{v['tta_tu']['top1_sd']:.2f}")


if __name__ == '__main__':
    main()
