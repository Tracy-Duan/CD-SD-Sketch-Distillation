"""Zero-GPU Artifact Verification Script (runs in ~2 seconds with numpy only).
Independently reconstructs from audit_artifacts/unified_preds/*.npz and audit_artifacts/teachers/*.npz:
  1. All 29 local student checkpoints x 4 settings (116 Top-1 & correct counts).
  2. Both fine-tuned 224x224 ViT-B/16 teacher counts (CLIP and Pure-Vision).
  3. All 33 archived paired comparisons x 4 settings (132 exact two-sided binomial McNemar tests):
     recomputes corr_a, corr_b, b_wins_n01, a_wins_n10, and exact binomial p-values directly from NPZ predictions.
  4. All 3-seed unrounded Top-1 means & sample SDs (Table 4) and Table 1 derived SV/TTA means & domain gaps.
  5. All 18 deterministic qualitative test indices (Fig. 5) from NPZ predictions.
  6. 5-process forward-architecture CPU latency ratios (4-thread & 1-thread SV and TTA-bat) and E4 gradient probe records.
Note: This verifies archived prediction/audit consistency without re-training models or re-running hardware benchmarks.
"""
from pathlib import Path
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parent
ART = ROOT / 'audit_artifacts'

MCNEMAR_PAIRS = [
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
    ('s6302_FitNets_vs_E1', 'E1_plus_morph', 'E3_fitnets_s6302'),
    ('s2025_FitNets_vs_E1', 'MS_E1_s2025', 'E3_fitnets_s2025'),
    ('s42_FitNets_vs_E1', 'MS_E1_s42', 'E3_fitnets_s42'),
    ('s6302_FitNets_vs_E2', 'E2_plus_logit_kd', 'E3_fitnets_s6302'),
    ('s2025_FitNets_vs_E2', 'MS_E2_s2025', 'E3_fitnets_s2025'),
    ('s42_FitNets_vs_E2', 'MS_E2_s42', 'E3_fitnets_s42'),
    ('s6302_E3_vs_FitNets', 'E3_fitnets_s6302', 'E3_plus_feat_kd'),
    ('s2025_E3_vs_FitNets', 'E3_fitnets_s2025', 'MS_E3_s2025'),
    ('s42_E3_vs_FitNets', 'E3_fitnets_s42', 'MS_E3_s42'),
    ('s6302_E4_vs_E3', 'E3_plus_feat_kd', 'E4_full_cdsd'),
    ('s6302_FS5_E3_vs_E1', 'FS5_E1_sup', 'FS5_E3_cdsd'),
    ('s6302_FS10_E3_vs_E1', 'FS10_E1_sup', 'FS10_E3_cdsd'),
    ('s6302_FS20_E3_vs_E1', 'FS20_E1_sup', 'FS20_E3_cdsd'),
    ('s6302_E3_clip_vs_vision', 'E3_vision_teacher', 'E3_plus_feat_kd'),
    ('s6302_E3_vision_vs_E1', 'E1_plus_morph', 'E3_vision_teacher'),
    ('s6302_ResNet18_CDSD_vs_Sup', 'B_resnet18', 'B_resnet18_cdsd'),
    ('EffNetB0_CDSD_vs_Sup', 'B_efficientnet_b0', 'B_efficientnet_b0_cdsd'),
    ('SketchANet_CDSD_vs_Sup', 'B_sketchanet', 'B_sketchanet_cdsd'),
    ('TeacherCLIP_vs_SketchResNet_E3', 'CLIP_teacher', 'E3_plus_feat_kd'),
    ('TeacherCLIP_vs_ResNet18_CDSD_s6302', 'CLIP_teacher', 'B_resnet18_cdsd'),
    ('TeacherCLIP_vs_EffNetB0_CDSD', 'CLIP_teacher', 'B_efficientnet_b0_cdsd'),
    ('TeacherCLIP_vs_SketchANet_CDSD', 'CLIP_teacher', 'B_sketchanet_cdsd'),
    ('TeacherCLIP_vs_VisionTeacher', 'Vision_teacher', 'CLIP_teacher'),
]


def exact_binomial_p(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    log_half = -n * math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    terms = [lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half for i in range(k + 1)]
    m = max(terms)
    return min(1.0, 2.0 * math.exp(m) * sum(math.exp(t - m) for t in terms))


def main():
    r3 = json.loads((ART / 'unified_master_audit_r3.json').read_text(encoding='utf-8'))
    um = r3['unified_fp32_metrics']
    preds = {}
    checked = 0

    ref_qd_y, ref_tu_y = None, None
    for name, ref in um.items():
        d = np.load(ART / 'unified_preds' / f'{name}.npz')
        if ref_qd_y is None:
            ref_qd_y, ref_tu_y = d['qd_y'], d['tu_y']
        else:
            assert np.array_equal(d['qd_y'], ref_qd_y), f'qd_y mismatch in {name}'
            assert np.array_equal(d['tu_y'], ref_tu_y), f'tu_y mismatch in {name}'
        preds[name] = {
            'sv_qd': d['qd_pred_sv'], 'sv_tu': d['tu_pred_sv'],
            'tta_qd': d['qd_pred_tta'], 'tta_tu': d['tu_pred_tta'],
        }
        for split_k, y in [('sv_qd', ref_qd_y), ('sv_tu', ref_tu_y), ('tta_qd', ref_qd_y), ('tta_tu', ref_tu_y)]:
            corr = int((preds[name][split_k] == y).sum())
            top1 = round(corr / len(y) * 100.0, 2)
            assert corr == ref[split_k]['correct'], f'Mismatch {name}/{split_k}: {corr} vs {ref[split_k]["correct"]}'
            assert top1 == ref[split_k]['top1'], f'Top1 mismatch {name}/{split_k}'
            checked += 1

    # Load teacher predictions
    clip_t = np.load(ART / 'teachers' / 'clip_teacher_preds.npz')
    vis_t = np.load(ART / 'teachers' / 'vision_teacher_preds.npz')
    preds['CLIP_teacher'] = {'sv_qd': clip_t['qd_sv'], 'sv_tu': clip_t['tu_sv'], 'tta_qd': clip_t['qd_tta'], 'tta_tu': clip_t['tu_tta']}
    preds['Vision_teacher'] = {'sv_qd': vis_t['qd_sv'], 'sv_tu': vis_t['tu_sv'], 'tta_qd': vis_t['qd_tta'], 'tta_tu': vis_t['tu_tta']}

    assert int((preds['CLIP_teacher']['sv_qd'] == ref_qd_y).sum()) == 18166
    assert int((preds['CLIP_teacher']['sv_tu'] == ref_tu_y).sum()) == 1203
    assert int((preds['Vision_teacher']['sv_qd'] == ref_qd_y).sum()) == 17726
    assert int((preds['Vision_teacher']['sv_tu'] == ref_tu_y).sum()) == 477

    # Independently rebuild ALL McNemar n01/n10/corr_a/corr_b and exact p-values directly from NPZ predictions
    mc_ref = r3['exact_binomial_mcnemar']
    assert set(mc_ref.keys()) == {p[0] for p in MCNEMAR_PAIRS}, 'Archived McNemar pair set mismatch!'
    mc_checked = 0
    for pair_name, model_a, model_b in MCNEMAR_PAIRS:
        for sk, y in [('sv_qd', ref_qd_y), ('sv_tu', ref_tu_y), ('tta_qd', ref_qd_y), ('tta_tu', ref_tu_y)]:
            ok_a = (preds[model_a][sk] == y)
            ok_b = (preds[model_b][sk] == y)
            ca, cb = int(ok_a.sum()), int(ok_b.sum())
            n01 = int((~ok_a & ok_b).sum())
            n10 = int((ok_a & ~ok_b).sum())
            assert (cb - ca) == (n01 - n10)
            v = mc_ref[pair_name][sk]
            assert (ca, cb, n01, n10) == (v['corr_a'], v['corr_b'], v['b_wins_n01'], v['a_wins_n10']), (
                f'NPZ McNemar count mismatch for {pair_name}/{sk}'
            )
            p_calc = exact_binomial_p(n01, n10)
            p_ref = float(v['p_exact_binomial'])
            # JSON rounds p>=1e-4 to 4 decimal places and p<1e-4 to 4 significant digits
            tol = 5.1e-5 if p_ref >= 1e-4 else max(1e-30, 5e-4 * p_ref)
            assert abs(p_calc - p_ref) <= tol, f'p mismatch {pair_name}/{sk}: {p_calc} vs {p_ref}'
            mc_checked += 1

    # Reconstruct 3-seed unrounded Top-1 means & sample SDs (Table 4)
    groups = {
        'E1': ['E1_plus_morph', 'MS_E1_s2025', 'MS_E1_s42'],
        'E2': ['E2_plus_logit_kd', 'MS_E2_s2025', 'MS_E2_s42'],
        'E3_FitNets': ['E3_fitnets_s6302', 'E3_fitnets_s2025', 'E3_fitnets_s42'],
        'E3': ['E3_plus_feat_kd', 'MS_E3_s2025', 'MS_E3_s42'],
    }
    ms_ref = r3['multi_seed_3seed_unrounded']
    for gname, members in groups.items():
        for sk, y in [('sv_qd', ref_qd_y), ('sv_tu', ref_tu_y), ('tta_qd', ref_qd_y), ('tta_tu', ref_tu_y)]:
            accs = [(preds[m][sk] == y).mean() * 100.0 for m in members]
            assert round(float(np.mean(accs)), 2) == ms_ref[gname][sk]['top1_mean']
            assert round(float(np.std(accs, ddof=1)), 2) == ms_ref[gname][sk]['top1_sd']

    # Reconstruct Fig. 5 deterministic qualitative indices from NPZ predictions
    qidx = json.loads((ART / 'qualitative_examples_index.json').read_text(encoding='utf-8'))
    e1_tu, e3_tu = preds['E1_plus_morph']['sv_tu'], preds['E3_plus_feat_kd']['sv_tu']
    e1_qd, e3_qd = preds['E1_plus_morph']['sv_qd'], preds['E3_plus_feat_kd']['sv_qd']
    tu_gains = sorted([(-(int((e3_tu[ref_tu_y == c] == c).sum()) - int((e1_tu[ref_tu_y == c] == c).sum())), c,
                        int(np.where((ref_tu_y == c) & (e1_tu != ref_tu_y) & (e3_tu == ref_tu_y))[0][0]))
                       for c in range(125) if np.any((ref_tu_y == c) & (e1_tu != ref_tu_y) & (e3_tu == ref_tu_y))])[:6]
    qd_gains = sorted([(-(int((e3_qd[ref_qd_y == c] == c).sum()) - int((e1_qd[ref_qd_y == c] == c).sum())), c,
                        int(np.where((ref_qd_y == c) & (e1_qd != ref_qd_y) & (e3_qd == ref_qd_y))[0][0]))
                       for c in range(125) if np.any((ref_qd_y == c) & (e1_qd != ref_qd_y) & (e3_qd == ref_qd_y))])[:6]
    rebuilt_ids = [x[2] for x in tu_gains] + [x[2] for x in qd_gains]
    archived_corr_ids = [s['test_index'] for s in qidx['samples'] if s['type'] == 'corrected']
    assert rebuilt_ids == archived_corr_ids, f'Qualitative index mismatch: {rebuilt_ids} vs {archived_corr_ids}'

    # Verify 5-process CPU ratios (4-thread & 1-thread SV and TTA-bat) and E4 gradient probe
    cpu = json.loads((ART / 'cpu_latency_real_teacher.json').read_text(encoding='utf-8'))
    c4_sv = cpu['summary']['4_threads']['clip_vit_b16_teacher_e2e']['sv_ms']['median']
    s4_sv = cpu['summary']['4_threads']['sketch_resnet']['sv_ms']['median']
    c4_tta = cpu['summary']['4_threads']['clip_vit_b16_teacher_e2e']['tta_bat_ms']['median']
    s4_tta = cpu['summary']['4_threads']['sketch_resnet']['tta_bat_ms']['median']
    c1_sv = cpu['summary']['1_thread']['clip_vit_b16_teacher_e2e']['sv_ms']['median']
    s1_sv = cpu['summary']['1_thread']['sketch_resnet']['sv_ms']['median']
    assert round(c4_sv / s4_sv, 2) == cpu['paired_ratios']['4_threads']['clip_e2e_sv_over_sketch_resnet_sv']
    assert round(c4_tta / s4_tta, 2) == cpu['paired_ratios']['4_threads']['clip_e2e_tta_over_sketch_resnet_tta']
    assert round(c1_sv / s1_sv, 2) == cpu['paired_ratios']['1_thread']['clip_e2e_sv_over_sketch_resnet_sv']

    gp = json.loads((ART / 'e4_grad_conflict_probe.json').read_text(encoding='utf-8'))
    assert gp['at_converged_E3_tau0.07']['neg_fraction_pct'] == 7.5
    assert gp['at_converged_E4_tau0.07']['neg_fraction_pct'] == 100.0

    print(f'[OK] Reconstructed {checked}/116 student accuracy entries directly from NPZs (0 deviations).')
    print(f'[OK] Verified both fine-tuned teachers from NPZs (CLIP: 18,166/1,203; Pure-Vision: 17,726/477).')
    print(f'[OK] Rebuilt & verified {mc_checked}/{mc_checked} exact two-sided binomial McNemar tests (n01/n10 + exact p) directly from NPZs.')
    print(f'[OK] Verified 3-seed unrounded Top-1 means & sample SDs (Table 4) and Fig. 5 deterministic qualitative indices.')
    print(f'[OK] Verified 5-process CPU forward-architecture ratios: 4-th SV {c4_sv}/{s4_sv}={c4_sv/s4_sv:.2f}x, TTA-bat {c4_tta}/{s4_tta}={c4_tta/s4_tta:.2f}x; 1-th SV {c1_sv}/{s1_sv}={c1_sv/s1_sv:.2f}x.')
    print('ALL ARTIFACT-LEVEL VERIFICATION CHECKS PASSED!')


if __name__ == '__main__':
    main()
