import os
"""Generate 4 publication-grade 300-DPI PNG + Vector PDF quantitative figures
derived 100% from unified_master_audit_r3.json (deterministic FP32, unrounded-first last-step rounding).
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCI_ROOT = Path(os.environ.get('CDSD_ROOT', Path(__file__).resolve().parent.parent))
EXP_DIR = SCI_ROOT / 'experiments'
FIG_DIR = SCI_ROOT / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial'],
    'font.size': 9.8,
    'axes.titlesize': 10.6,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--',
    'legend.frameon': True,
    'legend.framealpha': 0.92,
    'legend.edgecolor': '#CBD5E1',
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

C_BLUE = '#1D4ED8'
C_TEAL = '#0F766E'
C_AMBER = '#D97706'
C_RED = '#DC2626'
C_SLATE = '#475569'
C_PURPLE = '#7C3AED'
C_GREEN = '#15803D'


def load_json(p: Path):
    return json.loads(p.read_text(encoding='utf-8'))


def save_both(fig, stem: str):
    for ext in ('png', 'pdf'):
        fig.savefig(FIG_DIR / f'{stem}.{ext}')
    plt.close(fig)


def make_fig1(r3, clip_eval):
    um = r3['unified_fp32_metrics']
    ms = r3['multi_seed_3seed_unrounded']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9), gridspec_kw={'width_ratios': [1.28, 1.24]})

    # Panel (a): Single-View Progressive Ablation + FitNets + Pure-Vision Control (Seed 6302)
    names = ['E0_student_base', 'E1_plus_morph', 'E2_plus_logit_kd', 'E3_fitnets_s6302', 'E3_plus_feat_kd', 'E4_full_cdsd', 'E3_vision_teacher']
    labels = ['E0\nBase CE', 'E1\n+Morph\nAug', 'E2\n+Logit\nKD', 'E3-Fit\n+L2\nHint', 'E3\n+Cosine\nFeat', 'E4\n+Frozen\nTPA', 'E3-Vis\n(IN1K\nViT-B)']
    qd = [um[n]['sv_qd']['top1'] for n in names]
    tu = [um[n]['sv_tu']['top1'] for n in names]
    x = np.arange(len(labels))
    w = 0.36

    b1 = ax1.bar(x - w / 2, qd, w, label='Quick, Draw! (Single-View)', color=C_BLUE, alpha=0.90)
    b2 = ax1.bar(x + w / 2, tu, w, label='TU-Berlin (Single-View)', color=C_TEAL, alpha=0.90)

    t_qd = clip_eval['single_view']['quick_test']['top1']
    t_tu = clip_eval['single_view']['tu_test']['top1']
    ax1.axhline(t_qd, color=C_BLUE, linestyle='--', linewidth=1.25, alpha=0.75, label=f'CLIP Teacher SV QD ({t_qd:.2f}%)')
    ax1.axhline(t_tu, color=C_TEAL, linestyle=':', linewidth=1.45, alpha=0.85, label=f'CLIP Teacher SV TU ({t_tu:.2f}%)')

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.22, f'{h:.2f}', ha='center', va='bottom', fontsize=6.8, fontweight='bold')

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2)
    ax1.set_ylim(67.5, 86.4)
    ax1.set_ylabel('FP32 Single-View Top-1 Accuracy (%)')
    ax1.set_title('(a) Ablation, FitNets-Style L2 & Pure-Vision Control (Seed 6302, SV)')
    ax1.legend(loc='lower right', fontsize=7.4, ncol=2)

    # Panel (b): 3-Seed Decomposition (E1 vs E2 vs E3-FitNets vs E3 Cosine)
    cats = ['QD\n(SV)', 'QD\n(TTA)', 'TU\n(SV)', 'TU\n(TTA)']
    keys = ['sv_qd', 'tta_qd', 'sv_tu', 'tta_tu']
    x2 = np.arange(len(cats))
    w2 = 0.20

    for idx, (mkey, lbl, col) in enumerate([
        ('E1', 'E1: Supervised + Morph', '#94A3B8'),
        ('E2', 'E2: + Logit KD', C_AMBER),
        ('E3_FitNets', 'E3-FitNets: + Linear L2 Hint', C_GREEN),
        ('E3', 'E3: + Cosine Feat KD', C_BLUE),
    ]):
        means = [ms[mkey][k]['top1_mean'] for k in keys]
        sds = [ms[mkey][k]['top1_sd'] for k in keys]
        pos = x2 + (idx - 1.5) * w2
        ax2.bar(pos, means, w2, yerr=sds, capsize=2.5, label=lbl, color=col, alpha=0.92, edgecolor='#334155', linewidth=0.45)
        for p, m, s in zip(pos, means, sds):
            ax2.text(p, m + s + 0.14, f'{m:.2f}', ha='center', va='bottom', fontsize=6.6,
                     fontweight='bold', color='#1E293B', rotation=90)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(78.0, 85.4)
    ax2.set_ylabel('3-Seed Mean ± SD Top-1 (%)')
    ax2.set_title('(b) 3-Seed Comparison: E1 vs. E2 vs. FitNets vs. E3 (6302, 2025, 42)')
    ax2.legend(loc='lower right', fontsize=7.4)

    fig.tight_layout()
    save_both(fig, 'fig1_ablation_and_multiseed')


def make_fig2(r3):
    fs_dict = r3['few_shot_unrounded']
    order = ['5', '10', '20', '56_full']
    x_pos = np.arange(len(order))

    e1_tu = [fs_dict[k]['sv_tu']['e1_top1'] for k in order]
    e3_tu = [fs_dict[k]['sv_tu']['e3_top1'] for k in order]
    d_tu = [fs_dict[k]['sv_tu']['delta_pp_unrounded'] for k in order]

    e1_qd = [fs_dict[k]['sv_qd']['e1_top1'] for k in order]
    e3_qd = [fs_dict[k]['sv_qd']['e3_top1'] for k in order]
    d_qd = [fs_dict[k]['sv_qd']['delta_pp_unrounded'] for k in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    ax1.plot(x_pos, e1_tu, marker='s', linewidth=2.0, markersize=7, color=C_SLATE, linestyle='--', label='E1: Supervised + Morph (SV)')
    ax1.plot(x_pos, e3_tu, marker='o', linewidth=2.4, markersize=7.5, color=C_TEAL, label='E3: Full-Teacher CD-SD (SV)')
    ax1.fill_between(x_pos, e1_tu, e3_tu, color=C_TEAL, alpha=0.14)
    for s, y3, d in zip(x_pos, e3_tu, d_tu):
        ax1.annotate(f'+{d:.2f} pp', xy=(s, y3), xytext=(0, 9), textcoords='offset points',
                     ha='center', fontsize=8.8, fontweight='bold', color=C_TEAL)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(['5-shot\n(625 TU)', '10-shot\n(1,250 TU)', '20-shot\n(2,500 TU)', 'Full 56-shot\n(7,000 TU)'])
    ax1.set_xlabel('Student TU Budget (Teacher: 7,000 TU; Val: 22.5k QD + 1.5k TU)')
    ax1.set_ylabel('TU-Berlin FP32 Single-View Top-1 (%)')
    ax1.set_ylim(64.0, 84.0)
    ax1.set_title('(a) Student-Side TU Label-Budget Ablation (Single Draw)')
    ax1.legend(loc='lower right', fontsize=8.4)

    ax2.plot(x_pos, e1_qd, marker='s', linewidth=2.0, markersize=7, color=C_SLATE, linestyle='--', label='E1: Supervised + Morph (SV)')
    ax2.plot(x_pos, e3_qd, marker='o', linewidth=2.4, markersize=7.5, color=C_BLUE, label='E3: Full-Teacher CD-SD (SV)')
    ax2.fill_between(x_pos, e1_qd, e3_qd, color=C_BLUE, alpha=0.12)
    for s, y3, d in zip(x_pos, e3_qd, d_qd):
        ax2.annotate(f'+{d:.2f}', xy=(s, y3), xytext=(0, 8), textcoords='offset points',
                     ha='center', fontsize=8.8, fontweight='bold', color=C_BLUE)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(['5-shot', '10-shot', '20-shot', 'Full 56-shot'])
    ax2.set_xlabel('Student TU Budget (Concurrent 105k QD Retained)')
    ax2.set_ylabel('Quick, Draw! FP32 Single-View Top-1 (%)')
    ax2.set_ylim(80.2, 84.0)
    ax2.set_title('(b) Concurrent Source-Domain Accuracy (Quick, Draw!)')
    ax2.legend(loc='lower right', fontsize=8.4)

    fig.tight_layout()
    save_both(fig, 'fig2_fewshot_tu_berlin')


def make_fig3(r3, clip_eval):
    um = r3['unified_fp32_metrics']
    eff = {r['arch']: r for r in r3['exact_macs']}
    t1 = r3['table1_unrounded_derived']
    mc = r3['exact_binomial_mcnemar']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), gridspec_kw={'width_ratios': [1.22, 1.24]})

    clip_sv_mean = 0.5 * (clip_eval['single_view']['quick_test']['correct'] / 22500 + clip_eval['single_view']['tu_test']['correct'] / 1500) * 100.0
    pts = [
        ('MobileNetV3-S', eff['mobilenet_v3_small']['macs_M'], t1['B_mobilenet_v3_small']['sv_mean'], C_SLATE, 'o'),
        ('EfficientNet-B0 (Sup)', eff['efficientnet_b0']['macs_M'], t1['B_efficientnet_b0']['sv_mean'], C_SLATE, 's'),
        ('EfficientNet-B0 + CD-SD', eff['efficientnet_b0']['macs_M'], t1['B_efficientnet_b0_cdsd']['sv_mean'], C_TEAL, 'D'),
        ('Sketch-a-Net (Sup)', eff['sketchanet_28']['macs_M'], t1['B_sketchanet']['sv_mean'], C_SLATE, 'P'),
        ('Sketch-a-Net + CD-SD', eff['sketchanet_28']['macs_M'], t1['B_sketchanet_cdsd']['sv_mean'], C_GREEN, 'P'),
        ('ConvNeXt-Tiny', eff['convnext_tiny']['macs_M'], t1['B_convnext_tiny']['sv_mean'], C_RED, 'X'),
        ('SketchResNet (E1)', eff['sketch_resnet']['macs_M'], t1['E1_plus_morph']['sv_mean'], C_AMBER, 's'),
        ('SketchResNet + FitNets', eff['sketch_resnet']['macs_M'], t1['E3_fitnets_s6302']['sv_mean'], C_GREEN, '^'),
        ('SketchResNet + CD-SD', eff['sketch_resnet']['macs_M'], t1['E3_plus_feat_kd']['sv_mean'], C_BLUE, '*'),
        ('ResNet-18 (Sup)', eff['resnet18']['macs_M'], t1['B_resnet18']['sv_mean'], C_SLATE, 's'),
        ('ResNet-18 + CD-SD', eff['resnet18']['macs_M'], t1['B_resnet18_cdsd']['sv_mean'], C_PURPLE, 'D'),
        ('CLIP ViT-B/16 (224px)', 17563.5, clip_sv_mean, '#111827', '^'),
    ]
    offsets = {
        'MobileNetV3-S': (8, -6),
        'EfficientNet-B0 (Sup)': (-35, -24),
        'EfficientNet-B0 + CD-SD': (-42, 8),
        'Sketch-a-Net (Sup)': (7, -20),
        'Sketch-a-Net + CD-SD': (7, 5),
        'ConvNeXt-Tiny': (8, -12),
        'SketchResNet (E1)': (-102, -18),
        'SketchResNet + FitNets': (-128, 16),
        'SketchResNet + CD-SD': (-128, -10),
        'ResNet-18 (Sup)': (8, -14),
        'ResNet-18 + CD-SD': (8, 5),
        'CLIP ViT-B/16 (224px)': (-74, -28),
    }
    for name, macs, acc, col, mk in pts:
        sz = 145 if mk == '*' else (88 if 'FitNets' in name else 78)
        zo = 6 if 'FitNets' in name else (5 if mk == '*' else 4)
        ax1.scatter(macs, acc, s=sz, color=col, marker=mk, zorder=zo, edgecolors='white', linewidth=0.75)
        dx, dy = offsets[name]
        fw = 'bold' if ('CD-SD' in name or 'FitNets' in name or 'CLIP' in name) else 'normal'
        ap = dict(arrowstyle='-', color=col, lw=0.7, alpha=0.75) if name in ('SketchResNet + FitNets', 'SketchResNet + CD-SD') else None
        ax1.annotate(f'{name}\n({acc:.2f}%)', xy=(macs, acc), xytext=(dx, dy), textcoords='offset points',
                     fontsize=7.1, fontweight=fw, color=col, arrowprops=ap)

    ax1.set_xscale('log')
    ax1.set_xlim(3.0, 38000)
    ax1.set_ylim(67.5, 85.0)
    ax1.set_xlabel('Compute Cost: MACs (Millions, Log Scale; 1 MAC = 1 Mul-Add)')
    ax1.set_ylabel('Equal-Weight Dual-Domain Single-View Top-1 (%)')
    ax1.set_title('(a) Selected Models: Accuracy vs. Analytical MACs (Seed 6302)')

    # Panel (b): 4 Architectures across 3 Backbone Families (Seed 6302, Single-View, with exact McNemar markers)
    groups = ['Sketch-a-Net\nQD', 'Sketch-a-Net\nTU', 'EffNet-B0\nQD', 'EffNet-B0\nTU',
              'SketchRes\nQD', 'SketchRes\nTU', 'ResNet-18\nQD', 'ResNet-18\nTU']
    pairs = [
        ('B_sketchanet', 'B_sketchanet_cdsd', 'sv_qd', 'SketchANet_CDSD_vs_Sup'),
        ('B_sketchanet', 'B_sketchanet_cdsd', 'sv_tu', 'SketchANet_CDSD_vs_Sup'),
        ('B_efficientnet_b0', 'B_efficientnet_b0_cdsd', 'sv_qd', 'EffNetB0_CDSD_vs_Sup'),
        ('B_efficientnet_b0', 'B_efficientnet_b0_cdsd', 'sv_tu', 'EffNetB0_CDSD_vs_Sup'),
        ('E1_plus_morph', 'E3_plus_feat_kd', 'sv_qd', 's6302_E3_vs_E1'),
        ('E1_plus_morph', 'E3_plus_feat_kd', 'sv_tu', 's6302_E3_vs_E1'),
        ('B_resnet18', 'B_resnet18_cdsd', 'sv_qd', 's6302_ResNet18_CDSD_vs_Sup'),
        ('B_resnet18', 'B_resnet18_cdsd', 'sv_tu', 's6302_ResNet18_CDSD_vs_Sup'),
    ]
    sup_vals = [um[a][sk]['top1'] for a, _, sk, _ in pairs]
    kd_vals = [um[b][sk]['top1'] for _, b, sk, _ in pairs]
    deltas = [(um[b][sk]['correct'] - um[a][sk]['correct']) / um[a][sk]['n'] * 100.0 for a, b, sk, _ in pairs]
    pvals = [mc[mk][sk]['p_exact_binomial'] for _, _, sk, mk in pairs]

    def p_tag(p):
        if p < 1e-3:
            return '***'
        if p < 1e-2:
            return '**'
        if p < 0.05:
            return '*'
        return 'ns'

    x = np.arange(len(groups))
    w = 0.35
    ax2.bar(x - w / 2, sup_vals, w, label='Supervised + Morph (SV)', color='#94A3B8', edgecolor='#475569')
    ax2.bar(x + w / 2, kd_vals, w, label='+ CD-SD (SV)', color=C_PURPLE, alpha=0.90)
    for i, (d, pv) in enumerate(zip(deltas, pvals)):
        ax2.text(x[i] + w / 2, kd_vals[i] + 0.18, f'+{d:.2f}\n({p_tag(pv)})',
                 ha='center', va='bottom', fontsize=6.6, fontweight='bold', color=C_PURPLE, linespacing=1.05)
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=7.2, rotation=22, ha='right')
    ax2.set_ylim(72.0, 86.2)
    ax2.set_ylabel('FP32 Single-View Top-1 Accuracy (%)')
    ax2.set_title('(b) Cross-Architecture Point Estimates (Seed 6302, SV)')
    ax2.legend(loc='upper left', fontsize=7.8)

    fig.tight_layout()
    save_both(fig, 'fig3_pareto_and_cross_arch')


def make_fig4(r2_pc, grad_probe):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={'width_ratios': [1.26, 1.05]})

    pc = r2_pc['per_class_e3_vs_e1']['tta']['tu']
    rows = sorted(pc['top10_improved'] + pc['bottom5'], key=lambda r: (r['delta_samples'], r['e3_correct']))
    names = [r['class'] for r in rows]
    deltas = [r['delta_pct'] for r in rows]
    dsamps = [r['delta_samples'] for r in rows]
    colors = [C_TEAL if d > 0 else C_RED for d in deltas]

    y_pos = np.arange(len(names))
    ax1.barh(y_pos, deltas, color=colors, alpha=0.88, edgecolor='#334155', linewidth=0.5)
    ax1.axvline(0, color='#0F172A', linewidth=1.0)
    for y, d, ds in zip(y_pos, deltas, dsamps):
        off = 0.8 if d >= 0 else -0.8
        ha = 'left' if d >= 0 else 'right'
        ax1.text(d + off, y, f'{ds:+d}/12 ({d:+.1f}%)', va='center', ha=ha, fontsize=7.5, fontweight='bold',
                 color=C_TEAL if d > 0 else C_RED)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=8.5)
    ax1.set_xlim(-39.5, 39.5)
    ax1.set_xlabel('TU-Berlin TTA Top-1 Delta: E3 − E1 (% and samples / 12)')
    ax1.set_title('(a) Per-Class Impact on TU-Berlin (48 ↑ / 54 = / 23 ↓)')

    # Panel (b): Direct Weighted Projector Gradient Probe (40 batches)
    order = ['at_early_step50_tau0.07', 'at_converged_E3_tau0.07', 'at_converged_E4_tau0.07', 'at_converged_E4_tau0.20']
    glabels = ['Fresh-Init\nStep 50\n(τ=0.07)', 'Converged E3\n(No TPA)\n(τ=0.07)', 'Converged E4\n(Joint Opt)\n(τ=0.07)', 'Converged E4\n(Probed τ=0.20)']
    gmeans = [grad_probe[k]['grad_cos_mean'] for k in order]
    gsds = [grad_probe[k]['grad_cos_std'] for k in order]
    gnegs = [grad_probe[k]['neg_fraction_pct'] for k in order]
    gcols = [C_AMBER, C_TEAL, C_RED, '#991B1B']

    gx = np.arange(len(order))
    ax2.bar(gx, gmeans, 0.56, yerr=gsds, capsize=4, color=gcols, alpha=0.90, edgecolor='#1E293B', linewidth=0.6)
    ax2.axhline(0, color='#0F172A', linewidth=1.1)
    for x, m, s, neg in zip(gx, gmeans, gsds, gnegs):
        va = 'top' if m < 0 else 'bottom'
        y_txt = m - s - 0.04 if m < 0 else m + s + 0.03
        neg_str = f'{neg:.1f}%' if neg % 1 != 0 else f'{neg:.0f}%'
        ax2.text(x, y_txt, f'{m:+.4f}\n({neg_str} neg)', ha='center', va=va, fontsize=7.8, fontweight='bold', color='#1E293B')
    ax2.set_xticks(gx)
    ax2.set_xticklabels(glabels, fontsize=8.0)
    ax2.set_ylim(-1.05, 0.27)
    ax2.set_ylabel('Weighted Grad Cosine cos(∇ψ(2L_feat), ∇ψ(0.5L_TPA))')
    ax2.set_title('(b) Shared-Projector Gradient Cosine Probe (40 Batches)')

    fig.tight_layout()
    save_both(fig, 'fig4_per_class_and_diagnostics')


if __name__ == '__main__':
    r3 = load_json(EXP_DIR / 'unified_master_audit_r3.json')
    r2 = load_json(EXP_DIR / 'unified_master_audit_r2.json')
    clip_eval = load_json(SCI_ROOT / 'phase1b_cache' / 'clip_teacher_eval_fp32.json')
    grad_probe = load_json(EXP_DIR / 'e4_grad_conflict_probe.json')
    make_fig1(r3, clip_eval)
    make_fig2(r3)
    make_fig3(r3, clip_eval)
    make_fig4(r2, grad_probe)
    print('All 4 quantitative figures (PNG + PDF) regenerated from unified_master_audit_r3.json!')
