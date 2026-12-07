"""Generate Two New Publication Figures Required for The Visual Computer / JVCI Submission:
  1. figures/fig0_cdsd_framework.png (+ .pdf):
     Two-stage CD-SD architecture & deployment pipeline diagram (vector-clean).
  2. figures/fig5_qualitative_sketches.png (+ .pdf):
     Real locked test-set 28x28 sketches comparing deterministic FP32 E1 vs. E3 (seed 6302),
     showing (a) TU-Berlin E1-wrong -> E3-correct, (b) Quick, Draw! E1-wrong -> E3-correct,
     and (c) honest failure / E3-regression cases, with exact deterministic selection rules
     archived to experiments/qualitative_examples_index.json.
"""
from pathlib import Path
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ORIG_ROOT = Path(os.environ.get('DOODLE_ROOT', Path(__file__).resolve().parent.parent / 'data_prep'))
SCI_ROOT = Path(os.environ.get('CDSD_ROOT', Path(__file__).resolve().parent.parent))
FIG_DIR = SCI_ROOT / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ORIG_ROOT))

from train import CATS, splits

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.0,
    'axes.titlesize': 9.5,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def draw_box(ax, x, y, w, h, title, body='', fc='#F8FAFC', ec='#1B365D', lw=1.4,
             title_color='#1B365D', body_color='#334155', ls='-', fontsize=8.4, title_size=8.9):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0.012,rounding_size=0.018',
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3
    )
    ax.add_patch(box)
    if body:
        ax.text(x + w / 2, y + h * 0.67, title, ha='center', va='center',
                fontsize=title_size, fontweight='bold', color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, body, ha='center', va='center',
                fontsize=fontsize - 0.6, color=body_color, linespacing=1.22, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center',
                fontsize=title_size, fontweight='bold', color=title_color, linespacing=1.2, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color='#334155', lw=1.4, ls='-', rad=0.0, label='', lx=None, ly=None, label_color=None):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle='-|>,head_length=6,head_width=3.5',
        connectionstyle=f'arc3,rad={rad}',
        color=color, linewidth=lw, linestyle=ls, zorder=5
    )
    ax.add_patch(arr)
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(tx, ty, label, ha='center', va='center', fontsize=7.6,
                fontweight='bold', color=label_color or color,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.88), zorder=6)


def make_fig0_framework():
    fig, ax = plt.subplots(figsize=(11.2, 5.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Outer stage background panels
    # Stage 1 panel (top)
    p1 = FancyBboxPatch((0.012, 0.575), 0.976, 0.395, boxstyle='round,pad=0.008,rounding_size=0.018',
                        facecolor='#F0F6FC', edgecolor='#93C5FD', linewidth=1.2, zorder=1)
    ax.add_patch(p1)
    ax.text(0.025, 0.948, 'Stage 1: Offline 224×224 (Upsampled) CLIP Teacher Adaptation & Caching (Cloud GPU, Once)',
            fontsize=9.4, fontweight='bold', color='#1E3A8A', va='center', zorder=2)

    # Stage 2 panel (bottom left + center)
    p2 = FancyBboxPatch((0.012, 0.03), 0.725, 0.490, boxstyle='round,pad=0.008,rounding_size=0.018',
                        facecolor='#F0FDF4', edgecolor='#86EFAC', linewidth=1.2, zorder=1)
    ax.add_patch(p2)
    ax.text(0.025, 0.496, 'Stage 2: Local 28×28 Student Training with CD-SD (Offline Cache)',
            fontsize=9.3, fontweight='bold', color='#14532D', va='center', zorder=2)

    # Stage 3 panel (bottom right: Deployment)
    p3 = FancyBboxPatch((0.752, 0.03), 0.236, 0.490, boxstyle='round,pad=0.008,rounding_size=0.018',
                        facecolor='#FFFBEB', edgecolor='#FCD34D', linewidth=1.2, zorder=1)
    ax.add_patch(p3)
    ax.text(0.870, 0.496, 'Interactive CPU Inference', fontsize=9.4, fontweight='bold',
            color='#92400E', ha='center', va='center', zorder=2)

    # --- Stage 1 nodes ---
    draw_box(ax, 0.028, 0.655, 0.145, 0.22, '28×28 Sketch x',
             'Unaugmented raster\n105k QD + 7k TU\n(125 shared classes)',
             fc='#FFFFFF', ec='#2563EB')
    draw_box(ax, 0.208, 0.655, 0.155, 0.22, 'Cross-Res Preproc',
             'Invert polarity (1 − x)\nBilinear 224×224 RGB\n(64× spatial pixels)',
             fc='#FFFFFF', ec='#2563EB')
    draw_box(ax, 0.400, 0.655, 0.215, 0.22, 'Adapted CLIP ViT-B/16',
             'Frozen blocks 0–7 & text enc.\nUnfrozen blocks 8–11 + proj\nCosine prototype head (4 ep)',
             fc='#DBEAFE', ec='#1D4ED8', lw=1.6)
    draw_box(ax, 0.655, 0.780, 0.145, 0.125, 'Cached Soft Logits',
             'z_t ∈ R^125 (fp16)\nUnaugmented pass',
             fc='#FFFFFF', ec='#1E40AF', fontsize=8.0)
    draw_box(ax, 0.655, 0.615, 0.145, 0.125, 'Cached Visual Feats',
             'v_t ∈ S^511 (fp16)\nUnit L2-normalized',
             fc='#FFFFFF', ec='#1E40AF', fontsize=8.0)
    draw_box(ax, 0.830, 0.655, 0.140, 0.22, 'Offline Disk Cache',
             '136.1 MiB (142.7 MB)\nReused across all\nseeds & backbones',
             fc='#EFF6FF', ec='#1E3A8A', ls='--')

    draw_arrow(ax, 0.173, 0.765, 0.208, 0.765, '#1D4ED8')
    draw_arrow(ax, 0.363, 0.765, 0.400, 0.765, '#1D4ED8')
    draw_arrow(ax, 0.615, 0.795, 0.655, 0.840, '#1D4ED8')
    draw_arrow(ax, 0.615, 0.735, 0.655, 0.680, '#1D4ED8')
    draw_arrow(ax, 0.800, 0.840, 0.830, 0.795, '#1E40AF', ls='--')
    draw_arrow(ax, 0.800, 0.680, 0.830, 0.735, '#1E40AF', ls='--')

    # --- Stage 2 nodes ---
    draw_box(ax, 0.028, 0.18, 0.145, 0.23, 'GPU Sketch Aug A(x)',
             '80% QD + 20% TU batch\nFlip + Affine + Cutout\n3×3 Morph dilate/erode',
             fc='#FFFFFF', ec='#15803D')
    draw_box(ax, 0.208, 0.18, 0.170, 0.23, '28×28 CNN Student',
             'SketchResNet (7.91M)\nor ResNet-18 / EffNet-B0\n/ Sketch-a-Net  →  h_s',
             fc='#DCFCE7', ec='#15803D', lw=1.6)
    draw_box(ax, 0.422, 0.310, 0.135, 0.135, 'Linear Classifier',
             'z_s = W_cls h_s + b\n(125 logits)',
             fc='#FFFFFF', ec='#15803D', fontsize=8.0)
    draw_box(ax, 0.422, 0.080, 0.135, 0.175, 'Projector g_ψ',
             '2-layer MLP (R^d→R^512)\nv_s = g_ψ(h_s)/‖g_ψ‖₂\n[Training-Only!]',
             fc='#FEF2F2', ec='#DC2626', lw=1.5, ls='--', title_color='#991B1B', body_color='#7F1D1D', fontsize=7.6)
    draw_box(ax, 0.590, 0.300, 0.132, 0.155, 'CE + Logit KD',
             'L_CE (ε=0.05)\n+ λ_KL T² D_KL(z_t‖z_s)\n(λ_KL=1, T=3)',
             fc='#FFFFFF', ec='#0F766E', fontsize=7.8)
    draw_box(ax, 0.590, 0.090, 0.132, 0.155, 'Cosine Feat KD',
             'λ_feat (1 − v_sᵀ v_t)\n(λ_feat=2.0)\n[No frozen text TPA*]',
             fc='#FFFFFF', ec='#0F766E', fontsize=7.8)

    draw_arrow(ax, 0.100, 0.655, 0.100, 0.41, '#475569', ls=':', label='same x', lx=0.058, ly=0.548)
    draw_arrow(ax, 0.173, 0.295, 0.208, 0.295, '#15803D')
    draw_arrow(ax, 0.378, 0.33, 0.422, 0.375, '#15803D', label='h_s', lx=0.398, ly=0.375)
    draw_arrow(ax, 0.378, 0.25, 0.422, 0.170, '#DC2626', ls='--')
    draw_arrow(ax, 0.557, 0.377, 0.590, 0.377, '#0F766E')
    draw_arrow(ax, 0.557, 0.167, 0.590, 0.167, '#0F766E')

    # Clean orthogonal routing in the white corridor y=0.542-0.556 (zero overlap with Stage 2 title!)
    # z_t: from right side of Cached Soft Logits -> down gap x=0.812 -> corridor y=0.554 -> into CE + Logit KD
    ax.plot([0.745, 0.812, 0.812, 0.656, 0.656], [0.780, 0.780, 0.554, 0.554, 0.460],
            color='#1E40AF', lw=1.35, ls='--', zorder=5)
    draw_arrow(ax, 0.656, 0.480, 0.656, 0.455, '#1E40AF', ls='--')
    ax.text(0.755, 0.554, 'cached z_t', ha='center', va='center', fontsize=7.5, fontweight='bold',
            color='#1E40AF', bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='#BFDBFE', lw=0.7), zorder=6)

    # v_t: from bottom of Cached Visual Feats -> corridor y=0.540 -> down gap x=0.573 -> right into Cosine Feat KD
    ax.plot([0.710, 0.710, 0.573, 0.573], [0.615, 0.540, 0.540, 0.205],
            color='#0F766E', lw=1.35, ls='--', zorder=5)
    draw_arrow(ax, 0.573, 0.205, 0.590, 0.205, '#0F766E', ls='--')
    ax.text(0.625, 0.540, 'cached v_t', ha='center', va='center', fontsize=7.5, fontweight='bold',
            color='#0F766E', bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='#99F6E4', lw=0.7), zorder=6)

    # --- Stage 3 Deployment ---
    draw_box(ax, 0.772, 0.320, 0.196, 0.125, 'Discard Projector g_ψ',
             'Zero extra params, MACs,\nor latency at inference',
             fc='#FEF3C7', ec='#D97706', title_color='#92400E', fontsize=7.8)
    draw_box(ax, 0.772, 0.160, 0.196, 0.125, '28×28 CNN Only',
             'SketchResNet: 7.91M params\n401.17M MACs (43.8× fewer)',
             fc='#FFFFFF', ec='#B45309', title_color='#78350F', fontsize=7.8)
    draw_box(ax, 0.772, 0.048, 0.196, 0.085, '4.07 ms CPU (SV)',
             '18.6× faster forward arch. vs. CLIP',
             fc='#FEF9C3', ec='#A16207', title_color='#713F12', fontsize=7.5)

    draw_arrow(ax, 0.722, 0.380, 0.772, 0.380, '#B45309', lw=1.6)
    draw_arrow(ax, 0.870, 0.320, 0.870, 0.285, '#B45309')
    draw_arrow(ax, 0.870, 0.160, 0.870, 0.133, '#B45309')

    ax.text(0.015, 0.006,
            '*Adding frozen zero-shot text-prototype cross-entropy (E4) co-occurs with negative projector gradients (40/40 batches at E4, mean cos = −0.675).',
            fontsize=7.5, style='italic', color='#64748B')

    fig.tight_layout(pad=0.3)
    for ext in ('png', 'pdf'):
        out = FIG_DIR / f'fig0_cdsd_framework.{ext}'
        fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('Saved figures/fig0_cdsd_framework.png and .pdf')


def make_fig5_qualitative():
    old_cwd = os.getcwd()
    os.chdir(ORIG_ROOT)
    try:
        ds = splits()
    finally:
        os.chdir(old_cwd)

    e1_npz = np.load(SCI_ROOT / 'experiments' / 'unified_preds' / 'E1_plus_morph.npz')
    e3_npz = np.load(SCI_ROOT / 'experiments' / 'unified_preds' / 'E3_plus_feat_kd.npz')

    tu_x = ds['tu']['test'][0][:, 0].numpy()
    qd_x = ds['quick']['test'][0][:, 0].numpy()
    tu_y = e1_npz['tu_y']; tu_e1 = e1_npz['tu_pred_sv']; tu_e3 = e3_npz['tu_pred_sv']
    qd_y = e1_npz['qd_y']; qd_e1 = e1_npz['qd_pred_sv']; qd_e3 = e3_npz['qd_pred_sv']

    # Deterministic Selection Rule 1: TU-Berlin E1-wrong -> E3-correct (SV FP32)
    # Pick top-6 highest-gain classes (net E3-E1 SV gain descending, tie-break class_id ascending),
    # then pick the first test sample index in each class where E1 != y and E3 == y.
    tu_gains = []
    for c in range(len(CATS)):
        m = (tu_y == c)
        g = int((tu_e3[m] == c).sum()) - int((tu_e1[m] == c).sum())
        corr_ids = np.where(m & (tu_e1 != tu_y) & (tu_e3 == tu_y))[0]
        if len(corr_ids) > 0:
            tu_gains.append((-g, c, int(corr_ids[0])))
    tu_gains.sort()
    tu_improved = [x[2] for x in tu_gains[:6]]

    # Deterministic Selection Rule 2: Quick, Draw! E1-wrong -> E3-correct (SV FP32)
    # Pick top-6 highest-gain classes (net E3-E1 SV gain descending, tie-break class_id ascending),
    # then pick the first test sample index in each class where E1 != y and E3 == y.
    qd_gains = []
    for c in range(len(CATS)):
        m = (qd_y == c)
        g = int((qd_e3[m] == c).sum()) - int((qd_e1[m] == c).sum())
        corr_ids = np.where(m & (qd_e1 != qd_y) & (qd_e3 == qd_y))[0]
        if len(corr_ids) > 0:
            qd_gains.append((-g, c, int(corr_ids[0])))
    qd_gains.sort()
    qd_improved = [x[2] for x in qd_gains[:6]]

    # Deterministic Selection Rule 3: Honest Failure / Regression Cases (SV FP32)
    # First 3 distinct-class TU-Berlin regressions (E1==y, E3!=y) + first 3 distinct-class QD regressions (E1==y, E3!=y)
    tu_reg, seen_c = [], set()
    for idx in np.where((tu_e1 == tu_y) & (tu_e3 != tu_y))[0]:
        c = int(tu_y[idx])
        if c not in seen_c:
            seen_c.add(c); tu_reg.append(int(idx))
        if len(tu_reg) == 3:
            break
    qd_reg, seen_c = [], set()
    for idx in np.where((qd_e1 == qd_y) & (qd_e3 != qd_y))[0]:
        c = int(qd_y[idx])
        if c not in seen_c:
            seen_c.add(c); qd_reg.append(int(idx))
        if len(qd_reg) == 3:
            break

    fig, axes = plt.subplots(3, 6, figsize=(11.2, 6.6), gridspec_kw={'hspace': 0.66, 'wspace': 0.18})
    row_titles = [
        '(a) TU-Berlin Locked Test: E1 Wrong → E3 (CD-SD) Corrected (Top-6 Gain Classes, First Fixed Sample)',
        '(b) Quick, Draw! Locked Test: E1 Wrong → E3 (CD-SD) Corrected (Top-6 Gain Classes, First Fixed Sample)',
        '(c) Regression Cases (E1 Correct → E3 Wrong): Left 3 = TU-Berlin, Right 3 = Quick, Draw! (First 3 Distinct Classes)',
    ]

    records = {'rule': {
        'row_a': 'Top-6 TU-Berlin classes by net (E3 - E1) SV gain (tie-break class_id asc); first test index with E1!=y and E3==y',
        'row_b': 'Top-6 Quick, Draw! classes by net (E3 - E1) SV gain (tie-break class_id asc); first test index with E1!=y and E3==y',
        'row_c': 'First 3 distinct-class TU-Berlin and first 3 distinct-class Quick, Draw! SV regressions (E1==y and E3!=y)',
    }, 'samples': []}

    def plot_cell(ax, img, gt_idx, p1_idx, p3_idx, dom, sid, is_reg=False):
        # Display-only contrast normalization for crisp print legibility (TU strokes are faint after 28x28 BOX resize)
        disp = np.clip(img / max(float(img.max()), 1e-6), 0.0, 1.0)
        disp = np.power(disp, 0.72) if dom == 'TU' else disp
        ax.imshow(1.0 - disp, cmap='gray', vmin=0.0, vmax=1.0, interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        border_c = '#16A34A' if not is_reg else '#DC2626'
        for sp in ax.spines.values():
            sp.set_edgecolor(border_c)
            sp.set_linewidth(1.4)
        gt = CATS[gt_idx]; p1 = CATS[p1_idx]; p3 = CATS[p3_idx]
        ax.set_title(f'GT: {gt}', fontsize=8.2, fontweight='bold', color='#0F172A', pad=3)
        c1 = '#DC2626' if not is_reg else '#16A34A'
        c3 = '#16A34A' if not is_reg else '#DC2626'
        ax.set_xlabel(f'E1: {p1}\nE3: {p3}', fontsize=7.4, color='#1E293B', labelpad=3)
        # Color-coded tag badge in corner
        ax.text(0.03, 0.96, f'{dom} #{sid}', transform=ax.transAxes, fontsize=6.4,
                va='top', ha='left', color='#475569',
                bbox=dict(boxstyle='square,pad=0.12', fc='white', ec='none', alpha=0.78))
        ax.text(0.97, 0.04, '✓' if not is_reg else '✗', transform=ax.transAxes, fontsize=9.0,
                fontweight='bold', va='bottom', ha='right', color=c3)
        records['samples'].append({
            'domain': dom, 'test_index': int(sid), 'type': 'regression' if is_reg else 'corrected',
            'y_true': gt, 'e1_pred_sv': p1, 'e3_pred_sv': p3,
        })

    for j, sid in enumerate(tu_improved):
        plot_cell(axes[0, j], tu_x[sid], int(tu_y[sid]), int(tu_e1[sid]), int(tu_e3[sid]), 'TU', sid, is_reg=False)
    for j, sid in enumerate(qd_improved):
        plot_cell(axes[1, j], qd_x[sid], int(qd_y[sid]), int(qd_e1[sid]), int(qd_e3[sid]), 'QD', sid, is_reg=False)
    for j, sid in enumerate(tu_reg):
        plot_cell(axes[2, j], tu_x[sid], int(tu_y[sid]), int(tu_e1[sid]), int(tu_e3[sid]), 'TU', sid, is_reg=True)
    for j, sid in enumerate(qd_reg):
        plot_cell(axes[2, 3 + j], qd_x[sid], int(qd_y[sid]), int(qd_e1[sid]), int(qd_e3[sid]), 'QD', sid, is_reg=True)

    # Row subtitles positioned cleanly above each row
    for r, title in enumerate(row_titles):
        pos = axes[r, 0].get_position()
        fig.text(0.065, pos.y1 + 0.036, title, fontsize=9.0, fontweight='bold', color='#1B365D', ha='left')

    for ext in ('png', 'pdf'):
        out = FIG_DIR / f'fig5_qualitative_sketches.{ext}'
        fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)

    idx_out = SCI_ROOT / 'experiments' / 'qualitative_examples_index.json'
    idx_out.write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(f'Saved figures/fig5_qualitative_sketches.png/.pdf and {idx_out}')


if __name__ == '__main__':
    make_fig0_framework()
    make_fig5_qualitative()
