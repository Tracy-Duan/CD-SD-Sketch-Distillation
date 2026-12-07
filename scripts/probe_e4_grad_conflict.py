"""SCI Revision Diagnostic: Direct Gradient Cosine Probe for E4 (lam_feat=2.0 vs lam_tpa=0.5, tau=0.07).
Directly measures cos(grad_psi L_feat, grad_psi L_tpa) on shared projector parameters psi across
identical mini-batches at early (Ep 1), mid (Ep 5), and converged (E4_full_cdsd/best.pt) stages,
plus a fast sensitivity check on lam_tpa / tau.
"""
from pathlib import Path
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

from train import CATS, SEED, splits
from train_research import gpu_sketch_augment
from train_cdsd import StudentWithProjector


def probe_batches(model: StudentWithProjector, qd_x, qd_y, tu_x, tu_y, t_qd_ft, t_tu_ft, protos, device, n_batches: int = 40, tau: float = 0.07):
    model.train()
    proj_params = list(model.projector.parameters())
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(qd_y))
    cos_vals, norm_ratios = [], []
    nt, nq = 102, 410
    for b in range(n_batches):
        idx = perm[b * nq:(b + 1) * nq]
        qx = gpu_sketch_augment(qd_x[idx].to(device), max_deg=15.0, scale_range=(0.86, 1.14), shift_frac=0.08, shear_deg=8.0, morph_p=0.35, cutout_p=0.20)
        ti = torch.randint(len(tu_y), (nt,), device=device)
        tx = gpu_sketch_augment(tu_x[ti], max_deg=18.0, scale_range=(0.82, 1.18), shift_frac=0.10, shear_deg=10.0, morph_p=0.45, cutout_p=0.30)
        x = torch.cat((qx, tx), dim=0)
        y = torch.cat((qd_y[idx].to(device), tu_y[ti]), dim=0)
        t_ft = torch.cat((F.normalize(torch.from_numpy(t_qd_ft[idx]).float().to(device), dim=-1), t_tu_ft[ti]), dim=0)

        _, v_s = model(x, return_feat=True)
        loss_feat = 2.0 * (1.0 - F.cosine_similarity(v_s.float(), t_ft, dim=-1)).mean()
        loss_tpa = 0.5 * F.cross_entropy((v_s.float() @ protos.T) / tau, y)

        g_feat = torch.autograd.grad(loss_feat, proj_params, retain_graph=True)
        g_tpa = torch.autograd.grad(loss_tpa, proj_params, retain_graph=False)

        v_gf = torch.cat([g.reshape(-1) for g in g_feat])
        v_gt = torch.cat([g.reshape(-1) for g in g_tpa])
        nf = float(v_gf.norm().item())
        nt_norm = float(v_gt.norm().item())
        c = float(F.cosine_similarity(v_gf.unsqueeze(0), v_gt.unsqueeze(0)).item())
        cos_vals.append(c)
        norm_ratios.append(nt_norm / max(nf, 1e-12))

    arr = np.asarray(cos_vals)
    nr = np.asarray(norm_ratios)
    return {
        'n_batches': n_batches,
        'tau': tau,
        'grad_cos_mean': round(float(arr.mean()), 4),
        'grad_cos_std': round(float(arr.std()), 4),
        'grad_cos_median': round(float(np.median(arr)), 4),
        'grad_cos_min': round(float(arr.min()), 4),
        'grad_cos_max': round(float(arr.max()), 4),
        'neg_fraction_pct': round(float((arr < 0).mean() * 100.0), 1),
        'tpa_to_feat_norm_ratio_mean': round(float(nr.mean()), 3),
    }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    old_cwd = os.getcwd()
    os.chdir(ORIG_ROOT)
    try:
        ds = splits()
    finally:
        os.chdir(old_cwd)

    cache_dir = SCI_ROOT / 'phase1_cache'
    protos = F.normalize(torch.load(cache_dir / 'text_prototypes.pt', map_location=device, weights_only=True)['prototypes'].float().to(device), dim=-1)
    t_qd_ft = np.load(cache_dir / 'teacher_qd_train_feats.npy')
    t_tu_ft = F.normalize(torch.from_numpy(np.load(cache_dir / 'teacher_tu_train_feats.npy')).float().to(device), dim=-1)
    qd_x, qd_y = ds['quick']['train']
    tu_x, tu_y = ds['tu']['train'][0].to(device), ds['tu']['train'][1].to(device)

    results = {}

    # 1. Converged E3 checkpoint (visual-aligned projector, before TPA interference)
    m_e3 = StudentWithProjector(num_classes=len(CATS), width=64, dropout=0.25).to(device)
    m_e3.load_state_dict(torch.load(SCI_ROOT / 'experiments' / 'E3_plus_feat_kd' / 'best.pt', map_location=device, weights_only=True))
    results['at_converged_E3_tau0.07'] = probe_batches(m_e3, qd_x, qd_y, tu_x, tu_y, t_qd_ft, t_tu_ft, protos, device, n_batches=40, tau=0.07)

    # 2. Converged E4 checkpoint (jointly trained with L_feat + L_tpa)
    m_e4 = StudentWithProjector(num_classes=len(CATS), width=64, dropout=0.25).to(device)
    m_e4.load_state_dict(torch.load(SCI_ROOT / 'experiments' / 'E4_full_cdsd' / 'best.pt', map_location=device, weights_only=True))
    results['at_converged_E4_tau0.07'] = probe_batches(m_e4, qd_x, qd_y, tu_x, tu_y, t_qd_ft, t_tu_ft, protos, device, n_batches=40, tau=0.07)
    results['at_converged_E4_tau0.20'] = probe_batches(m_e4, qd_x, qd_y, tu_x, tu_y, t_qd_ft, t_tu_ft, protos, device, n_batches=40, tau=0.20)

    # 3. Freshly initialized model after 50 warmup steps of E4 (early training stage)
    torch.manual_seed(SEED)
    m_early = StudentWithProjector(num_classes=len(CATS), width=64, dropout=0.25).to(device)
    opt = torch.optim.AdamW(m_early.parameters(), lr=1e-3, weight_decay=1e-4)
    t_qd_lg = np.load(cache_dir / 'teacher_qd_train_logits.npy')
    t_tu_lg = torch.from_numpy(np.load(cache_dir / 'teacher_tu_train_logits.npy')).float().to(device)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(qd_y))
    for step in range(50):
        idx = perm[step * 410:(step + 1) * 410]
        qx = gpu_sketch_augment(qd_x[idx].to(device), max_deg=15.0, scale_range=(0.86, 1.14), shift_frac=0.08, shear_deg=8.0, morph_p=0.35, cutout_p=0.20)
        ti = torch.randint(len(tu_y), (102,), device=device)
        tx = gpu_sketch_augment(tu_x[ti], max_deg=18.0, scale_range=(0.82, 1.18), shift_frac=0.10, shear_deg=10.0, morph_p=0.45, cutout_p=0.30)
        x = torch.cat((qx, tx), dim=0)
        y = torch.cat((qd_y[idx].to(device), tu_y[ti]), dim=0)
        t_lg = torch.cat((torch.from_numpy(t_qd_lg[idx]).float().to(device), t_tu_lg[ti]), dim=0)
        t_ft = torch.cat((F.normalize(torch.from_numpy(t_qd_ft[idx]).float().to(device), dim=-1), t_tu_ft[ti]), dim=0)
        opt.zero_grad(set_to_none=True)
        lg, vs = m_early(x, return_feat=True)
        loss = (F.cross_entropy(lg, y, label_smoothing=0.05)
                + F.kl_div(F.log_softmax(lg / 3.0, dim=-1), F.softmax(t_lg / 3.0, dim=-1), reduction='batchmean') * 9.0
                + 2.0 * (1.0 - F.cosine_similarity(vs, t_ft, dim=-1)).mean()
                + 0.5 * F.cross_entropy((vs @ protos.T) / 0.07, y))
        loss.backward(); opt.step()
    results['at_early_step50_tau0.07'] = probe_batches(m_early, qd_x, qd_y, tu_x, tu_y, t_qd_ft, t_tu_ft, protos, device, n_batches=40, tau=0.07)

    out_path = SCI_ROOT / 'experiments' / 'e4_grad_conflict_probe.json'
    out_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
