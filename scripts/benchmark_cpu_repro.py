"""SCI R2 Reproducible Multi-Process CPU Latency Benchmark (Addresses GPT-6.2 Letter #003 §1.2).
Runs N=5 independent fresh Python subprocesses under documented OS power scheme and AC/battery state,
measuring FP32 latency for all 5 student backbones (SV, TTA-seq, TTA-batched) AND same-machine ViT-B/16 (224x224)
at both threads=4 (archived protocol) and threads=1 (single-thread P-core edge baseline).
Saves every individual process run to experiments/cpu_latency_repro.json.
"""
from pathlib import Path
import argparse
import json
import os
import platform
import subprocess
import sys
import time
import numpy as np

SCI_ROOT = Path(os.environ.get('CDSD_ROOT', Path(__file__).resolve().parent.parent))
ORIG_ROOT = Path(os.environ.get('DOODLE_ROOT', Path(__file__).resolve().parent.parent / 'data_prep'))
PY = sys.executable


def get_system_env() -> dict:
    info = {'os': platform.platform(), 'python': sys.version.split()[0]}
    for key, ps_cmd in [
        ('cpu', '(Get-CimInstance Win32_Processor).Name'),
        ('power_scheme', 'powercfg /getactivescheme'),
        ('battery_status', '(Get-CimInstance Win32_Battery | Select-Object -First 1).BatteryStatus'),
        ('estimated_charge_pct', '(Get-CimInstance Win32_Battery | Select-Object -First 1).EstimatedChargeRemaining'),
    ]:
        try:
            out = subprocess.check_output(['powershell', '-NoProfile', '-Command', ps_cmd], timeout=5, text=True, stderr=subprocess.DEVNULL).strip()
            info[key] = out.splitlines()[0].strip() if out else 'N/A'
        except Exception:
            info[key] = 'N/A'
    # BatteryStatus: 2 = AC Power Connected, 1 = Discharging on battery
    info['ac_connected'] = (info.get('battery_status') in ('2', '6', '7', '8', '9'))
    return info


def worker_run(threads: int):
    import torch
    import torchvision.models as tvm
    sys.path.insert(0, str(ORIG_ROOT))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(SCI_ROOT))
    from train_backbones import build_backbone

    torch.set_num_threads(threads)
    res = {'threads': threads, 'torch': torch.__version__, 'pid': os.getpid(), 'models': {}}

    with torch.inference_mode():
        x28 = torch.randn(1, 1, 28, 28, dtype=torch.float32)
        for arch in ['mobilenet_v3_small', 'efficientnet_b0', 'sketch_resnet', 'resnet18', 'convnext_tiny']:
            m = build_backbone(arch, num_classes=125).to('cpu').float().eval()
            for _ in range(15):
                _ = m(x28)
            sv = []
            for _ in range(200):
                t0 = time.perf_counter(); _ = m(x28); sv.append((time.perf_counter() - t0) * 1000.0)

            for _ in range(15):
                _ = 0.5 * (m(x28).softmax(-1) + m(torch.flip(x28, dims=[-1])).softmax(-1))
            tseq = []
            for _ in range(200):
                t0 = time.perf_counter()
                _ = 0.5 * (m(x28).softmax(-1) + m(torch.flip(x28, dims=[-1])).softmax(-1))
                tseq.append((time.perf_counter() - t0) * 1000.0)

            for _ in range(15):
                xb = torch.cat((x28, torch.flip(x28, dims=[-1])), dim=0)
                _ = m(xb).softmax(-1).mean(dim=0, keepdim=True)
            tbat = []
            for _ in range(200):
                t0 = time.perf_counter()
                xb = torch.cat((x28, torch.flip(x28, dims=[-1])), dim=0)
                _ = m(xb).softmax(-1).mean(dim=0, keepdim=True)
                tbat.append((time.perf_counter() - t0) * 1000.0)

            res['models'][arch] = {
                'sv_ms': round(float(np.median(sv)), 2),
                'tta_seq_ms': round(float(np.median(tseq)), 2),
                'tta_bat_ms': round(float(np.median(tbat)), 2),
            }

        # Standard torchvision.models.vit_b_16(weights=None) reference backbone (224x224x3 RGB, default 1000-class ImageNet head; excludes 28->224 preprocessing and differs from OpenCLIP / 125-class cosine teacher heads)
        vit = tvm.vit_b_16(weights=None).to('cpu').float().eval()
        x224 = torch.randn(1, 3, 224, 224, dtype=torch.float32)
        for _ in range(5):
            _ = vit(x224)
        v_sv = []
        for _ in range(30):
            t0 = time.perf_counter(); _ = vit(x224); v_sv.append((time.perf_counter() - t0) * 1000.0)
        res['models']['vit_b_16_224'] = {'sv_ms': round(float(np.median(v_sv)), 2)}

    print('JSON_OUT:' + json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', type=int, default=0, help='If >0, run single worker with given thread count')
    ap.add_argument('--n-procs', type=int, default=5)
    args = ap.parse_args()

    if args.worker > 0:
        worker_run(args.worker)
        return

    env = get_system_env()
    print('=== Reproducible Multi-Process CPU Latency Benchmark ===', flush=True)
    print(json.dumps(env, indent=2, ensure_ascii=False), flush=True)

    all_runs = {}
    summary = {}
    for threads in (4, 1):
        runs = []
        for idx in range(1, args.n_procs + 1):
            out = subprocess.check_output([PY, __file__, '--worker', str(threads)], text=True)
            payload = next(ln[len('JSON_OUT:'):] for ln in out.splitlines() if ln.startswith('JSON_OUT:'))
            row = json.loads(payload)
            row['run_idx'] = idx
            runs.append(row)
            sr = row['models']['sketch_resnet']
            vt = row['models']['vit_b_16_224']
            print(f"  [threads={threads} | proc {idx}/{args.n_procs}] SketchResNet SV={sr['sv_ms']:.2f}ms TTA_bat={sr['tta_bat_ms']:.2f}ms | ViT-B/16 SV={vt['sv_ms']:.1f}ms", flush=True)
        all_runs[f'threads_{threads}'] = runs

        s_th = {}
        for arch in ['mobilenet_v3_small', 'efficientnet_b0', 'sketch_resnet', 'resnet18', 'convnext_tiny', 'vit_b_16_224']:
            s_th[arch] = {}
            for k in runs[0]['models'][arch].keys():
                vals = [r['models'][arch][k] for r in runs]
                s_th[arch][k] = {
                    'median': round(float(np.median(vals)), 2),
                    'min': round(float(min(vals)), 2),
                    'max': round(float(max(vals)), 2),
                    'all': vals,
                }
        summary[f'threads_{threads}'] = s_th

    out_obj = {
        'environment': env,
        'protocol': {
            'dtype': 'fp32', 'n_independent_processes': args.n_procs,
            'student_warmup': 15, 'student_runs_per_proc': 200,
            'vit_warmup': 5, 'vit_runs_per_proc': 30,
            'tta_scope': 'flip + forward + softmax probability average',
        },
        'summary': summary,
        'raw_runs': all_runs,
    }
    out_path = SCI_ROOT / 'experiments' / 'cpu_latency_repro.json'
    out_path.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n✅ Saved multi-process CPU latency benchmark to {out_path}', flush=True)


if __name__ == '__main__':
    main()
