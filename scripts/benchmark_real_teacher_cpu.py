"""Multi-Process Reproducible End-to-End CPU Latency Benchmark for Actual Teachers & Sketch-a-Net.
Measures EXACT end-to-end inference paths starting from a [1, 1, 28, 28] FP32 grayscale sketch tensor:
  1. clip_vit_b16_teacher_e2e:
     x28 -> polarity inversion (1-x) -> 3ch repeat -> bilinear 224x224 -> CLIP RGB norm
         -> open_clip ViT-B-16 visual encoder -> L2 norm -> 125-class CosinePrototypeHead
     (identical end-to-end forward graph for both Zero-Shot CLIP and Fine-Tuned CLIP Teacher)
  2. vision_vit_b16_teacher_e2e:
     x28 -> polarity inversion (1-x) -> 3ch repeat -> bilinear 224x224 -> ImageNet RGB norm
         -> torchvision vit_b_16 (heads=Identity) -> Linear(768->512, bias=False) -> L2 norm
         -> 125-class cosine head
  3. sketchanet_28: SketchANet28(x28) (SV, TTA-seq, TTA-bat)
  4. sketch_resnet: SketchResNet(x28) (SV, TTA-seq, TTA-bat) measured in the exact same subprocesses
     for paired same-process latency ratios.
Runs 5 independent fresh Python subprocesses per thread setting (4 threads & 1 thread).
Saves: <PROJECT_ROOT>\experiments\cpu_latency_real_teacher.json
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
import torch
from torch import nn
import torch.nn.functional as F
import torchvision.models as tvm

ORIG_ROOT = Path(os.environ.get('DOODLE_ROOT', Path(__file__).resolve().parent.parent / 'data_prep'))
SCI_ROOT = Path(os.environ.get('CDSD_ROOT', Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ORIG_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(SCI_ROOT))

from train_research import SketchResNet
from models_extra import SketchANet28


class RealCLIPTeacherE2E(nn.Module):
    """Exact end-to-end Phase 1 / Phase 1B OpenCLIP ViT-B/16 teacher forward path (28x28 -> 125 logits)."""

    def __init__(self, num_classes: int = 125, feat_dim: int = 512, init_scale: float = 20.0):
        super().__init__()
        import open_clip
        clip_model = open_clip.create_model('ViT-B-16', pretrained=None)
        self.visual = clip_model.visual
        self.head_weight = nn.Parameter(torch.randn(num_classes, feat_dim))
        self.head_scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.register_buffer('clip_mean', torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer('clip_std', torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

    def forward(self, x28: torch.Tensor) -> torch.Tensor:
        white_bg = (1.0 - x28).repeat(1, 3, 1, 1)
        x224 = F.interpolate(white_bg, size=(224, 224), mode='bilinear', align_corners=False)
        x224 = (x224 - self.clip_mean) / self.clip_std
        vf = F.normalize(self.visual(x224).float(), dim=-1)
        w = F.normalize(self.head_weight.float(), dim=-1)
        return self.head_scale.clamp(5.0, 50.0) * (vf @ w.T)


class RealVisionTeacherE2E(nn.Module):
    """Exact end-to-end Phase 1B Pure-Vision ImageNet-1K ViT-B/16 teacher forward path (28x28 -> 125 logits)."""

    def __init__(self, num_classes: int = 125, feat_dim: int = 512, init_scale: float = 20.0):
        super().__init__()
        vit = tvm.vit_b_16(weights=None)
        vit.heads = nn.Identity()
        self.vit = vit
        self.proj = nn.Linear(768, feat_dim, bias=False)
        self.cls_weight = nn.Parameter(torch.randn(num_classes, feat_dim))
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.register_buffer('imnet_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('imnet_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x28: torch.Tensor) -> torch.Tensor:
        white_bg = (1.0 - x28).repeat(1, 3, 1, 1)
        x224 = F.interpolate(white_bg, size=(224, 224), mode='bilinear', align_corners=False)
        x224 = (x224 - self.imnet_mean) / self.imnet_std
        h = self.vit(x224)
        vf = F.normalize(self.proj(h).float(), dim=-1)
        w = F.normalize(self.cls_weight.float(), dim=-1)
        return self.scale.clamp(5.0, 50.0) * (vf @ w.T)


def get_system_power_info():
    info = {
        'platform': platform.platform(),
        'processor': platform.processor(),
        'cpu_count_logical': os.cpu_count(),
        'torch': torch.__version__,
        'python': platform.python_version(),
    }
    try:
        import open_clip
        info['open_clip'] = getattr(open_clip, '__version__', 'installed')
    except Exception:
        pass
    try:
        out = subprocess.check_output(['powercfg', '/getactivescheme'], text=True, stderr=subprocess.DEVNULL).strip()
        info['windows_power_plan'] = out
    except Exception:
        pass
    try:
        ps_cmd = "(Get-CimInstance Win32_Battery | Select-Object BatteryStatus,EstimatedChargeRemaining | ConvertTo-Json -Compress)"
        out = subprocess.check_output(['powershell', '-NoProfile', '-Command', ps_cmd], text=True, stderr=subprocess.DEVNULL).strip()
        info['battery_status'] = json.loads(out) if out else None
    except Exception:
        pass
    try:
        ps_cmd = "(Get-CimInstance Win32_Processor | Select-Object -First 1 Name,MaxClockSpeed | ConvertTo-Json -Compress)"
        out = subprocess.check_output(['powershell', '-NoProfile', '-Command', ps_cmd], text=True, stderr=subprocess.DEVNULL).strip()
        info['cpu_detail'] = json.loads(out) if out else None
    except Exception:
        pass
    return info


def worker_run(n_threads: int):
    torch.set_num_threads(n_threads)
    res = {'threads': n_threads, 'pid': os.getpid(), 'torch': torch.__version__, 'models': {}}
    x28 = torch.rand(1, 1, 28, 28, dtype=torch.float32)

    with torch.inference_mode():
        # 1. Students (15 warmup + 200 runs)
        for name, m in [
            ('sketch_resnet', SketchResNet(125, width=64, dropout=0.25)),
            ('sketchanet_28', SketchANet28(125, dropout=0.5)),
        ]:
            m = m.to('cpu').float().eval()
            for _ in range(15):
                _ = m(x28)
            sv = []
            for _ in range(200):
                t0 = time.perf_counter(); _ = m(x28); sv.append((time.perf_counter() - t0) * 1000.0)

            for _ in range(10):
                _ = 0.5 * (m(x28).softmax(-1) + m(torch.flip(x28, dims=[-1])).softmax(-1))
            tseq = []
            for _ in range(200):
                t0 = time.perf_counter()
                _ = 0.5 * (m(x28).softmax(-1) + m(torch.flip(x28, dims=[-1])).softmax(-1))
                tseq.append((time.perf_counter() - t0) * 1000.0)

            for _ in range(10):
                xb = torch.cat((x28, torch.flip(x28, dims=[-1])), dim=0)
                _ = m(xb).softmax(-1).mean(dim=0, keepdim=True)
            tbat = []
            for _ in range(200):
                t0 = time.perf_counter()
                xb = torch.cat((x28, torch.flip(x28, dims=[-1])), dim=0)
                _ = m(xb).softmax(-1).mean(dim=0, keepdim=True)
                tbat.append((time.perf_counter() - t0) * 1000.0)

            res['models'][name] = {
                'params': int(sum(p.numel() for p in m.parameters())),
                'sv_ms': round(float(np.median(sv)), 2),
                'tta_seq_ms': round(float(np.median(tseq)), 2),
                'tta_bat_ms': round(float(np.median(tbat)), 2),
            }

        # 2. Actual End-to-End Teachers (5 warmup + 30 runs for SV; 3 warmup + 15 runs for TTA-bat)
        for name, m in [
            ('clip_vit_b16_teacher_e2e', RealCLIPTeacherE2E(125, 512)),
            ('vision_vit_b16_teacher_e2e', RealVisionTeacherE2E(125, 512)),
        ]:
            m = m.to('cpu').float().eval()
            for _ in range(5):
                _ = m(x28)
            sv = []
            for _ in range(30):
                t0 = time.perf_counter(); _ = m(x28); sv.append((time.perf_counter() - t0) * 1000.0)

            for _ in range(3):
                xb = torch.cat((x28, torch.flip(x28, dims=[-1])), dim=0)
                _ = m(xb).softmax(-1).mean(dim=0, keepdim=True)
            tbat = []
            for _ in range(15):
                t0 = time.perf_counter()
                xb = torch.cat((x28, torch.flip(x28, dims=[-1])), dim=0)
                _ = m(xb).softmax(-1).mean(dim=0, keepdim=True)
                tbat.append((time.perf_counter() - t0) * 1000.0)

            res['models'][name] = {
                'params': int(sum(p.numel() for p in m.parameters())),
                'sv_ms': round(float(np.median(sv)), 2),
                'tta_bat_ms': round(float(np.median(tbat)), 2),
            }

    print('JSON_OUT:' + json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--n-procs', type=int, default=5)
    args = ap.parse_args()

    if args.worker > 0:
        worker_run(args.worker)
        return

    sys_info = get_system_power_info()
    print('System Info:', json.dumps(sys_info, indent=2), flush=True)
    all_runs = {'4_threads': [], '1_thread': []}
    for th, key in [(4, '4_threads'), (1, '1_thread')]:
        for k in range(args.n_procs):
            out = subprocess.check_output(
                [sys.executable, __file__, '--worker', str(th)],
                text=True,
                cwd=str(SCI_ROOT),
            )
            line = [ln for ln in out.splitlines() if ln.startswith('JSON_OUT:')][-1]
            rec = json.loads(line[len('JSON_OUT:'):])
            all_runs[key].append(rec)
            print(f'[{key} proc {k+1}/{args.n_procs} pid={rec["pid"]}] '
                  f'SketchResNet SV={rec["models"]["sketch_resnet"]["sv_ms"]}ms | '
                  f'Sketch-a-Net SV={rec["models"]["sketchanet_28"]["sv_ms"]}ms | '
                  f'RealCLIP-E2E SV={rec["models"]["clip_vit_b16_teacher_e2e"]["sv_ms"]}ms '
                  f'TTA={rec["models"]["clip_vit_b16_teacher_e2e"]["tta_bat_ms"]}ms | '
                  f'RealVis-E2E SV={rec["models"]["vision_vit_b16_teacher_e2e"]["sv_ms"]}ms',
                  flush=True)

    summary = {}
    for key in ['4_threads', '1_thread']:
        summary[key] = {}
        for m in all_runs[key][0]['models'].keys():
            summary[key][m] = {'params': all_runs[key][0]['models'][m]['params']}
            for metric in all_runs[key][0]['models'][m].keys():
                if metric == 'params':
                    continue
                vals = [r['models'][m][metric] for r in all_runs[key]]
                summary[key][m][metric] = {
                    'median': round(float(np.median(vals)), 2),
                    'min': round(float(np.min(vals)), 2),
                    'max': round(float(np.max(vals)), 2),
                    'per_proc': vals,
                }

    # Exact paired ratios (both cross-process median ratio and per-process ratio median)
    ratios = {}
    for key in ['4_threads', '1_thread']:
        sr_sv = summary[key]['sketch_resnet']['sv_ms']['median']
        clip_sv = summary[key]['clip_vit_b16_teacher_e2e']['sv_ms']['median']
        vis_sv = summary[key]['vision_vit_b16_teacher_e2e']['sv_ms']['median']
        sr_tta = summary[key]['sketch_resnet']['tta_bat_ms']['median']
        clip_tta = summary[key]['clip_vit_b16_teacher_e2e']['tta_bat_ms']['median']
        ratios[key] = {
            'clip_e2e_sv_over_sketch_resnet_sv': round(clip_sv / sr_sv, 2),
            'vision_e2e_sv_over_sketch_resnet_sv': round(vis_sv / sr_sv, 2),
            'clip_e2e_tta_over_sketch_resnet_tta': round(clip_tta / sr_tta, 2),
        }

    out_data = {
        'system': sys_info,
        'n_independent_processes': args.n_procs,
        'timing_boundaries': {
            'students_sv': 'model(x28) on pre-allocated [1,1,28,28] FP32 tensor (15 warmup + 200 runs)',
            'students_tta_seq': '0.5*(model(x28).softmax(-1) + model(flip(x28)).softmax(-1))',
            'students_tta_bat': 'model(cat([x28, flip(x28)])).softmax(-1).mean(0, keepdim=True)',
            'clip_vit_b16_teacher_e2e_sv': 'x28 -> (1-x28).repeat(1,3,1,1) -> bilinear 224 -> CLIP RGB norm -> open_clip ViT-B-16 visual -> L2 norm -> 125-class CosinePrototypeHead (5 warmup + 30 runs)',
            'vision_vit_b16_teacher_e2e_sv': 'x28 -> (1-x28).repeat(1,3,1,1) -> bilinear 224 -> ImageNet RGB norm -> torchvision vit_b_16(heads=Identity) -> Linear(768->512, bias=False) -> L2 norm -> 125-class cosine head (5 warmup + 30 runs)',
            'teachers_tta_bat': 'Same e2e forward on cat([x28, flip(x28)]) -> softmax(-1).mean(0, keepdim=True) (3 warmup + 15 runs)',
        },
        'summary': summary,
        'paired_ratios': ratios,
        'raw_runs': all_runs,
    }
    out_path = SCI_ROOT / 'experiments' / 'cpu_latency_real_teacher.json'
    out_path.write_text(json.dumps(out_data, indent=2), encoding='utf-8')
    print(f'\nSaved real end-to-end teacher CPU benchmark -> {out_path}', flush=True)
    print('Paired ratios:', json.dumps(ratios, indent=2), flush=True)


if __name__ == '__main__':
    main()
