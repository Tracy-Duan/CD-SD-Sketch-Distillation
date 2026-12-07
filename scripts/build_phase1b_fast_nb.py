"""Build lean, fast Colab L4/A100 Notebook: phase1b_vision_only_fast.ipynb
Runs ONLY the unfinished Pure-Vision ViT-B/16 Teacher Control (skips already-completed CLIP TTA eval).
Optimizations:
  - Auto bf16 (L4/A100) / fp16+GradScaler (T4)
  - Live progress print every 100 steps (never looks frozen!)
  - Fast AMP validation per epoch (~15s on L4), deterministic FP32 on final locked test sets (SV + TTA)
  - Incremental Drive checkpointing on every best epoch
  - Exact SHA-256 verification on both holdout sets and training-order fingerprints
"""
from pathlib import Path
import ast
import json

SCI = Path(os.environ.get('CDSD_ROOT', Path(__file__).resolve().parent.parent))
nb1 = json.loads((SCI / 'phase1_clip_teacher_and_bench.ipynb').read_text(encoding='utf-8'))
cell_data = ''.join(nb1['cells'][2]['source'])

cell0_md = """# Phase 1B（极速独立版）：纯视觉 ImageNet-1K ViT-B/16 教师微调与离线缓存

> **已跳过昨天已完成的 CLIP 教师 TTA 补测，仅跑纯视觉教师对照！**
> - **A100 预计耗时**：~6–8 分钟
> - **L4 预计耗时**：~12–16 分钟
> - 每 100 步实时打印进度与耗时；每个最佳 epoch 自动持久化至 `Google Drive / MyDrive/sci_sketch_kd/phase1b/`。
> - 最终测试集评测采用**确定性 FP32**（单视角 SV + 双视角 TTA），与 `clip_teacher_eval_fp32.json` 完全同口径。
"""

cell1_setup = """# 1. 检查 GPU、挂载 Google Drive 并安装 pyarrow
import os, torch
from pathlib import Path

assert torch.cuda.is_available(), "请先切换到 A100 / L4 / T4 GPU 运行时！"
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"GPU: {gpu_name} ({vram_gb:.1f} GB) | CPU: {os.cpu_count()} | AMP: {AMP_DTYPE}")

from google.colab import drive
drive.mount('/content/drive')

DRIVE_OUT = Path('/content/drive/MyDrive/sci_sketch_kd/phase1b')
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
print("输出目录:", DRIVE_OUT)

!pip -q install pyarrow
"""

cell3_train = """# 3. 微调纯视觉 ImageNet-1K 预训练 ViT-B/16（与 CLIP 教师严格同架构、同解冻后 4 层、同 4 epochs、同增强与优化器）
from torch import nn
import torch.nn.functional as F
import torchvision.models as tvm

device = torch.device('cuda')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def sketch_to_rgb224(x28: torch.Tensor) -> torch.Tensor:
    white_bg = (1.0 - x28).repeat(1, 3, 1, 1)
    x224 = F.interpolate(white_bg, size=(224, 224), mode='bilinear', align_corners=False)
    return (x224 - IMNET_MEAN) / IMNET_STD


class VisionOnlyViTB16Teacher(nn.Module):
    def __init__(self, num_classes: int = 125, feat_dim: int = 512, init_scale: float = 20.0):
        super().__init__()
        vit = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1)
        vit.heads = nn.Identity()
        self.vit = vit
        for p in self.vit.parameters():
            p.requires_grad = False
        for blk in self.vit.encoder.layers[-4:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.vit.encoder.ln.parameters():
            p.requires_grad = True
        self.proj = nn.Linear(768, feat_dim, bias=False)
        self.cls_weight = nn.Parameter(torch.empty(num_classes, feat_dim))
        nn.init.normal_(self.cls_weight, std=0.02)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))

    def encode_and_classify(self, x224: torch.Tensor):
        h = self.vit(x224)
        vf = F.normalize(self.proj(h).float(), dim=-1)
        w = F.normalize(self.cls_weight.float(), dim=-1)
        logits = self.scale.clamp(5.0, 50.0) * (vf @ w.T)
        return logits, vf


@torch.no_grad()
def teacher_aug(x28: torch.Tensor) -> torch.Tensor:
    B = x28.shape[0]
    x = torch.where(torch.rand(B, 1, 1, 1, device=device) < 0.5, torch.flip(x28, dims=[-1]), x28)
    ang = (torch.rand(B, device=device) * 2 - 1) * (15.0 * math.pi / 180.0)
    sc = torch.empty(B, device=device).uniform_(0.86, 1.14)
    tx = (torch.rand(B, device=device) * 2 - 1) * 0.14
    ty = (torch.rand(B, device=device) * 2 - 1) * 0.14
    th = torch.zeros(B, 2, 3, device=device)
    th[:, 0, 0] = torch.cos(ang) / sc; th[:, 0, 1] = -torch.sin(ang) / sc; th[:, 0, 2] = tx
    th[:, 1, 0] = torch.sin(ang) / sc; th[:, 1, 1] = torch.cos(ang) / sc; th[:, 1, 2] = ty
    x = F.grid_sample(x, F.affine_grid(th, x.size(), align_corners=False), mode='bilinear', padding_mode='zeros', align_corners=False)
    r = torch.rand(B, 1, 1, 1, device=device)
    a = torch.empty(B, 1, 1, 1, device=device).uniform_(0.25, 0.70)
    x = torch.where(r < 0.25, x * (1 - a) + F.max_pool2d(x, 3, 1, 1) * a, x)
    x = torch.where((r >= 0.25) & (r < 0.40), x * (1 - a) + (-F.max_pool2d(-x, 3, 1, 1)) * a, x)
    return x.clamp_(0.0, 1.0)


@torch.inference_mode()
def eval_teacher(model, x_cpu, y_cpu, tta: bool = False, use_amp: bool = True):
    model.eval()
    n = len(y_cpu)
    probs_list = []
    for i in range(0, n, 256):
        xb = x_cpu[i:i + 256].to(device, non_blocking=True)
        with torch.amp.autocast('cuda', dtype=AMP_DTYPE, enabled=use_amp):
            lg, _ = model.encode_and_classify(sketch_to_rgb224(xb))
            p = lg.float().softmax(dim=-1)
            if tta:
                lg_f, _ = model.encode_and_classify(sketch_to_rgb224(torch.flip(xb, dims=[-1])))
                p = 0.5 * (p + lg_f.float().softmax(dim=-1))
        probs_list.append(p.cpu())
    probs = torch.cat(probs_list, dim=0)
    preds = probs.argmax(dim=-1)
    top3_ok = (probs.topk(3, dim=-1).indices == y_cpu[:, None]).any(1).sum().item()
    cm = torch.bincount(y_cpu * len(CATS) + preds, minlength=len(CATS) ** 2).reshape(len(CATS), -1).numpy()
    d = 2.0 * cm.diagonal()
    denom = cm.sum(0) + cm.sum(1)
    f1 = float(np.divide(d, denom, out=np.zeros_like(d, dtype=float), where=denom > 0).mean())
    true_p = probs[torch.arange(n), y_cpu].clamp(min=1e-12)
    nll = float((-true_p.log()).mean().item())
    return {
        'n': int(n),
        'correct': int((preds == y_cpu).sum().item()),
        'top1': round(float((preds == y_cpu).float().mean()) * 100.0, 2),
        'top3': round(float(top3_ok / n) * 100.0, 2),
        'macro_f1': round(f1 * 100.0, 2),
        'nll': round(nll, 4),
    }, preds.numpy()


torch.manual_seed(SEED)
np.random.seed(SEED)
v_teacher = VisionOnlyViTB16Teacher(num_classes=len(CATS), feat_dim=512).to(device)
vit_params = [p for p in v_teacher.vit.parameters() if p.requires_grad] + list(v_teacher.proj.parameters())
head_params = [v_teacher.cls_weight, v_teacher.scale]
print(f"Pure-Vision ViT-B/16 total params: {sum(p.numel() for p in v_teacher.parameters()):,} | "
      f"trainable: {sum(p.numel() for p in vit_params + head_params):,}", flush=True)

qd_x_cpu, qd_y_cpu = ds['quick']['train']
tu_x_gpu, tu_y_gpu = ds['tu']['train'][0].to(device), ds['tu']['train'][1].to(device)

EPOCHS = 4
BATCH_SIZE = 256
nt = 52
nq = BATCH_SIZE - nt
steps_per_ep = math.ceil(len(qd_y_cpu) / nq)
total_steps = steps_per_ep * EPOCHS

opt = torch.optim.AdamW([
    {'params': vit_params, 'lr': 1e-4, 'weight_decay': 1e-2},
    {'params': head_params, 'lr': 1e-3, 'weight_decay': 1e-4},
])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-6)
scaler = torch.amp.GradScaler('cuda', enabled=(AMP_DTYPE == torch.float16))

rng = np.random.default_rng(SEED)
best_val, best_state = -1.0, None
t_tr = time.monotonic()

for ep in range(1, EPOCHS + 1):
    v_teacher.train()
    perm = rng.permutation(len(qd_y_cpu))
    run_loss, nb = 0.0, 0
    for step_idx, start in enumerate(range(0, len(perm), nq), 1):
        idx = perm[start:start + nq]
        qx = qd_x_cpu[idx].to(device, non_blocking=True)
        qy = qd_y_cpu[idx].to(device, non_blocking=True)
        ti = torch.randint(len(tu_y_gpu), (nt,), device=device)
        x28 = teacher_aug(torch.cat((qx, tu_x_gpu[ti]), dim=0))
        y = torch.cat((qy, tu_y_gpu[ti]), dim=0)
        x224 = sketch_to_rgb224(x28)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
            logits, _ = v_teacher.encode_and_classify(x224)
            loss = F.cross_entropy(logits, y, label_smoothing=0.05)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(vit_params + head_params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss += loss.item(); nb += 1
        if step_idx % 100 == 0 or step_idx == steps_per_ep:
            print(f"  [Ep {ep}/{EPOCHS}] step {step_idx:3d}/{steps_per_ep} | loss={run_loss/nb:.4f} | elapsed={time.monotonic()-t_tr:.1f}s", flush=True)

    vq, _ = eval_teacher(v_teacher, ds['quick']['val'][0], ds['quick']['val'][1], tta=False, use_amp=True)
    vt, _ = eval_teacher(v_teacher, ds['tu']['val'][0], ds['tu']['val'][1], tta=False, use_amp=True)
    score = 0.5 * (vq['top1'] + vt['top1'])
    mark = ''
    if score > best_val:
        best_val = score
        best_state = {k: v.cpu() for k, v in v_teacher.state_dict().items()
                      if any(k.startswith(p) for p in ('vit.encoder.layers.encoder_layer_8', 'vit.encoder.layers.encoder_layer_9',
                                                       'vit.encoder.layers.encoder_layer_10', 'vit.encoder.layers.encoder_layer_11',
                                                       'vit.encoder.ln', 'proj', 'cls_weight', 'scale'))}
        torch.save(best_state, DRIVE_OUT / 'vision_teacher_weights.pt')
        mark = ' *BEST & SAVED*'
    print(f"==> Ep {ep}/{EPOCHS} DONE | QD val={vq['top1']:.2f}% | TU val={vt['top1']:.2f}% | total={time.monotonic()-t_tr:.0f}s{mark}", flush=True)

# 最终测试集严格采用确定性 FP32（与 clip_teacher_eval_fp32.json 完全同口径）
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
v_teacher.load_state_dict(best_state, strict=False)
v_sv_qd, vp_qd_sv = eval_teacher(v_teacher, ds['quick']['test'][0], ds['quick']['test'][1], tta=False, use_amp=False)
v_sv_tu, vp_tu_sv = eval_teacher(v_teacher, ds['tu']['test'][0], ds['tu']['test'][1], tta=False, use_amp=False)
v_tta_qd, vp_qd_tta = eval_teacher(v_teacher, ds['quick']['test'][0], ds['quick']['test'][1], tta=True, use_amp=False)
v_tta_tu, vp_tu_tta = eval_teacher(v_teacher, ds['tu']['test'][0], ds['tu']['test'][1], tta=True, use_amp=False)
train_sec = round(time.monotonic() - t_tr, 1)

print(f"\\n🏆 [Pure-Vision ViT-B/16 Teacher FP32] [SV] QD={v_sv_qd['top1']}% TU={v_sv_tu['top1']}% | "
      f"[TTA] QD={v_tta_qd['top1']}% TU={v_tta_tu['top1']}% ({train_sec}s)", flush=True)

v_metrics = {
    'teacher_model': 'torchvision vit_b_16 (IMAGENET1K_V1, pure vision)',
    'eval_dtype': 'fp32',
    'holdout_sha256_verified': True,
    'single_view': {'quick_test': v_sv_qd, 'tu_test': v_sv_tu},
    'tta': {'quick_test': v_tta_qd, 'tu_test': v_tta_tu},
    'train_seconds': train_sec,
}
(DRIVE_OUT / 'vision_teacher_metrics.json').write_text(json.dumps(v_metrics, indent=2), encoding='utf-8')
np.savez_compressed(DRIVE_OUT / 'vision_teacher_preds.npz',
                    qd_sv=vp_qd_sv, tu_sv=vp_tu_sv, qd_tta=vp_qd_tta, tu_tta=vp_tu_tta)
print("✅ 已保存纯视觉教师指标与逐样本预测至 Drive!", flush=True)
"""

cell4_cache = """# 4. 离线缓存全部 112,000 训练样本的纯视觉教师 logits 与 512 维特征（fp16，共 ~136 MB）
@torch.inference_mode()
def cache_vision_teacher(x_cpu: torch.Tensor, tag: str):
    v_teacher.eval()
    n = len(x_cpu)
    logits_all = np.empty((n, len(CATS)), dtype=np.float16)
    feats_all = np.empty((n, 512), dtype=np.float16)
    t0 = time.monotonic()
    for i in range(0, n, 256):
        xb = sketch_to_rgb224(x_cpu[i:i + 256].to(device, non_blocking=True))
        with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
            lg, vf = v_teacher.encode_and_classify(xb)
        logits_all[i:i + 256] = lg.cpu().numpy().astype(np.float16)
        feats_all[i:i + 256] = vf.cpu().numpy().astype(np.float16)
    np.save(DRIVE_OUT / f'vision_{tag}_logits.npy', logits_all)
    np.save(DRIVE_OUT / f'vision_{tag}_feats.npy', feats_all)
    order_sha = hashlib.sha256(as_u8(x_cpu).tobytes()).hexdigest()
    print(f"✅ Cached vision_{tag}: logits {logits_all.shape}, feats {feats_all.shape} | sha256={order_sha[:16]}... ({time.monotonic()-t0:.1f}s)", flush=True)
    return order_sha


sha_qd = cache_vision_teacher(ds['quick']['train'][0], 'qd_train')
sha_tu = cache_vision_teacher(ds['tu']['train'][0], 'tu_train')
(DRIVE_OUT / 'train_order_sha256.json').write_text(
    json.dumps({'quick_train': sha_qd, 'tu_train': sha_tu}, indent=2), encoding='utf-8'
)
print("🎉 全部完成！请在 Google Drive -> MyDrive/sci_sketch_kd/phase1b/ 查收，并立刻断开 Colab 运行时省额度！", flush=True)
"""

for idx, src in enumerate([cell1_setup, cell_data, cell3_train, cell4_cache], 1):
    cleaned = '\n'.join(ln for ln in src.splitlines() if not ln.lstrip().startswith('!'))
    ast.parse(cleaned)
    print(f'[OK] Cell {idx} syntax verified.')


def to_lines(s: str):
    return [ln + '\n' for ln in s.splitlines()]


nb_out = {
    'nbformat': 4,
    'nbformat_minor': 5,
    'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.10.0'},
        'accelerator': 'GPU',
    },
    'cells': [
        {'cell_type': 'markdown', 'metadata': {}, 'source': to_lines(cell0_md)},
        {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': to_lines(cell1_setup)},
        {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': to_lines(cell_data)},
        {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': to_lines(cell3_train)},
        {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': to_lines(cell4_cache)},
    ],
}

out_path = SCI / 'phase1b_vision_only_fast.ipynb'
out_path.write_text(json.dumps(nb_out, indent=1, ensure_ascii=False), encoding='utf-8')
print(f'Wrote {out_path} ({out_path.stat().st_size:,} bytes)')
