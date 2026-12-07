"""Build Colab L4 Notebook: phase1b_vision_only_teacher.ipynb
Does two high-value Revision B tasks in a single ~20-min L4 run:
  1. Loads existing Phase 1 CLIP Teacher weights from Drive and evaluates BOTH Single-View AND TTA (FP32 deterministic)
     so Table 1 has exact Single-View & TTA teacher baselines.
  2. Fine-tunes a pure-vision ImageNet-1K pretrained ViT-B/16 (torchvision vit_b_16 IMAGENET1K_V1, identical ViT-B/16
     architecture, exact same last-4-block unfreezing + 512-d projection + cosine head + 4 epochs + batch 256 +
     exact same teacher_aug & differential AdamW) and caches fp16 logits & 512-d feats to Drive/sci_sketch_kd/phase1b/.
"""
from pathlib import Path
import ast
import json

SCI = Path(os.environ.get('CDSD_ROOT', Path(__file__).resolve().parent.parent))
# Reuse Cell 2 (data download + SHA-256 lock) verbatim from phase1_clip_teacher_and_bench.ipynb!
nb1 = json.loads((SCI / 'phase1_clip_teacher_and_bench.ipynb').read_text(encoding='utf-8'))
cell_data = ''.join(nb1['cells'][2]['source'])

cell0_md = """# Phase 1B（返修增强实验）：CLIP 教师 TTA 补测 + 纯视觉预训练 ViT-B/16 教师对照

**预计 Colab L4 总耗时约 18~22 分钟（一次性跑完后自动存入 Google Drive `MyDrive/sci_sketch_kd/phase1b/`）：**
1. 顶部菜单：**代码执行程序 → 更改运行时类型 → L4 GPU** → 保存；
2. 点击 **全部运行 (Run all)** 并允许挂载 Google Drive；
3. 自动完成两项 GPT-6.2 审稿核心实验：
   - **任务 1（~30 秒）**：从 `MyDrive/sci_sketch_kd/phase1/clip_teacher_weights.pt` 加载既有 CLIP ViT-B/16 教师，在确定性 FP32 下补测 **Single-View + 水平翻转 TTA** 测试集成绩与逐样本预测；
   - **任务 2（~18 分钟）**：在完全相同的数据划分、增强、最后 4 层解冻、4 epoch、Batch 256 与 512 维余弦投影头配置下，微调**纯视觉 ImageNet-1K 预训练 `ViT-B/16`**（零语言监督），评测 Single-View & TTA 成绩，并离线缓存全部 112,000 训练样本的教师 `logits` 与 512 维 `feats`（`fp16`, ~136 MB）。
"""

cell1_setup = """# 1. 检查 GPU、挂载 Google Drive 并安装 open_clip_torch 与 pyarrow
import os, torch
from pathlib import Path

assert torch.cuda.is_available(), "请先切换到 T4 / L4 / A100 GPU 运行时！"
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB) | CPU: {os.cpu_count()} | AMP: {AMP_DTYPE}")

from google.colab import drive
drive.mount('/content/drive')

PHASE1_DIR = Path('/content/drive/MyDrive/sci_sketch_kd/phase1')
DRIVE_OUT = Path('/content/drive/MyDrive/sci_sketch_kd/phase1b')
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
assert (PHASE1_DIR / 'clip_teacher_weights.pt').exists(), f"未找到 {PHASE1_DIR / 'clip_teacher_weights.pt'}"
print("Phase 1 目录:", PHASE1_DIR, "| Phase 1B 输出目录:", DRIVE_OUT)

!pip -q install open_clip_torch pyarrow
"""

cell3_clip_tta = """# 3. 任务 1：加载既有 CLIP ViT-B/16 教师权重，在确定性 FP32 下补测 Single-View 与 TTA 成绩
import open_clip
from torch import nn
import torch.nn.functional as F

device = torch.device('cuda')
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)


def sketch_to_rgb224(x28: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    white_bg = (1.0 - x28).repeat(1, 3, 1, 1)
    x224 = F.interpolate(white_bg, size=(224, 224), mode='bilinear', align_corners=False)
    return (x224 - mean) / std


class CosinePrototypeHead(nn.Module):
    def __init__(self, init_proto: torch.Tensor, init_scale: float = 20.0):
        super().__init__()
        self.weight = nn.Parameter(init_proto.clone())
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, vf: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.weight, dim=-1)
        return self.scale.clamp(5.0, 50.0) * (vf @ w.T)


@torch.inference_mode()
def eval_model_fp32(forward_logits_fn, x_cpu: torch.Tensor, y_cpu: torch.Tensor, tta: bool = False):
    n = len(y_cpu)
    probs_list = []
    for i in range(0, n, 256):
        xb = x_cpu[i:i + 256].to(device)
        p = forward_logits_fn(xb).float().softmax(dim=-1)
        if tta:
            p_flip = forward_logits_fn(torch.flip(xb, dims=[-1])).float().softmax(dim=-1)
            p = 0.5 * (p + p_flip)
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


clip_model, _, _ = open_clip.create_model_and_transforms('ViT-B-16', pretrained='openai', device=device)
proto_pack = torch.load(PHASE1_DIR / 'text_prototypes.pt', map_location=device, weights_only=True)
clip_head = CosinePrototypeHead(proto_pack['prototypes'].float().to(device), init_scale=20.0).to(device)
ckpt = torch.load(PHASE1_DIR / 'clip_teacher_weights.pt', map_location=device, weights_only=True)
clip_model.visual.load_state_dict(ckpt['visual_tail'], strict=False)
clip_head.load_state_dict(ckpt['head'])
clip_model.eval(); clip_head.eval()


def clip_logits_fn(x28: torch.Tensor) -> torch.Tensor:
    vf = F.normalize(clip_model.encode_image(sketch_to_rgb224(x28, CLIP_MEAN, CLIP_STD)).float(), dim=-1)
    return clip_head(vf)


t0 = time.monotonic()
clip_sv_qd, p_qd_sv = eval_model_fp32(clip_logits_fn, ds['quick']['test'][0], ds['quick']['test'][1], tta=False)
clip_sv_tu, p_tu_sv = eval_model_fp32(clip_logits_fn, ds['tu']['test'][0], ds['tu']['test'][1], tta=False)
clip_tta_qd, p_qd_tta = eval_model_fp32(clip_logits_fn, ds['quick']['test'][0], ds['quick']['test'][1], tta=True)
clip_tta_tu, p_tu_tta = eval_model_fp32(clip_logits_fn, ds['tu']['test'][0], ds['tu']['test'][1], tta=True)

clip_report = {
    'clip_model': 'ViT-B-16 (openai)',
    'eval_dtype': 'fp32',
    'holdout_sha256_verified': True,
    'single_view': {'quick_test': clip_sv_qd, 'tu_test': clip_sv_tu},
    'tta': {'quick_test': clip_tta_qd, 'tu_test': clip_tta_tu},
    'eval_seconds': round(time.monotonic() - t0, 1),
}
(DRIVE_OUT / 'clip_teacher_eval_fp32.json').write_text(json.dumps(clip_report, indent=2), encoding='utf-8')
np.savez_compressed(DRIVE_OUT / 'clip_teacher_preds.npz',
                    qd_sv=p_qd_sv, tu_sv=p_tu_sv, qd_tta=p_qd_tta, tu_tta=p_tu_tta)
print(f"✅ CLIP Teacher [SV]  QD={clip_sv_qd['top1']}% TU={clip_sv_tu['top1']}% | "
      f"[TTA] QD={clip_tta_qd['top1']}% TU={clip_tta_tu['top1']}% ({clip_report['eval_seconds']}s)")

del clip_model, clip_head, ckpt
torch.cuda.empty_cache()
"""

cell4_vision_teacher = """# 4. 任务 2：纯视觉预训练教师对照（ImageNet-1K ViT-B/16，严格同架构、同解冻后 4 层、同 4 epochs 与 512 维投影头）
import torchvision.models as tvm

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


class VisionOnlyViTB16Teacher(nn.Module):
    \"\"\"Pure-vision ImageNet-1K ViT-B/16 matched to CLIP ViT-B/16:
    freezes early layers, unfreezes last 4 encoder blocks + ln + 768->512 projector + cosine head.
    \"\"\"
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
        h = self.vit(x224)  # [B, 768]
        vf = F.normalize(self.proj(h).float(), dim=-1)  # [B, 512]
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


torch.manual_seed(SEED)
np.random.seed(SEED)
v_teacher = VisionOnlyViTB16Teacher(num_classes=len(CATS), feat_dim=512).to(device)
vit_params = [p for p in v_teacher.vit.parameters() if p.requires_grad] + list(v_teacher.proj.parameters())
head_params = [v_teacher.cls_weight, v_teacher.scale]
print(f"Pure-Vision ViT-B/16 total params: {sum(p.numel() for p in v_teacher.parameters()):,} | "
      f"trainable: {sum(p.numel() for p in vit_params + head_params):,}")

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
    for start in range(0, len(perm), nq):
        idx = perm[start:start + nq]
        qx = qd_x_cpu[idx].to(device, non_blocking=True)
        qy = qd_y_cpu[idx].to(device, non_blocking=True)
        ti = torch.randint(len(tu_y_gpu), (nt,), device=device)
        x28 = teacher_aug(torch.cat((qx, tu_x_gpu[ti]), dim=0))
        y = torch.cat((qy, tu_y_gpu[ti]), dim=0)
        x224 = sketch_to_rgb224(x28, IMNET_MEAN, IMNET_STD)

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

    v_teacher.eval()
    v_fn = lambda xb: v_teacher.encode_and_classify(sketch_to_rgb224(xb, IMNET_MEAN, IMNET_STD))[0]
    vq, _ = eval_model_fp32(v_fn, ds['quick']['val'][0], ds['quick']['val'][1], tta=False)
    vt, _ = eval_model_fp32(v_fn, ds['tu']['val'][0], ds['tu']['val'][1], tta=False)
    score = 0.5 * (vq['top1'] + vt['top1'])
    mark = ''
    if score > best_val:
        best_val = score
        best_state = {k: v.cpu() for k, v in v_teacher.state_dict().items()
                      if any(k.startswith(p) for p in ('vit.encoder.layers.encoder_layer_8', 'vit.encoder.layers.encoder_layer_9',
                                                       'vit.encoder.layers.encoder_layer_10', 'vit.encoder.layers.encoder_layer_11',
                                                       'vit.encoder.ln', 'proj', 'cls_weight', 'scale'))}
        mark = ' *BEST*'
    print(f"Ep {ep}/{EPOCHS} | loss={run_loss/nb:.4f} | QD val={vq['top1']:.2f}% | TU val={vt['top1']:.2f}% | {time.monotonic()-t_tr:.0f}s{mark}", flush=True)

v_teacher.load_state_dict(best_state, strict=False)
v_teacher.eval()
v_fn = lambda xb: v_teacher.encode_and_classify(sketch_to_rgb224(xb, IMNET_MEAN, IMNET_STD))[0]
v_sv_qd, vp_qd_sv = eval_model_fp32(v_fn, ds['quick']['test'][0], ds['quick']['test'][1], tta=False)
v_sv_tu, vp_tu_sv = eval_model_fp32(v_fn, ds['tu']['test'][0], ds['tu']['test'][1], tta=False)
v_tta_qd, vp_qd_tta = eval_model_fp32(v_fn, ds['quick']['test'][0], ds['quick']['test'][1], tta=True)
v_tta_tu, vp_tu_tta = eval_model_fp32(v_fn, ds['tu']['test'][0], ds['tu']['test'][1], tta=True)
train_sec = round(time.monotonic() - t_tr, 1)

print(f"\\n🏆 [Pure-Vision ViT-B/16 Teacher] [SV] QD={v_sv_qd['top1']}% TU={v_sv_tu['top1']}% | "
      f"[TTA] QD={v_tta_qd['top1']}% TU={v_tta_tu['top1']}% ({train_sec}s)")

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
torch.save(best_state, DRIVE_OUT / 'vision_teacher_weights.pt')
"""

cell5_cache = """# 5. 离线缓存纯视觉教师的全部 112,000 训练样本 logits 与 512 维特征（fp16，并记录训练集顺序指纹）
@torch.inference_mode()
def cache_vision_teacher(x_cpu: torch.Tensor, tag: str):
    v_teacher.eval()
    n = len(x_cpu)
    logits_all = np.empty((n, len(CATS)), dtype=np.float16)
    feats_all = np.empty((n, 512), dtype=np.float16)
    t0 = time.monotonic()
    for i in range(0, n, 256):
        xb = sketch_to_rgb224(x_cpu[i:i + 256].to(device), IMNET_MEAN, IMNET_STD)
        with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
            lg, vf = v_teacher.encode_and_classify(xb)
        logits_all[i:i + 256] = lg.cpu().numpy().astype(np.float16)
        feats_all[i:i + 256] = vf.cpu().numpy().astype(np.float16)
    np.save(DRIVE_OUT / f'vision_{tag}_logits.npy', logits_all)
    np.save(DRIVE_OUT / f'vision_{tag}_feats.npy', feats_all)
    order_sha = hashlib.sha256(as_u8(x_cpu).tobytes()).hexdigest()
    print(f"✅ Cached vision_{tag}: logits {logits_all.shape}, feats {feats_all.shape} | train_sha256={order_sha[:16]}... ({time.monotonic()-t0:.1f}s)")
    return order_sha


sha_qd = cache_vision_teacher(ds['quick']['train'][0], 'qd_train')
sha_tu = cache_vision_teacher(ds['tu']['train'][0], 'tu_train')
(DRIVE_OUT / 'train_order_sha256.json').write_text(
    json.dumps({'quick_train': sha_qd, 'tu_train': sha_tu}, indent=2), encoding='utf-8'
)
print("🎉 Phase 1B 全部完成！请在 Google Drive -> MyDrive/sci_sketch_kd/phase1b/ 查收，并立刻断开 Colab 运行时省额度！")
"""

# Syntax-check all Python cells (skip !pip line in cell1)
for idx, src in enumerate([cell1_setup, cell_data, cell3_clip_tta, cell4_vision_teacher, cell5_cache], 1):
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
        {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': to_lines(cell3_clip_tta)},
        {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': to_lines(cell4_vision_teacher)},
        {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': to_lines(cell5_cache)},
    ],
}

out_path = SCI / 'phase1b_vision_only_teacher.ipynb'
out_path.write_text(json.dumps(nb_out, indent=1, ensure_ascii=False), encoding='utf-8')
print(f'Wrote {out_path} ({out_path.stat().st_size:,} bytes)')
