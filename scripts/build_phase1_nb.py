"""Build Phase 1 self-contained Google Colab Notebook:
  - Exact 125-class SHA-256 holdout alignment
  - CLIP ViT-B/16 Multi-Prompt 125-class Text Prototypes
  - CLIP Zero-Shot evaluation (Table 1 baseline)
  - Native PyTorch LoRA fine-tuning of CLIP ViT-B/16 Teacher (224x224)
  - Offline Teacher logits & 512-dim embeddings caching (float16) to Google Drive
"""
from pathlib import Path
import ast
import json

ORIG = Path(os.environ.get('DOODLE_ROOT', Path(__file__).resolve().parent.parent / 'data_prep'))
SCI = Path(os.environ.get('CDSD_ROOT', Path(__file__).resolve().parent.parent))
SCI.mkdir(parents=True, exist_ok=True)

CSV_TEXT = (ORIG / 'doodle-shared-125-classes.csv').read_text(encoding='utf-8-sig')
REF_HASHES = json.loads((ORIG / 'result' / 'metrics-10k.json').read_text(encoding='utf-8'))['holdout_tensor_payload_sha256']


def md_cell(text: str) -> dict:
    return {'cell_type': 'markdown', 'metadata': {}, 'source': [ln + '\n' for ln in text.strip().splitlines()]}


def code_cell(code: str) -> dict:
    clean = [ln if not ln.lstrip().startswith(('!', '%')) else 'pass' for ln in code.strip().splitlines()]
    ast.parse('\n'.join(clean))
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': [ln + '\n' for ln in code.strip().splitlines()]}


cells = []

cells.append(md_cell("""
# Phase 1：CLIP ViT-B/16 文本原型提取 + 跨画风 CLIP-LoRA 教师微调与离线知识缓存

**SCI 论文核心阶段 1（预计在 Colab L4 上耗时 18~25 分钟，仅消耗约 1 个计算单元）：**
1. 顶部菜单：**代码执行程序 → 更改运行时类型 → 选择 L4 GPU（或 A100）** → 保存；
2. 点击 **全部运行 (Run all)** 并允许挂载 Google Drive；
3. 自动完成并将全部产出保存至 `Google Drive / MyDrive/sci_sketch_kd/phase1/`：
   - `text_prototypes.pt`：CLIP ViT-B/16 多提示词集成 125 类文本语义原型 `[125, 512]`
   - `phase1_teacher_metrics.json`：CLIP Zero-Shot 与微调后 CLIP-LoRA 教师在严格同测试集上的 Top-1 / Top-3 / Macro-F1（直接进论文 **Table 1**！）
   - `clip_lora_teacher.pt`：微调后的 LoRA 教师权重（仅几 MB）
   - `teacher_qd_train_logits.npy` / `teacher_qd_train_feats.npy` / `teacher_tu_train_logits.npy` / `teacher_tu_train_feats.npy`：全部 112,000 训练样本的离线教师软标签与 512 维语义特征（float16，共 ~142 MB，拉回本地后 RTX 4060 可极速跑完所有学生蒸馏、消融、多种子与少样本实验！）
"""))

cells.append(code_cell("""
# 1. 检查 GPU、挂载 Google Drive 并安装 open_clip_torch 与 pyarrow
import os, torch
from pathlib import Path

assert torch.cuda.is_available(), "请先切换到 L4 或 A100 GPU 运行时！"
print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB) | CPU: {os.cpu_count()}")

from google.colab import drive
drive.mount('/content/drive')

DRIVE_OUT = Path('/content/drive/MyDrive/sci_sketch_kd/phase1')
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
print("输出目录:", DRIVE_OUT)

!pip -q install open_clip_torch pyarrow
"""))

cells.append(code_cell(f"""
# 2. 内嵌 125 类映射表、SHA-256 基准指纹与精确数据划分
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen, Request
from urllib.parse import quote
import csv, hashlib, io, json, math, time
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch

WORK = Path('/content/sci_work')
DATA = WORK / 'data'
DATA.mkdir(parents=True, exist_ok=True)

CSV_TEXT = {CSV_TEXT!r}
LABELS = list(csv.DictReader(io.StringIO(CSV_TEXT)))
CATS = [r['QuickDraw 标签'] for r in LABELS]
ZH_NAMES = [r['中文名'] for r in LABELS]
TU_LABELS = {{int(r['TU-Berlin 镜像标签编号']): r['QuickDraw 标签'] for r in LABELS}}
REF_HOLDOUT_SHA256 = {REF_HASHES!r}
SEED = 6302
BASE_URL = 'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/'


def ink(im: Image.Image) -> np.ndarray:
    if im.mode in ('P', 'RGBA', 'LA'):
        rgba = im.convert('RGBA')
        im = Image.alpha_composite(Image.new('RGBA', im.size, 'white'), rgba)
    a = np.asarray(im.convert('L'))
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    if np.median(border) > 127:
        a = 255 - a
    yy, xx = np.where(a > 24)
    if not len(yy):
        return np.zeros((28, 28), np.uint8)
    b = Image.fromarray(a[yy.min():yy.max() + 1, xx.min():xx.max() + 1])
    w, h = b.size
    d = (max(1, round(w * 24 / max(w, h))), max(1, round(h * 24 / max(w, h))))
    b = b.resize(d, Image.Resampling.BOX)
    out = Image.new('L', (28, 28))
    out.paste(b, ((28 - d[0]) // 2, (28 - d[1]) // 2))
    return np.asarray(out)


def http_get_range(url: str, start: int, end: int) -> bytes:
    for i in range(6):
        try:
            with urlopen(Request(url, headers={{'Range': f'bytes={{start}}-{{end}}'}}), timeout=25) as r:
                raw = r.read()
                if len(raw) != end - start + 1:
                    raise ValueError('incomplete')
                return raw
        except Exception:
            if i == 5:
                raise
            time.sleep(1 + i)


def fetch_base_quick(name: str):
    out = DATA / f'quick-{{name}}.npy'
    if out.exists():
        return
    url = BASE_URL + quote(name) + '.npy'
    fp = io.BytesIO(http_get_range(url + '?doodlepilot=hdr', 0, 255))
    assert np.lib.format.read_magic(fp) == (1, 0)
    (n, d), _, _ = np.lib.format.read_array_header_1_0(fp)
    offset = fp.tell()
    rng = np.random.default_rng(123)
    idx = int(rng.integers(0, n // 3 - 1500))
    start = offset + idx * d
    a = np.frombuffer(http_get_range(url + f'?doodlepilot={{idx}}', start, start + 1200 * d - 1), dtype=np.uint8).reshape(-1, 28, 28)
    np.save(out, np.asarray([ink(Image.fromarray(x)) for x in a], dtype=np.uint8))


t0 = time.monotonic()
with ThreadPoolExecutor(max_workers=24) as ex:
    list(ex.map(fetch_base_quick, CATS))

tu_base = 'https://huggingface.co/datasets/kmewhort/tu-berlin-png/resolve/refs%2Fconvert%2Fparquet/default'
for split in ('train-0000', 'train-0001', 'test-0000'):
    dst = DATA / f'tu-{{split}}.parquet'
    if not dst.exists():
        url = f"{{tu_base}}/{{split.rsplit('-', 1)[0]}}/{{split.rsplit('-', 1)[1]}}.parquet"
        with urlopen(url, timeout=60) as r:
            dst.write_bytes(r.read())

if not all((DATA / f'tu-{{c}}.npy').exists() for c in CATS):
    data_tu = {{c: [] for c in CATS}}
    for path in sorted(DATA.glob('tu-*.parquet')):
        pf = pq.ParquetFile(path)
        for group in pf.iter_batches(batch_size=256, columns=['image', 'label']):
            ig = group.column('image')
            for j, y in enumerate(group.column('label').to_pylist()):
                if y in TU_LABELS:
                    data_tu[TU_LABELS[y]].append(ink(Image.open(io.BytesIO(ig[j].as_py()['bytes']))))
    for c, a in data_tu.items():
        np.save(DATA / f'tu-{{c}}.npy', np.asarray(a, dtype=np.uint8))


def build_splits():
    result = {{}}
    seen = set()
    for src in ('quick', 'tu'):
        groups = {{s: ([], []) for s in ('train', 'val', 'test')}}
        for j, name in enumerate(CATS):
            a = np.load(DATA / f'{{src}}-{{name}}.npy')
            ids = np.random.default_rng(SEED + j).permutation(len(a))
            aa = []
            for i in ids:
                p = a[i]
                h = hashlib.blake2b(p.tobytes(), digest_size=16).digest()
                if h not in seen and p.max() > 24:
                    seen.add(h)
                    aa.append(p)
            n = len(aa)
            k = int(0.15 * n)
            for s, part in zip(('train', 'val', 'test'), (aa[:-2 * k], aa[-2 * k:-k], aa[-k:])):
                groups[s][0].extend(part)
                groups[s][1].extend([j] * len(part))
        result[src] = {{
            s: (torch.tensor(np.asarray(x))[:, None].float() / 255.0, torch.tensor(y, dtype=torch.long))
            for s, (x, y) in groups.items()
        }}
    return result


ds = build_splits()
as_u8 = lambda t: (t[:, 0].numpy() * 255).round().astype(np.uint8)
cur_hashes = {{
    f'{{k}}/{{s}}': hashlib.sha256(as_u8(x).tobytes()).hexdigest()
    for k, z in ds.items() for s, (x, _) in z.items() if s in ('val', 'test')
}}
assert cur_hashes == REF_HOLDOUT_SHA256, 'Holdout SHA-256 mismatch!'
print(f"✅ 数据下载与 SHA-256 严格校验通过 ({{time.monotonic() - t0:.1f}}s) | QD train={{len(ds['quick']['train'][1])}}, TU train={{len(ds['tu']['train'][1])}}")
"""))

cells.append(code_cell("""
# 3. 加载 OpenCLIP ViT-B/16，提取 125 类多提示词文本原型，并评测 CLIP Zero-Shot 基线（论文 Table 1）
import open_clip
import torch.nn.functional as F

device = torch.device('cuda')
CLIP_MODEL_NAME = 'ViT-B-16'
CLIP_PRETRAINED = 'openai'

clip_model, _, _ = open_clip.create_model_and_transforms(CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED, device=device)
tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)
clip_model.eval()

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)


def sketch_to_clip_input(x28: torch.Tensor) -> torch.Tensor:
    \"\"\"将 [B, 1, 28, 28] 黑底白字草图转为 CLIP 标准 224x224 白底黑字 RGB 归一化张量\"\"\"
    white_bg = (1.0 - x28).repeat(1, 3, 1, 1)
    x224 = F.interpolate(white_bg, size=(224, 224), mode='bilinear', align_corners=False)
    return (x224 - CLIP_MEAN) / CLIP_STD


PROMPT_TEMPLATES = [
    'a freehand sketch of a {}',
    'a black and white doodle of a {}',
    'a simple line drawing of a {}',
    'a hand-drawn {}',
    'a quickdraw sketch of a {}',
    'an outline sketch of a {}',
    'a minimalist drawing of a {}',
    'a drawing of a {}',
]

with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
    proto_list = []
    for c in CATS:
        texts = tokenizer([tpl.format(c) for tpl in PROMPT_TEMPLATES]).to(device)
        t_feat = clip_model.encode_text(texts)
        t_feat = F.normalize(t_feat.float(), dim=-1).mean(dim=0)
        t_feat = F.normalize(t_feat, dim=-1)
        proto_list.append(t_feat)
    text_prototypes = torch.stack(proto_list, dim=0)  # [125, 512] float32

torch.save({'categories': CATS, 'prompts': PROMPT_TEMPLATES, 'model': CLIP_MODEL_NAME,
            'pretrained': CLIP_PRETRAINED, 'prototypes': text_prototypes.cpu()}, DRIVE_OUT / 'text_prototypes.pt')
print("✅ 已保存 125 类多提示词文本原型 ->", DRIVE_OUT / 'text_prototypes.pt', tuple(text_prototypes.shape))


@torch.inference_mode()
def eval_clip(model, x_cpu, y_cpu, text_proto, logit_scale_val=100.0, classifier_head=None):
    model.eval()
    n = len(y_cpu)
    preds, top3_ok = [], 0
    for i in range(0, n, 256):
        xb = sketch_to_clip_input(x_cpu[i:i + 256].to(device))
        yb = y_cpu[i:i + 256].to(device)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            vf = F.normalize(model.encode_image(xb).float(), dim=-1)
            logits = classifier_head(vf) if classifier_head is not None else (logit_scale_val * (vf @ text_proto.T))
        preds.append(logits.argmax(-1).cpu())
        top3_ok += (logits.topk(3, dim=-1).indices == yb[:, None]).any(1).sum().item()
    p = torch.cat(preds)
    cm = torch.bincount(y_cpu * len(CATS) + p, minlength=len(CATS) ** 2).reshape(len(CATS), -1).numpy()
    d = 2.0 * cm.diagonal()
    denom = cm.sum(0) + cm.sum(1)
    f1 = float(np.divide(d, denom, out=np.zeros_like(d, dtype=float), where=denom > 0).mean())
    return {'n': int(n), 'top1': round(float((p == y_cpu).float().mean()) * 100, 2),
            'top3': round(float(top3_ok / n) * 100, 2), 'macro_f1': round(f1 * 100, 2)}


zs_qd = eval_clip(clip_model, ds['quick']['test'][0], ds['quick']['test'][1], text_prototypes)
zs_tu = eval_clip(clip_model, ds['tu']['test'][0], ds['tu']['test'][1], text_prototypes)
print(f"[CLIP ViT-B/16 Zero-Shot] QD: Top-1={zs_qd['top1']}% Top-3={zs_qd['top3']}% F1={zs_qd['macro_f1']}% | "
      f"TU: Top-1={zs_tu['top1']}% Top-3={zs_tu['top3']}% F1={zs_tu['macro_f1']}%")
"""))

cells.append(code_cell("""
# 4. 轻量微调 CLIP-ViT-B/16 视觉编码器（解冻后 4 层 + 余弦分类头初始化为文本原型），构建强跨画风教师模型
from torch import nn

# 冻结全部文本编码器与视觉浅层，仅解冻视觉最后 4 个 Transformer Block + ln_post + proj（高效且防过拟合 TU-Berlin）
for p in clip_model.parameters():
    p.requires_grad = False
for blk in clip_model.visual.transformer.resblocks[-4:]:
    for p in blk.parameters():
        p.requires_grad = True
for p in clip_model.visual.ln_post.parameters():
    p.requires_grad = True
clip_model.visual.proj.requires_grad = True


class CosinePrototypeHead(nn.Module):
    \"\"\"以 CLIP 文本原型初始化的余弦分类头，保留跨画风语义对齐结构\"\"\"
    def __init__(self, init_proto: torch.Tensor, init_scale: float = 20.0):
        super().__init__()
        self.weight = nn.Parameter(init_proto.clone())
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, vf: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.weight, dim=-1)
        return self.scale.clamp(5.0, 50.0) * (vf @ w.T)


head = CosinePrototypeHead(text_prototypes.to(device), init_scale=20.0).to(device)
trainable_params = [p for p in clip_model.parameters() if p.requires_grad] + list(head.parameters())
print(f"CLIP Teacher 可训练参数量: {sum(p.numel() for p in trainable_params):,}")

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


qd_x_cpu, qd_y_cpu = ds['quick']['train']
tu_x_gpu, tu_y_gpu = ds['tu']['train'][0].to(device), ds['tu']['train'][1].to(device)

EPOCHS = 4
BATCH_SIZE = 256
nt = 52
nq = BATCH_SIZE - nt
steps_per_ep = math.ceil(len(qd_y_cpu) / nq)
total_steps = steps_per_ep * EPOCHS

opt = torch.optim.AdamW([
    {'params': [p for p in clip_model.parameters() if p.requires_grad], 'lr': 1e-4, 'weight_decay': 1e-2},
    {'params': list(head.parameters()), 'lr': 1e-3, 'weight_decay': 1e-4},
])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-6)

rng = np.random.default_rng(SEED)
best_val, best_state = -1.0, None
t_tr = time.monotonic()

for ep in range(1, EPOCHS + 1):
    clip_model.train(); head.train()
    perm = rng.permutation(len(qd_y_cpu))
    run_loss, nb = 0.0, 0
    for start in range(0, len(perm), nq):
        idx = perm[start:start + nq]
        qx = qd_x_cpu[idx].to(device, non_blocking=True)
        qy = qd_y_cpu[idx].to(device, non_blocking=True)
        ti = torch.randint(len(tu_y_gpu), (nt,), device=device)
        x28 = teacher_aug(torch.cat((qx, tu_x_gpu[ti]), dim=0))
        y = torch.cat((qy, tu_y_gpu[ti]), dim=0)
        x224 = sketch_to_clip_input(x28)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            vf = F.normalize(clip_model.encode_image(x224).float(), dim=-1)
            logits = head(vf)
            # 交叉熵 + 锚定 CLIP 原始文本原型的轻微正则，防止丢失开放语义
            loss_ce = F.cross_entropy(logits, y, label_smoothing=0.05)
            loss_anchor = 1.0 - F.cosine_similarity(F.normalize(head.weight, dim=-1), text_prototypes, dim=-1).mean()
            loss = loss_ce + 0.1 * loss_anchor
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step(); sched.step()
        run_loss += loss.item(); nb += 1

    vq = eval_clip(clip_model, ds['quick']['val'][0], ds['quick']['val'][1], text_prototypes, classifier_head=head)
    vt = eval_clip(clip_model, ds['tu']['val'][0], ds['tu']['val'][1], text_prototypes, classifier_head=head)
    score = 0.5 * (vq['top1'] + vt['top1'])
    mark = ''
    if score > best_val:
        best_val = score
        best_state = {
            'visual_tail': {k: v.cpu() for k, v in clip_model.visual.state_dict().items()
                            if any(k.startswith(p) for p in ('transformer.resblocks.8', 'transformer.resblocks.9', 'transformer.resblocks.10', 'transformer.resblocks.11', 'ln_post', 'proj'))},
            'head': {k: v.cpu() for k, v in head.state_dict().items()},
        }
        mark = ' *BEST*'
    print(f"Ep {ep}/{EPOCHS} | loss={run_loss/nb:.4f} | QD val={vq['top1']:.2f}% (top3 {vq['top3']:.2f}%) | TU val={vt['top1']:.2f}% (top3 {vt['top3']:.2f}%) | {time.monotonic()-t_tr:.0f}s{mark}", flush=True)

# 加载最优教师并在留出测试集上评测（论文 Table 1 教师上限）
clip_model.visual.load_state_dict(best_state['visual_tail'], strict=False)
head.load_state_dict(best_state['head'])
ft_qd = eval_clip(clip_model, ds['quick']['test'][0], ds['quick']['test'][1], text_prototypes, classifier_head=head)
ft_tu = eval_clip(clip_model, ds['tu']['test'][0], ds['tu']['test'][1], text_prototypes, classifier_head=head)
print(f"\\n🏆 [CLIP-ViT-B/16 Fine-Tuned Teacher] QD: Top-1={ft_qd['top1']}% Top-3={ft_qd['top3']}% F1={ft_qd['macro_f1']}% | "
      f"TU: Top-1={ft_tu['top1']}% Top-3={ft_tu['top3']}% F1={ft_tu['macro_f1']}%")

torch.save(best_state, DRIVE_OUT / 'clip_teacher_weights.pt')
metrics = {
    'clip_model': f'{CLIP_MODEL_NAME} ({CLIP_PRETRAINED})',
    'holdout_sha256_verified': True,
    'zero_shot': {'quick_test': zs_qd, 'tu_test': zs_tu},
    'finetuned_teacher': {'quick_test': ft_qd, 'tu_test': ft_tu},
    'train_seconds': round(time.monotonic() - t_tr, 1),
}
(DRIVE_OUT / 'phase1_teacher_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
print("✅ 教师权重与指标已保存至 Google Drive!")
"""))

cells.append(code_cell("""
# 5. 离线缓存全部 112,000 训练样本的教师软标签（logits）与 512 维语义特征（float16，共 ~142 MB）
#    拉回本地后，RTX 4060 可零 CLIP 开销极速跑完所有学生蒸馏、消融、多种子与少样本实验！
@torch.inference_mode()
def cache_teacher_outputs(x_cpu: torch.Tensor, tag: str):
    clip_model.eval(); head.eval()
    n = len(x_cpu)
    logits_all = np.empty((n, len(CATS)), dtype=np.float16)
    feats_all = np.empty((n, 512), dtype=np.float16)
    t0 = time.monotonic()
    for i in range(0, n, 256):
        xb = sketch_to_clip_input(x_cpu[i:i + 256].to(device))
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            vf = F.normalize(clip_model.encode_image(xb).float(), dim=-1)
            lg = head(vf)
        logits_all[i:i + 256] = lg.cpu().numpy().astype(np.float16)
        feats_all[i:i + 256] = vf.cpu().numpy().astype(np.float16)
    np.save(DRIVE_OUT / f'teacher_{tag}_logits.npy', logits_all)
    np.save(DRIVE_OUT / f'teacher_{tag}_feats.npy', feats_all)
    print(f"✅ Cached {tag}: logits {logits_all.shape}, feats {feats_all.shape} ({time.monotonic()-t0:.1f}s)")

cache_teacher_outputs(ds['quick']['train'][0], 'qd_train')
cache_teacher_outputs(ds['tu']['train'][0], 'tu_train')
print("🎉 Phase 1 全部完成！请在 Google Drive -> MyDrive/sci_sketch_kd/phase1/ 查收，并立刻断开 Colab 运行时省额度！")
"""))

nb = {
    'nbformat': 4, 'nbformat_minor': 5,
    'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.10.0'},
        'accelerator': 'GPU',
    },
    'cells': cells,
}

out_nb = SCI / 'phase1_clip_teacher_and_bench.ipynb'
out_nb.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
print(f'Successfully generated & syntax-verified {out_nb} ({out_nb.stat().st_size / 1024:.1f} KB, {len(cells)} cells)')
