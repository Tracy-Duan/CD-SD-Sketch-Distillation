# Cross-Resolution Vision-Language Knowledge Distillation for Low-Resolution Dual-Domain Freehand Sketch Recognition (CD-SD)

Official reproducibility package and deterministic FP32 audit artifacts for the manuscript:

> **Cross-Resolution Vision-Language Knowledge Distillation for Low-Resolution Dual-Domain Freehand Sketch Recognition**  
> Canyi Duan*, Qingquan Zhang, Zihao Meng  
> *College of Economics and Management, Nanjing University of Aeronautics and Astronautics, Nanjing 211106, China*

## Key Highlights
- **32 Controlled Evaluations**: 29 local 28x28 CNN student checkpoints + 2 fine-tuned 224x224 ViT-B/16 teachers audited in deterministic FP32 (`cudnn.benchmark=False, cudnn.deterministic=True`), plus a Phase 1 `bf16` CLIP ViT-B/16 Zero-Shot baseline.
- **Zero-Extra-Inference-Cost Dual-Domain Gains**: Across three training seeds (`6302, 2025, 42`), `SketchResNet + CD-SD` improves single-view Top-1 over the identical augmented supervised baseline (`E1`) from **81.64 ± 0.05% / 79.56 ± 0.83%** to **82.55 ± 0.25% / 81.00 ± 0.31%** (+0.91 / +1.44 percentage points on *Quick, Draw!* / *TU-Berlin*).
- **External Baselines Included**:
  - **FitNets-style linear L2 hint regression** (adapted from Romero et al., ICLR 2015) across all 3 seeds (`82.53 ± 0.17% / 81.31 ± 0.47%` SV).
  - **Sketch-a-Net (28px)** (adapted from Yu et al., IJCV 2017) supervised (`77.64% / 75.20%`) and `+ CD-SD` (`77.99% / 75.53%`), alongside EfficientNet-B0 and ResNet-18 (single-seed cross-family comparison).
- **5-Process Forward-Architecture CPU Profiling** (Intel Core i9-14900HX, AC 100%, Balanced plan, FP32 from a pre-allocated `[1, 1, 28, 28]` tensor to logits): `SketchResNet` (`4.07 ms` SV / `7.49 ms` TTA-bat at 4 threads) runs **18.6x / 19.5x faster** than the OpenCLIP ViT-B/16 teacher architecture (`75.60 ms` / `145.84 ms`, including `28->224` preprocessing and 125-class cosine head), and **29.5x / 31.3x faster** at 1 thread, with **43.8x fewer analytical MACs**.

---

## 1. Artifact-Level Verification (Zero-GPU, ~2 Seconds)
Reviewers can independently rebuild from the archived per-sample `.npz` predictions (using only `numpy`):
- All **116** student accuracy counts (29 checkpoints x 4 evaluation settings) and both fine-tuned teachers;
- All **132** exact two-sided binomial McNemar tests (33 pairs x 4 settings, recomputing `n01/n10` and exact p-values directly from NPZs);
- All 3-seed unrounded Top-1 means/SDs (Table 4), Fig. 5 deterministic qualitative indices, E4 gradient probe records, and 5-process CPU forward-architecture ratios:

```bash
python verify_all_paper_numbers.py
```

*Scope note*: `verify_all_paper_numbers.py` verifies internal consistency and statistical recomputation from archived deterministic FP32 per-sample predictions and logs; it does not retrain models or re-measure CPU hardware timings.

---

## 2. End-to-End Training & Cache Regeneration
Raw datasets, trained checkpoints (`.pt`), and the `136.1 MiB` (`142.7 MB`) float16 offline teacher caches are not redistributed due to repository size limits. All code needed to rebuild them from public sources is provided:

1. **Prepare datasets** (writes 125-class 28x28 `.npy` arrays using `doodle-shared-125-classes.csv` and verifies the locked 4/4 holdout SHA-256 checksums in `data_prep/result/metrics-10k.json`):
   - Download *Quick, Draw!* bitmaps: `cd data_prep && python prepare.py quick`
   - Download *TU-Berlin* parquet shards from `https://huggingface.co/datasets/kmewhort/tu-berlin-png` into `data_prep/data/tu-*.parquet`, then run `python prepare.py berlin`.
2. **Stage 1 (Teacher adaptation & offline caching)**: Generate and run the Stage-1 notebooks via `scripts/build_phase1_nb.py` (CLIP teacher) and `scripts/build_phase1b_fast_nb.py` (pure-vision control).
3. **Stage 2 (Local 28x28 student training & FP32 audit)**:
   ```bash
   python scripts/train_cdsd.py --help
   python scripts/run_unified_audit_r3.py
   ```

---

## Repository Structure
```text
.
├── verify_all_paper_numbers.py        # Zero-GPU ~2s independent verifier (rebuilds counts & McNemar from NPZs)
├── doodle-shared-125-classes.csv      # Complete 125-class Quick, Draw! <-> TU-Berlin alignment manifest
├── data_prep/                         # Dataset preparation, deterministic 70/15/15 split & base model definitions
│   ├── prepare.py                     # Quick, Draw! / TU-Berlin download & 28x28 BOX rasterization
│   ├── train.py                       # Locked 125-class 70/15/15 split (seed = 6302 + class_id)
│   ├── train_scale.py                 # Byte-level serialization helper (as_uint8)
│   ├── train_research.py              # SketchResNet architecture & GPU morphological/affine augmentation
│   ├── doodle-shared-125-classes.csv  # 125-class mapping table used by prepare.py
│   └── result/metrics-10k.json        # Locked 4/4 holdout validation/test SHA-256 reference checksums
├── audit_artifacts/
│   ├── unified_master_audit_r3.json   # Single authoritative deterministic FP32 audit record (32 evals, 132 McNemar tests)
│   ├── cpu_latency_real_teacher.json  # 5-process forward-architecture CPU timings (teachers, SketchResNet, Sketch-a-Net)
│   ├── cpu_latency_repro.json         # 5-process companion student backbone CPU timings
│   ├── e4_grad_conflict_probe.json    # 40-batch direct weighted projector gradient cosine probe
│   ├── qualitative_examples_index.json# Deterministic selection rules & exact test indices for Fig. 5
│   ├── unified_preds/*.npz            # Per-sample deterministic FP32 test predictions (29 students)
│   └── teachers/                      # Teacher FP32 prediction NPZs, eval JSONs & train SHA-256 hashes
├── scripts/                           # Scrubbed Stage-1 builders, Stage-2 trainers, audit, CPU benchmark & figure scripts
├── figures/                           # All 6 publication-grade figures (300-DPI PNG + vector PDF)
├── requirements.txt
└── LICENSE
```

## Data Sources
- **Quick, Draw!** numpy bitmaps: https://console.cloud.google.com/storage/browser/quickdraw_dataset/full/numpy_bitmap
- **TU-Berlin** PNG parquet mirror: https://huggingface.co/datasets/kmewhort/tu-berlin-png
