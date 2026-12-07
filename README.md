# Cross-Resolution Vision-Language Knowledge Distillation for Low-Resolution Dual-Domain Freehand Sketch Recognition (CD-SD)

Official reproducibility package and deterministic FP32 audit artifacts for the manuscript:

> **Cross-Resolution Vision-Language Knowledge Distillation for Low-Resolution Dual-Domain Freehand Sketch Recognition**  
> Canyi Duan*, Qingquan Zhang, Zihao Meng  
> *College of Economics and Management, Nanjing University of Aeronautics and Astronautics, Nanjing 211106, China*

## Key Highlights
- **32 Controlled Evaluations**: 29 local 28x28 CNN student checkpoints + 2 fine-tuned 224x224 ViT-B/16 teachers audited in deterministic FP32 (`cudnn.benchmark=False, cudnn.deterministic=True`), plus a Phase 1 `bf16` CLIP ViT-B/16 Zero-Shot baseline.
- **Zero-Extra-Inference-Cost Gains**: Across three training seeds (`6302, 2025, 42`), `SketchResNet + CD-SD` improves single-view Top-1 over the identical augmented supervised baseline (`E1`) from **81.64 ± 0.05% / 79.56 ± 0.83%** to **82.55 ± 0.25% / 81.00 ± 0.31%** (+0.91 / +1.44 pp on *Quick, Draw!* / *TU-Berlin*).
- **External Baselines Included**:
  - **FitNets** (Romero et al., ICLR 2015) linear L2 hint regression across all 3 seeds (`82.53 ± 0.17% / 81.31 ± 0.47%` SV).
  - **Sketch-a-Net (28px)** (Yu et al., IJCV 2017) supervised (`77.64% / 75.20%`) and `+ CD-SD` (`77.99% / 75.53%`), extending cross-family verification to **4 architectures across 3 backbone families**.
- **Real End-to-End 5-Process CPU Profiling** (Intel Core i9-14900HX, AC 100%, Balanced plan): `SketchResNet` (`4.07 ms` SV / `7.49 ms` TTA-bat at 4 threads) runs **18.6x / 19.5x faster end-to-end** than the actual OpenCLIP ViT-B/16 teacher (`75.60 ms` / `145.84 ms`, including `28->224` preprocessing and 125-class cosine head), and **29.5x / 31.3x faster** at 1 thread, with **43.8x fewer analytical MACs**.

## Instant Zero-GPU Verification (~2 Seconds)
Reviewers can independently verify all 116 student accuracy counts, teacher counts, exact two-sided binomial McNemar p-values, and 5-process CPU speedup ratios using only `numpy`:

```bash
python verify_all_paper_numbers.py
```

## Repository Structure
```text
.
├── verify_all_paper_numbers.py        # Zero-GPU 2-second independent verification script
├── audit_artifacts/
│   ├── unified_master_audit_r3.json   # Single authoritative deterministic FP32 audit record
│   ├── cpu_latency_real_teacher.json  # 5-process end-to-end real teacher + Sketch-a-Net CPU timings
│   ├── cpu_latency_repro.json         # 5-process student + torchvision ViT-B/16 reference timings
│   ├── e4_grad_conflict_probe.json    # 40-batch direct weighted projector gradient cosine probe
│   ├── qualitative_examples_index.json# Deterministic selection rules & exact test indices for Fig. 5
│   ├── unified_preds/*.npz            # Per-sample deterministic FP32 test predictions (29 students)
│   └── teachers/                      # Teacher FP32 prediction NPZs, eval JSONs & train SHA-256 hashes
├── scripts/                           # Scrubbed training, auditing, benchmarking & plotting scripts
├── figures/                           # All 6 publication-grade figures (300-DPI PNG + vector PDF)
├── requirements.txt
└── LICENSE
```

## Data Sources
Raw datasets are publicly available and not redistributed here:
- **Quick, Draw!** numpy bitmaps: https://console.cloud.google.com/storage/browser/quickdraw_dataset/full/numpy_bitmap
- **TU-Berlin** PNG parquet mirror: https://huggingface.co/datasets/kmewhort/tu-berlin-png

Holdout split integrity (4/4 SHA-256 hashes across validation and test sets) is enforced automatically in all training and evaluation scripts. See `audit_artifacts/unified_master_audit_r3.json` for exact checksums.
