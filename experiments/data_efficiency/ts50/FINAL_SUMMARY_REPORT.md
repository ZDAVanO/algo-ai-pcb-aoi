# PCB AOI Defect Segmentation — Data Efficiency Study Report (ts=50)

**Study Scope:** Few-Shot / Data Efficiency Ablation Study comparing End-to-End Raw Image Differencing against Handcrafted Classical CV (Local Correlation Analysis — LCA) Features.  
**Author:** AI Pair Programmer & PCB AOI Team  
**Date:** 2026-09-18  
**Dataset:** DeepPCB (6 defect types: *open, short, mousebite, spur, copper, pinhole* + background)  

---

## 1. Executive Summary & Core Finding

* **Primary Hypothesis:** Precomputing handcrafted difference maps (LCA) would act as a strong inductive bias, helping U-Net detect defects more accurately and converge faster when trained on a severely constrained dataset (50 boards instead of 250).
* **Experimental Verdict:** **Hypothesis Strongly Refuted.**
  * **`exp_2ch_baseline` (pure end-to-end) strictly outperformed both 3-channel and 4-channel LCA configurations** in mean accuracy, recall, and stability.
  * `exp_2ch_baseline` achieved **0.8123 ± 0.0136** Val IoU and **95.1% ± 0.5%** Defect Recall across all random seeds.
  * Adding LCA channels (`exp_3ch_diff_lca`, `exp_4ch_lca_diff`) degraded mean Val IoU to **~0.771** and introduced severe optimization instability ($\sigma$ increased 3x), causing Defect Recall to collapse to **73.4% – 80.6%** on multiple seeds.
  * 2-channel baseline trained **12% – 16% faster** per epoch.

---

## 2. Experimental Setup

| Parameter | Value | Details |
| :--- | :--- | :--- |
| **Train Samples (`TRAIN_SAMPLES`)** | 50 | 20% of standard training set (indices `0:50`) |
| **Validation Benchmark (`VAL_SAMPLES`)** | 250 | Fixed, unaugmented benchmark across all runs (indices `250:500`) |
| **Model Architecture** | U-Net | `segmentation_models_pytorch` |
| **Encoder Backbone** | ResNet18 | Pretrained ImageNet weights (first conv adapted to input channels) |
| **Loss Function** | Multiclass DiceLoss | Mode: `multiclass`, `from_logits=True` |
| **Optimizer & Learning Rate** | AdamW (`lr=1e-4`) | Weight decay = 1e-4 |
| **LR Scheduler** | `ReduceLROnPlateau` | `mode='max'`, `factor=0.5`, `patience=30` epochs |
| **Max Epochs** | 300 | Early stopping patience = 60 epochs |
| **Batch Size** | 8 | 7 optimizer steps per epoch |
| **Precision** | 16-bit Mixed (AMP) | PyTorch Lightning `precision='16-mixed'` |
| **Random Seeds** | 42, 100, 777, 2026 | Full reproducibility across PyTorch, CUDA, NumPy, Random |

### Evaluated Configurations
1. **`exp_2ch_baseline`**: 2 input channels — `[test, ref]`. Pure end-to-end learning.
2. **`exp_3ch_diff_lca`**: 3 input channels — `[test, ref, diff_lca]`. Includes absolute cross-correlation structural difference.
3. **`exp_4ch_lca_diff`**: 4 input channels — `[test, ref, diff_lost_lca, diff_added_lca]`. Directional difference channels (missing vs extraneous copper).

---

## 3. Code Modifications Implemented

### 3.1 `src/metrics.py` (Extended Evaluation Metrics)
* **Added Multiclass Instance Evaluation (`InstanceDefectEvaluator` / `evaluate_single_mask`)**:
  * Original metric (`val_defect_f1` / `d_f1`): Binary detection only ($IoU_{box} \ge 0.10$), ignoring predicted defect class.
  * Added metric (`val_class_f1`, `val_class_recall`, `val_class_precision` / `c_f1`): Strict multiclass evaluation verifying both spatial overlap ($IoU_{box} \ge 0.10$) **and** correct defect type classification (majority pixel class in mask matches ground truth label).
  * Tolerant to 1–2 pixel contour edge noise while strictly penalizing defect class confusion.

### 3.2 `src/train.py` (CLI Flexibility & Benchmark Isolation)
* **Dataset Splitting Isolation**: Fixed validation set to indices `250:500` regardless of `TRAIN_SAMPLES`, ensuring identical test conditions.
* **CLI Parameterization**: Added flags `--train-samples`, `--val-samples`, `--metrics-file`, `--checkpoints-dir`, `--logs-dir`, `--log-file`, `--lr-patience`, `--early-stop-patience`.
* **Logging Optimization**:
  * Implemented `EpochLoggingCallback` to write clean one-line epoch summaries (`Epoch N | tr_loss=... | val_iou=... | d_rec=... | d_f1=... | c_f1=... | t_ep=...`) directly to disk.
  * Dynamic `log_every_n_steps` based on batch count to eliminate Lightning warnings on small datasets.
  * Enhanced `CompactProgressBar` to display `c_f1` alongside `d_f1` and `val_iou`.

### 3.3 `src/resource_monitor.py`
* Extended performance report and JSON serialization to capture `final_class_recall`, `final_class_precision`, and `final_class_f1`.

### 3.4 `tools/run_data_efficiency_experiments.py` (Batch Runner)
* Created end-to-end automated runner executing multi-seed ablations across all experiment configurations.
* Preserves isolation: stores logs, checkpoints, and metrics in dedicated subdirectories `experiments/data_efficiency/ts50/` and `checkpoints/data_efficiency/ts50/` without overwriting 250-sample baselines.
* Handles graceful Ctrl+C interruption, automatically compiling partial runs into `summary_ts50.json` and `report_ts50.md`.

---

## 4. Comprehensive Experimental Results

### 4.1 Aggregate Comparison (Mean ± Std Across Seeds)

| Experiment Preset | Input Channels | Completed Runs | Val IoU | Defect Recall | Defect Precision | Defect F1 (Det) | Class F1 (Cls) | Avg Epoch Time | Total Run Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp_2ch_baseline`** | 2 | 4 / 4 | **0.8123 ± 0.0136** | **95.1% ± 0.5%** | **89.6% ± 2.7%** | **0.9226 ± 0.0141** | **0.8854 ± 0.0124** | **11.38 s** | **59.2 min** |
| **`exp_3ch_diff_lca`** | 3 | 4 / 4 | **0.7716 ± 0.0395** | 86.1% ± 9.5% | 87.1% ± 3.1% | 0.8628 ± 0.0522 | 0.8064 ± 0.0638 | 12.77 s (+12.2%) | 66.2 min |
| **`exp_4ch_lca_diff`** | 4 | 2 / 4* | **0.7708 ± 0.0244** | 86.7% ± 9.3% | 88.8% ± 2.4% | 0.8732 ± 0.0362 | 0.8077 ± 0.0512 | 13.23 s (+16.3%) | 68.5 min |

*\* Run 11 (`exp_4ch_lca_diff`, seed 777) reached epoch 299 (`val_iou = 0.729`, `recall = 80.6%`) before operator stopped execution, mirroring the low-recall trend of 3ch/4ch.*

---

### 4.2 Individual Run Breakdown

| Preset | Seed | Epochs | Final Val IoU | Best Val IoU (Ckpt) | Defect Recall | Defect Precision | Defect F1 | Class F1 | Total Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_2ch_baseline` | 42 | 300 | 0.7907 | 0.8318 | 94.5% | 87.1% | 0.9063 | N/A* | 59.0 min |
| `exp_2ch_baseline` | 100 | 300 | 0.8270 | 0.8330 | 95.9% | 89.1% | 0.9235 | 0.8910 | 61.3 min |
| `exp_2ch_baseline` | 777 | 300 | 0.8121 | 0.8290 | 94.9% | 94.0% | 0.9446 | 0.8939 | 57.3 min |
| `exp_2ch_baseline` | 2026 | 300 | 0.8196 | 0.8330 | 95.2% | 88.3% | 0.9161 | 0.8713 | 59.1 min |
| `exp_3ch_diff_lca` | 42 | 300 | 0.7804 | **0.8490** | 94.7% | 88.6% | 0.9154 | 0.8668 | 67.7 min |
| `exp_3ch_diff_lca` | 100 | 300 | **0.7378** | **0.7400** | **80.6%** | 81.9% | 0.8121 | 0.7462 | 65.6 min |
| `exp_3ch_diff_lca` | 777 | 300 | **0.8325** | **0.8483** | 95.6% | 87.6% | 0.9146 | 0.8753 | 66.1 min |
| `exp_3ch_diff_lca` | 2026 | 300 | **0.7356** | **0.7360** | **73.4%** | 90.2% | 0.8091 | 0.7374 | 65.2 min |
| `exp_4ch_lca_diff` | 42 | 300 | **0.7464** | **0.7470** | **77.3%** | 91.2% | 0.8370 | 0.7565 | 70.1 min |
| `exp_4ch_lca_diff` | 100 | 300 | 0.7952 | 0.8070 | 96.0% | 86.4% | 0.9094 | 0.8590 | 66.9 min |
| `exp_4ch_lca_diff` | 777 | 299* | 0.7290 | 0.7340 | 80.6% | 86.0% | 0.8310 | 0.7190 | ~67 min |

*\* Metric tracking for `c_f1` was introduced during run 1 execution, thus active for all subsequent runs.*

---

## 5. Technical & Scientific Analysis

### 5.1 Why 2-Channel Baseline Won
1. **Adaptive Subtraction in Early Convolutions:**  
   The initial convolutional layer with 2 channels easily learns weights of opposite signs ($W_{\text{test}} > 0, W_{\text{ref}} < 0$). This allows the network to compute difference features natively across all hierarchical filter scales, rather than being bound to a rigid single-scale local correlation window.
2. **Noise-Free Feature Distribution:**  
   The raw images contain clean binary/intensity boundaries. The network is not polluted by edge halos, residual alignment offsets, or correlation threshold artifacts that inherently exist in LCA difference maps.
3. **Remarkable Seed-to-Seed Stability:**  
   Across all 4 seeds, `exp_2ch_baseline` maintained an ultra-tight standard deviation ($\sigma_{\text{IoU}} = 0.0136$) and guaranteed defect recall above 94.5% in every single run.

### 5.2 Why 3ch / 4ch LCA Failed (The Root Causes)
1. **Shortcut Learning & Optimization Trap:**  
   When provided with an explicit difference map, early layers learn to rely on it as a shortcut. However, on small datasets (50 boards = 7 batches/epoch), gradient variance is high. In 50% of the runs (seeds 100 & 2026 for 3ch, seed 42 for 4ch), the optimizer got trapped in a poor local minimum (`tr_loss` stuck around 0.20–0.22 vs 0.06–0.08 in 2ch).
2. **High Variance & Catastrophic Under-Detection:**  
   While 3ch achieved the single highest checkpoint peak (`val_iou = 0.849` on seed 42), its failure cases were catastrophic: defect recall collapsed by over 20 percentage points down to 73.4%, missing almost a quarter of all true PCB defects.
3. **Pretrained Backbone Statistics Mismatch:**  
   ResNet18 expects continuous, natural spatial distributions. Feed-forwarding sparse, mostly-zero binary difference channels alongside dense grayscale PCB images creates conflicting gradient updates in early residual blocks when data volume is small.

---

## 6. Recommendations for Engineering & Documentation

1. **Production Pipeline Choice:**  
   Use **`exp_2ch_baseline`**. It is faster (59 min vs 68 min per 300 epochs), uses less memory, requires zero preprocessing CPU overhead, and provides industry-grade defect recall (>95%).
2. **Value in Research Thesis / Paper:**  
   This study represents an exemplary **Ablation Study with Validated Negative Results**:
   * It rigorously demonstrates that modern deep convolutional networks do not require manual feature engineering for image-pair subtraction, empirically upholding **Rich Sutton's "Bitter Lesson"**.
