# PCB AOI Defect Segmentation (algo-ai-pcb-aoi)

Automated Optical Inspection (AOI) system for Printed Circuit Boards (PCBs) based on the **DeepPCB** dataset. The goal is multiclass defect segmentation across 6 defect categories (*open, short, mousebite, spur, copper, pinhole* + background) by comparing a **defective test image** against an **ideal golden template**.

---

## 🔬 Core Concept & Research Focus

This project explores a **Hybrid Computer Vision + Deep Learning** paradigm:
* Does augmenting raw visual inputs (`test`, `ref`) with handcrafted classical CV features (morphological differences, Local Correlation Analysis (LCA), distance transforms, skeletonization) improve neural network convergence, accuracy, and data-efficiency compared to a pure end-to-end baseline?
* **Model**: PyTorch Lightning segmentation architecture using `segmentation_models_pytorch` (U-Net with ResNet18 encoder).
* **Evaluation**: Both pixel-level (mIoU / Dice) and instance-level connected-component metrics (Precision, Recall, F1-Score per defect class).

---

## 📁 Project Structure

```text
algo-ai-pcb-aoi/
├── src/                      # Core production codebase
│   ├── config.py             # Global configuration & experiment registry
│   ├── config_st.py          # Streamlit UI styling & theme setup
│   ├── datasets.py           # PyTorch dataset loader with .npy tensor cache
│   ├── model_setup.py        # U-Net model factory & Albumentations augmentations
│   ├── train.py              # PyTorch Lightning training pipeline
│   ├── metrics.py            # Pixel & instance-level evaluation metrics
│   ├── resource_monitor.py   # GPU VRAM & epoch duration profiling callback
│   ├── precompute_cache.py   # Offline feature caching utility
│   ├── main_st.py            # Interactive Streamlit inspection dashboard
│   ├── image_processing/     # Classical CV & feature extraction
│   │   ├── input_builder.py  # Lazy PCBFeatureBuilder & LCA engine
│   │   ├── ImageUtils.py     # Morphological filters & skeletonization
│   │   └── mask_generator.py # Ground-truth mask generation from annotations
│   └── others/               # Archived & specialized exploratory research
│       ├── train_guided.py   # Spatial attention-gated skip connection training
│       ├── train_misaligned.py # Geometric shift & rotation noise training
│       └── misalignment_st.py # Misalignment robustness dashboard
├── tools/                    # Evaluation & experiment orchestrators
│   ├── eval_per_class.py     # Per-class instance evaluation matrix
│   ├── eval_pure_opencv.py   # Classical OpenCV baseline benchmark
│   └── run_all_experiments.py# Batch ablation study orchestrator
├── tests/                    # Pytest test suite
├── experiments/              # Experiment logs, JSON metrics, and markdown reports
└── checkpoints/              # Model weights (.ckpt / .pth)
```

---

## 🚀 Quick Start

### 1. Prerequisites & Environment Setup
This repository uses [`uv`](https://docs.astral.sh/uv/) for Python dependency management.

```bash
# Clone the repository
git clone https://github.com/olehivaniuk/algo-ai-pcb-aoi.git
cd algo-ai-pcb-aoi

# Install dependencies into virtual environment
uv sync
```

### 2. Run Tests
Verify system integrity and end-to-end pipelines:

```bash
uv run pytest
```

### 3. Launch Interactive Streamlit Dashboard
Inspect PCB image pairs, examine individual channels, test inference on trained checkpoints, and visualize defects:

```bash
uv run python -m streamlit run src/main_st.py --server.port 8080
```

### 4. Training Models
Train a specific preset from the declarative experiment registry:

```bash
# Baseline 2-channel (test, ref)
uv run python src/train.py --experiment exp_2ch_baseline --epochs 50

# 4-channel Hybrid LCA (test, ref, diff_lost_lca, diff_added_lca)
uv run python src/train.py --experiment exp_4ch_lca_diff --epochs 50
```

---

## 📊 Experiment Presets (`EXPERIMENT_PRESETS`)

| Preset Name | Input Channels | Description |
| :--- | :--- | :--- |
| `exp_2ch_baseline` | `['test', 'ref']` | Pure end-to-end baseline with raw grayscale images |
| `exp_3ch_diff` | `['test', 'ref', 'diff_clean']` | Test + Ref with classical binary difference map |
| `exp_3ch_lca` | `['test', 'ref', 'lca']` | Test + Ref with Local Correlation Analysis map |
| `exp_4ch_lca_diff` | `['test', 'ref', 'diff_lost_lca', 'diff_added_lca']` | Separated lost vs. added copper maps with LCA |
| `exp_5ch_edges` | `4ch + ['edges_mask']` | 4ch Hybrid with morphological boundary gradient |
| `exp_5ch_skel` | `4ch + ['skel_ref']` | 4ch Hybrid with reference track skeletonization |

---

## 📜 License & Acknowledgments
Dataset: **DeepPCB** (multiclass PCB defect detection dataset).
Codebase licensed under the MIT License.
