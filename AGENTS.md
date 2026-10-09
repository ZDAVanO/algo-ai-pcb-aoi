# AGENTS.md — PCB AOI Defect Segmentation

## Overview
Automated Optical Inspection (AOI) system for Printed Circuit Boards (PCBs) using the **DeepPCB** dataset. The goal is multiclass defect segmentation (6 defect types: *open, short, mousebite, spur, copper, pinhole* + background) by comparing a **defective test image** against an **ideal reference template**.

## Core Concept & Ablation Study
The project investigates whether augmenting raw 2-channel inputs (`test`, `ref`) with handcrafted classical computer vision features (morphological differences, Local Correlation Analysis (LCA), distance transforms, skeletonization) improves neural network segmentation compared to a pure end-to-end baseline.
- **Experiment Presets**: Managed declaratively (`EXPERIMENT_PRESETS` in config) for 2, 3, 4, and 5-channel configurations.
- **Feature Builder**: Computes features lazily on-demand with caching to avoid unused CPU overhead.
- **Model**: PyTorch Lightning segmentation model based on `segmentation_models_pytorch` (U-Net with ResNet18 encoder).

## High-Level Structure
- `src/` — Core codebase:
  - Global configuration, preset registry, and paths (`config.py`, `config_st.py`).
  - Dataset loaders and precomputed `.npy` caching (`datasets.py`, `precompute_cache.py`).
  - Classical image processing, LCA, and multi-channel feature builder (`src/image_processing/`).
  - Model definitions and training loops (`train.py`, `model_setup.py`).
  - Pixel and multiclass instance evaluation metrics (`metrics.py`, `resource_monitor.py`).
  - Streamlit application: visual dataset/defect explorer (`main_st.py`).
  - Specialized & exploratory experiments (`src/others/`: `train_guided.py`, `train_misaligned.py`, `misalignment_st.py`, `attention_gated_unet.py`, `guided_losses.py`, `misalignment_utils.py`).
- `tools/` — CLI evaluation, benchmark runners, and experiment orchestrators:
  - `eval_per_class.py`: Per-class segmentation and defect-instance evaluation matrix.
  - `eval_pure_opencv.py`: Pure classical OpenCV baseline benchmark.
  - `compare_misaligned_models.py`: 500-sample geometric robustness evaluation.
  - `run_data_efficiency_experiments.py`: Data-efficiency and small-data ablation runner (ts50).
  - `run_all_experiments.py`: Batch training orchestrator across experiment presets.
- `tests/` — Test suite for end-to-end pipeline, dynamic-channel U-Net, feature builder, and metrics.
- `data/` — DeepPCB dataset images and bounding-box annotations.
- `data_cache/` — Precomputed multi-channel tensors per experiment for fast epoch loading.
- `checkpoints/` — Model weights (`.ckpt` / `.pth`), organized by experiment name.
- `runs/` & `lightning_logs/` — Training logs and TensorBoard records.
- `experiments/` — Experiment logs, metric summaries, and benchmark reports (`REPORT_*.md`).
- `archive/` — Historical scripts and legacy prototypes.

## Environment & Tooling Conventions
- Always run Python commands and scripts via `uv` (e.g. `uv run python ...`).
- Run the test suite via `uv run pytest`.
- Main Streamlit app: `uv run python -m streamlit run src/main_st.py --server.port 8080`.
- Misalignment dashboard: `uv run python -m streamlit run src/misalignment_st.py --server.port 8081`.
- TensorBoard: `uv run python -m tensorboard.main --logdir lightning_logs`.
