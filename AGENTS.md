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
  - Global configuration, preset registry, and paths.
  - Dataset loaders and precomputed `.npy` caching.
  - Classical image processing, LCA, and multi-channel feature builder.
  - Model definitions, training loop (`train.py`), and evaluation metrics.
  - Streamlit application (`main_st.py`) for visual dataset exploration, feature inspection, and inference.
- `data/` — DeepPCB dataset images and bounding-box annotations.
- `data_cache/` — Precomputed multi-channel tensors per experiment for fast epoch loading.
- `checkpoints/` — Model weights (`.ckpt` / `.pth`), organized by experiment name.
- `runs/` — TensorBoard training logs per experiment.
- `experiments/` — Experiment logs, training histories, and metric summaries.
- `archive/` — Historical scripts and legacy prototypes.

## Environment & Tooling Conventions
- Always run Python commands and scripts via `uv` (e.g. `uv run python ...`).
- Streamlit app runs via `uv run python -m streamlit run src/main_st.py --server.port 8080`.
