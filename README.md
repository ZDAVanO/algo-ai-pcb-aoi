# PCB AOI Defect Segmentation

Multiclass defect segmentation for Printed Circuit Boards (PCBs) on the DeepPCB dataset (6 defect types: *open, short, mousebite, spur, copper, pinhole*). Compares a defective test image against an ideal golden template using a hybrid Classical CV + Deep Learning pipeline.

## Quick Start

### 1. Installation
Environment and dependencies are managed via [`uv`](https://docs.astral.sh/uv/):
```bash
git clone https://github.com/olehivaniuk/algo-ai-pcb-aoi.git
cd algo-ai-pcb-aoi
uv sync
```

### 2. Run Tests
```bash
uv run pytest
```

### 3. Interactive Web App
```bash
uv run python -m streamlit run src/main_st.py
```

### 4. Training
```bash
# Baseline 2-channel (test, ref)
uv run python src/train.py --experiment exp_2ch_baseline --epochs 50

# 4-channel Hybrid LCA (test, ref, diff_lost_lca, diff_added_lca)
uv run python src/train.py --experiment exp_4ch_lca_diff --epochs 50
```

## Pretrained Checkpoints

Pretrained U-Net (`resnet18`) checkpoints for the main ablation experiments (`ts=250`) and few-shot runs (`ts=50`) are hosted on Hugging Face:
- **Model Repository:** [ZDAVanO/pcb-aoi-unet](https://huggingface.co/ZDAVanO/pcb-aoi-unet)

Download the checkpoints into `checkpoints/` before running the Streamlit app:
```bash
uv run --with huggingface_hub hf download ZDAVanO/pcb-aoi-unet --local-dir checkpoints
```

## Experiment Presets

| Preset | Channels | Description |
|---|---|---|
| `exp_2ch_baseline` | `test, ref` | Raw grayscale image pair (end-to-end baseline) |
| `exp_3ch_diff` | `test, ref, diff_clean` | Added morphological difference map |
| `exp_3ch_lca` | `test, ref, lca` | Added Local Correlation Analysis map |
| `exp_4ch_lca_diff` | `test, ref, diff_lost_lca, diff_added_lca` | Separated lost/added copper with LCA |
| `exp_5ch_edges` | `4ch + edges_mask` | 4ch + template gradient edges |
| `exp_5ch_skel` | `4ch + skel_ref` | 4ch + template track skeletonization |

## Project Structure

```text
src/
├── config.py             # Config & experiment registry
├── datasets.py           # PyTorch dataset loader with .npy caching
├── model_setup.py        # U-Net factory & augmentations
├── train.py              # PyTorch Lightning training loop
├── metrics.py            # Instance & pixel-level evaluation
├── main_st.py            # Streamlit inspection app
└── image_processing/     # Classical CV & feature extraction (LCA, morphology)
tools/                    # Benchmark scripts & ablation runners
tests/                    # Test suite (unit, integration & e2e tests)
```
