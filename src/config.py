import numpy as np
import datetime
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Dataset settings ---
DATASET_IMAGE_EXTENSION = "png"  # Format of dataset images: 'jpg' or 'png'
DeepPCB_DIR = str(PROJECT_ROOT / "data" / "DeepPCB" / "PCBData")
DeepPCB_MASKS_DIR = str(PROJECT_ROOT / "data" / "DeepPCB" / "PCBData" / "masks")
TRAIN_SAMPLES = 250
VAL_SAMPLES = 250

# --- Experiment Presets (Registry for Ablation Study) ---
EXPERIMENT_PRESETS = {
    # 2 channels (End-to-End Baseline: raw test and reference images)
    "exp_2ch_baseline":  ["test", "ref"],

    # # 2 channels (True Negative Control: only golden template, zero defect information)
    # "exp_2ch_only_ref":  ["ref", "edges_mask"],

    # 3 channels (Attention / anomaly hints)
    # "exp_3ch_diff":      ["test", "ref", "diff_clean"],
    # "exp_3ch_lca":       ["test", "ref", "lca"],
    "exp_3ch_diff_lca":  ["test", "ref", "diff_lca"],

    # # 3 channels (Negative Control: ambiguous LCA diff without test image - no defect sign)
    # "exp_3ch_ambiguous_lca": ["ref", "diff_lca", "edges_mask"],

    # # 3 channels (Negative Control 1: Only defective PCB geometry, no reference template)
    # "exp_3ch_no_ref":        ["test", "dist_test", "skel_test"],

    # # 3 channels (Negative Control 2: Only anomaly difference maps, no board context)
    # "exp_3ch_only_diff":     ["diff_clean", "lca", "diff_lca"],

    # 4 channels (Semantic defect separation: missing vs added copper with LCA)
    "exp_4ch_lca_diff":  ["test", "ref", "diff_lost_lca", "diff_added_lca"],

    # 5 channels (Geometric / structural context)
    # "exp_5ch_edges":     ["test", "ref", "diff_lost_lca", "diff_added_lca", "edges_mask"],
    "exp_5ch_skel":      ["test", "ref", "diff_lost_lca", "diff_added_lca", "skel_ref"],
}

# Active experiment selection (supports environment variable for multiprocess worker safety)
ACTIVE_EXPERIMENT = os.environ.get("PCB_ACTIVE_EXPERIMENT", "exp_4ch_lca_diff")
if ACTIVE_EXPERIMENT not in EXPERIMENT_PRESETS:
    ACTIVE_EXPERIMENT = "exp_4ch_lca_diff"
ACTIVE_CHANNELS = EXPERIMENT_PRESETS[ACTIVE_EXPERIMENT]

def set_active_experiment(name: str):
    """Dynamically switch active experiment preset and update channel count."""
    global ACTIVE_EXPERIMENT, ACTIVE_CHANNELS, IN_CHANNELS
    if name not in EXPERIMENT_PRESETS:
        raise ValueError(f"Unknown experiment preset '{name}'. Available: {list(EXPERIMENT_PRESETS.keys())}")
    ACTIVE_EXPERIMENT = name
    os.environ["PCB_ACTIVE_EXPERIMENT"] = name
    ACTIVE_CHANNELS = EXPERIMENT_PRESETS[name]
    IN_CHANNELS = len(ACTIVE_CHANNELS)

# --- Model settings ---
IMAGE_SIZE = (640, 640)  # (width, height)
# IMAGE_SIZE = (320, 320)
IN_CHANNELS = len(ACTIVE_CHANNELS)  # Automatically derived from active experiment
ENCODER_NAME = "resnet18"  # Encoder for segmentation model

# --- Training settings ---
BATCH_SIZE = 8
MAX_EPOCHS = 300
LR = 0.0001

# --- Checkpoint settings ---
CHECKPOINTS_DIR = "checkpoints"

# --- Cache settings ---
USE_CACHE = True
CACHE_DIR = "data_cache"  # Directory to store precomputed multichannel inputs
CACHE_VERSION = 2         # Updated version for declarative presets
CLEAR_CACHE_ON_START = False  # Keep precomputed cache between training runs


# Seed setting for reproducible runs
RANDOM_SEED = None

def set_seed(seed: int):
    global RANDOM_SEED
    RANDOM_SEED = seed


# MARK: get_experiment_name
def get_experiment_name():
    now = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")
    seed_str = f"_seed={RANDOM_SEED}" if RANDOM_SEED is not None else ""
    return (
        f"rm-{now}-{ACTIVE_EXPERIMENT}{seed_str}"
        f"-enc={ENCODER_NAME}"
        f"_ic={IN_CHANNELS}"
        f"_bs={BATCH_SIZE}"
        f"_lr={LR}"
        f"_ts={TRAIN_SAMPLES}"
        f"_vs={VAL_SAMPLES}"
    )



# DEFECT_CLASSES = {
#     0: ("Background", (0, 0, 0)),
#     1: ("Open", (255, 0, 0)),            # Critical Missing
#     2: ("Short", (0, 255, 0)),           # Critical Excess
#     3: ("Excess Copper", (255, 255, 0)), # Spur, Copper
#     4: ("Missing Copper", (0, 0, 255))   # Mouse bite, Pin-hole
# }

DEFECT_CLASSES = {
    0: ("Background", (0, 0, 0)),
    1: ("Open", (255, 0, 0)),
    2: ("Short", (0, 255, 0)),
    3: ("Mouse bite", (0, 0, 255)),
    4: ("Spur", (255, 255, 0)),
    5: ("Copper", (0, 255, 255)),
    6: ("Pin-hole", (255, 0, 255))
}

# Mapping from DeepPCB dataset classes (1-6) to our classes (1-6)
# 1:Open, 2:Short, 3:Mouse bite, 4:Spur, 5:Copper, 6:Pin-hole
DATASET_CLASS_MAPPING = {
    1: 1, # Open
    2: 2, # Short
    3: 3, # Mouse bite
    4: 4, # Spur
    5: 5, # Copper
    6: 6  # Pin-hole
}

def get_color_palette():
    """Returns an ordered numpy array of RGB colors for classes 0-6."""
    colors = [DEFECT_CLASSES[i][1] for i in range(len(DEFECT_CLASSES))]
    return np.array(colors, dtype=np.uint8)

def get_legend_markdown():
    lines = []
    for i, (name, color) in DEFECT_CLASSES.items():
        if i == 0: continue 
        rgb_str = f"rgb({color[0]}, {color[1]}, {color[2]})"
        lines.append(f"<span style='color:{rgb_str}'>■</span> {i} - {name}")
    return "<br>".join(lines)




