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

# --- Model settings ---
IMAGE_SIZE = (640, 640)  # (width, height)
# IMAGE_SIZE = (320, 320)
IN_CHANNELS = 4          # Number of input channels for the model (Test, Ref, DiffLost, DiffAdded)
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
CACHE_VERSION = 1         # Change this if you modify logic in input_builder.py
CLEAR_CACHE_ON_START = True  # If True, deletes CACHE_DIR before training starts


# MARK: get_experiment_name
def get_experiment_name():
    now = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")
    return (
        f"rm-{now}-unet-enc={ENCODER_NAME}"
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
    md = ""
    for i, (name, color) in DEFECT_CLASSES.items():
        if i == 0: continue 
        rgb_str = f"rgb({color[0]}, {color[1]}, {color[2]})"
        md += f"- <span style='color:{rgb_str}'>■</span> {i} - {name}\n"
    return md




