import numpy as np

# IMAGE_SIZE = (640, 640)  # (width, height)
IMAGE_SIZE = (320, 320)  # (width, height)

# Format of dataset images: 'jpg' or 'png'
DATASET_IMAGE_EXTENSION = "png"

DEFECT_CLASSES = {
    0: ("Background", (0, 0, 0)),
    1: ("Open", (255, 0, 0)),
    2: ("Short", (0, 255, 0)),
    3: ("Mouse bite", (0, 0, 255)),
    4: ("Spur", (255, 255, 0)),
    5: ("Copper", (0, 255, 255)),
    6: ("Pin-hole", (255, 0, 255))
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




