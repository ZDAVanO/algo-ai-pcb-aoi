import os
import cv2
import numpy as np
import config as cfg
from ImageUtils import ImageUtils

def get_paths_from_txt(txt_path):
    """
    Reconstructs image paths based on the annotation file path.
    """
    folder_path = os.path.dirname(txt_path)
    filename = os.path.basename(txt_path)
    base_name = os.path.splitext(filename)[0].replace("_not", "") 
    
    group_path = os.path.dirname(folder_path)
    img_folder_name = folder_path.split(os.sep)[-1].replace('_not', '')
    img_folder = os.path.join(group_path, img_folder_name)

    ext = cfg.DATASET_IMAGE_EXTENSION
    
    test_path = os.path.join(img_folder, f"{base_name}_test.{ext}")
    # Fallback for jpg/jpeg variations if configured as such
    if not os.path.exists(test_path) and ext in ['jpg', 'jpeg']:
        test_path_alt = os.path.join(img_folder, f"{base_name}_test.jpeg" if ext == 'jpg' else f"{base_name}_test.jpg")
        if os.path.exists(test_path_alt):
            test_path = test_path_alt

    temp_path = os.path.join(img_folder, f"{base_name}_temp.{ext}")
    if not os.path.exists(temp_path) and ext in ['jpg', 'jpeg']:
        temp_path_alt = os.path.join(img_folder, f"{base_name}_temp.jpeg" if ext == 'jpg' else f"{base_name}_temp.jpg")
        if os.path.exists(temp_path_alt):
            temp_path = temp_path_alt
    
    return base_name, group_path, test_path, temp_path


def scan_dataset(root_dir, img_exts):
    """
    Scans the root directory for image pairs and corresponding annotation files.
    Matches files by ID (filename without extension/suffix).
    Returns a list of dicts: {'id': str, 'txt_path': str, 'test_path': str, 'temp_path': str}
    """
    # 1. Index all images
    # key: id (e.g. "92000000") -> val: {'test': path, 'temp': path}
    images_map = {}
    
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            lower_file = file.lower()
            if any(lower_file.endswith(f".{ext}") for ext in img_exts):
                name_no_ext = os.path.splitext(file)[0]
                
                img_id = None
                type_key = None
                
                if name_no_ext.endswith("_test"):
                    img_id = name_no_ext[:-5]
                    type_key = 'test'
                elif name_no_ext.endswith("_temp"):
                    img_id = name_no_ext[:-5]
                    type_key = 'temp'
                
                if img_id:
                    if img_id not in images_map:
                        images_map[img_id] = {}
                    images_map[img_id][type_key] = os.path.join(root, file)

    # 2. Find txt files and match
    valid_pairs = []
    
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith(".txt"):
                txt_id = os.path.splitext(file)[0]
                
                if txt_id in images_map:
                    imgs = images_map[txt_id]
                    if 'test' in imgs and 'temp' in imgs:
                        valid_pairs.append({
                            'id': txt_id,
                            'txt_path': os.path.join(root, file),
                            'test_path': imgs['test'],
                            'temp_path': imgs['temp']
                        })
    
    return valid_pairs


def generate_mask_for_file(test_img, temp_img, annotation_lines):
    """
    Generates a mask for a single annotation, given two images and annotation lines.
    Args:
        test_img (np.ndarray): Test image (grayscale, uint8).
        temp_img (np.ndarray): Template image (grayscale, uint8).
        annotation_lines (list of str): Lines from annotation file.
    Returns:
        final_mask (np.ndarray): Mask with defect classes.
        error (str or None): Error message if any.
    """
    if test_img is None or temp_img is None:
        return None, "Input images are None"

    if test_img.shape != temp_img.shape:
        return None, "Input images must have the same shape"

    # Use ImageUtils to compare images (handles binarization internally)
    # pos: appeared in test (relative to temp)
    # neg: disappeared in test (relative to temp)
    pos, neg = ImageUtils.compare_binary_images(temp_img, test_img)
    
    # Combine positive and negative differences into a single mask (0/255)
    diff_thresh = ((pos | neg) * 255).astype(np.uint8)

    # --- Post-processing pipeline ---
    # List of functions to apply to the difference mask to remove noise
    processing_steps = [
        # 1. Morphological Opening (Simple, but might round edges)
        # lambda m: ImageUtils.remove_noise_opening(m, kernel_size=3),
        
        # 2. Erosion with Reconstruction (Better shape preservation)
        lambda m: ImageUtils.remove_noise_reconstruction(m, kernel_size=3, iterations=1),
        
        # 3. Geometry filtering (Removes thin lines/small dots specifically)
        # lambda m: ImageUtils.remove_noise_geometry(m, min_area=20, min_width=1),
    ]

    for step in processing_steps:
        diff_thresh = step(diff_thresh)
    # --------------------------------

    final_mask = np.zeros_like(diff_thresh, dtype=np.uint8)

    try:
        for line in annotation_lines:
            parts = list(map(int, line.strip().split()))
            if len(parts) < 5:
                continue

            x1, y1, x2, y2, defect_type = parts[:5]

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(test_img.shape[1], x2)
            y2 = min(test_img.shape[0], y2)

            roi_diff = diff_thresh[y1:y2, x1:x2]
            roi_mask = final_mask[y1:y2, x1:x2]

            # Apply mapping from dataset class (1-6) to our class (1-4)
            mapped_defect = cfg.DATASET_CLASS_MAPPING.get(defect_type, defect_type)

            roi_mask[roi_diff > 0] = mapped_defect
            final_mask[y1:y2, x1:x2] = roi_mask

    except Exception as e:
        return None, f"Error parsing annotation: {e}"

    return final_mask, None
