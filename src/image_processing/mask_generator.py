import cv2
import numpy as np

import config as cfg
from .ImageUtils import ImageUtils



# MARK: generate_mask
def generate_mask(test_img, temp_img, annotation_lines):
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



    # # --- Post-processing pipeline ---
    # # List of functions to apply to the difference mask to remove noise
    # processing_steps = [
    #     # 1. Morphological Opening (Simple, but might round edges)
    #     # lambda m: ImageUtils.remove_noise_opening(m, kernel_size=3),
        
    #     # 2. Erosion with Reconstruction (Better shape preservation)
    #     lambda m: ImageUtils.remove_noise_reconstruction(m, kernel_size=3, iterations=1),
        
    #     # 3. Geometry filtering (Removes thin lines/small dots specifically)
    #     # lambda m: ImageUtils.remove_noise_geometry(m, min_area=20, min_width=1),
    # ]

    # for step in processing_steps:
    #     diff_thresh = step(diff_thresh)





    # Create a "safe zone" mask at the edges
    kernel = np.ones((3,3), np.uint8)
    # Gradient - essentially contours with a thickness of 3 pixels
    edges_mask = cv2.morphologyEx(temp_img, cv2.MORPH_GRADIENT, kernel)

    # Calculate the absolute difference
    diff_abs = cv2.absdiff(temp_img, test_img)

    # "Disable" the difference where it falls on the edges (remove ghosting)
    # That is, if the difference lies on the edge of a track, we ignore it
    diff_clean = cv2.subtract(diff_abs, edges_mask) 

    # diff_clean = iu.remove_noise_reconstruction(diff_clean, kernel_size=3, iterations=2)

    c_diff_clean = diff_clean.astype(np.float32) / 255.0

    # Use c_diff_clean for further processing
    diff_thresh = (c_diff_clean > 0.1).astype(np.uint8) * 255


    # # Remove components smaller than N pixels (e.g., 5)
    # num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(diff_thresh, connectivity=8)
    # min_area = 20
    # clean_mask = np.zeros_like(diff_thresh)
    # for i in range(1, num_labels):  # 0 - background
    #     if stats[i, cv2.CC_STAT_AREA] >= min_area:
    #         clean_mask[labels == i] = 255
    # diff_thresh = clean_mask

    diff_thresh = ImageUtils.remove_noise_reconstruction(diff_thresh, kernel_size=3, iterations=1)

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

            # Apply mapping from dataset class (1-6) to our class (1-6)
            mapped_defect = cfg.DATASET_CLASS_MAPPING.get(defect_type, defect_type)

            roi_mask[roi_diff > 0] = mapped_defect
            final_mask[y1:y2, x1:x2] = roi_mask

    except Exception as e:
        return None, f"Error parsing annotation: {e}"

    return final_mask, None
