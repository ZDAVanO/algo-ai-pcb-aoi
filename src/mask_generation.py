import os
import cv2
import numpy as np
import config as cfg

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

    diff = cv2.absdiff(test_img, temp_img)
    _, diff_thresh = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY)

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

            roi_mask[roi_diff > 0] = defect_type
            final_mask[y1:y2, x1:x2] = roi_mask

    except Exception as e:
        return None, f"Error parsing annotation: {e}"

    return final_mask, None
