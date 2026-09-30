import os
import sys
import numpy as np
import torch
import cv2
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from src.image_processing.input_builder import prepare_multichannel_input
from src.image_processing.misalignment_utils import apply_misalignment
from src.model_setup import create_unet_model
from src.metrics import evaluate_single_mask, InstanceDefectEvaluator


def test_end_to_end_inference_pipeline():
    """
    End-to-End System Test:
    Raw image pair -> Multichannel Input -> Model Inference -> Argmax -> Postprocessing -> Evaluation Metrics.
    """
    # 1. Synthetic raw test and template images
    ref_img = np.full((640, 640), 200, dtype=np.uint8)
    cv2.circle(ref_img, (320, 320), 40, 50, -1)  # Synthetic pad

    test_img = ref_img.copy()
    cv2.circle(test_img, (320, 320), 10, 200, -1)  # Synthetic pinhole defect

    # 2. Build 2ch tensor
    input_tensor = prepare_multichannel_input(test_img, ref_img, size=(640, 640), channel_names=["test", "ref"])
    # Convert (H, W, C) -> (1, C, H, W)
    torch_input = torch.from_numpy(input_tensor).permute(2, 0, 1).unsqueeze(0).float()

    # 3. Model forward pass
    model = create_unet_model(in_channels=2, encoder_name="resnet18")
    model.eval()
    with torch.no_grad():
        logits = model(torch_input)
    assert logits.shape == (1, 7, 640, 640)

    # 4. Argmax mask
    pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    # 5. Morphological postprocessing (opening 3x3)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean_mask = cv2.morphologyEx(pred_mask, cv2.MORPH_OPEN, kernel)
    assert clean_mask.shape == (640, 640)

    # 6. Evaluation metrics pipeline
    gt_mask = np.zeros((640, 640), dtype=np.uint8)
    gt_mask[310:330, 310:330] = 6  # Class 6: Pinhole

    result = evaluate_single_mask(clean_mask, gt_mask)
    assert "recall" in result
    assert "precision" in result
    assert "f1" in result
    assert "total_gt" in result
    assert result["total_gt"] == 1


def test_edge_case_completely_clean_board():
    """
    Edge-Case Robustness Test:
    Both test and reference boards are identical (zero defects).
    Ensures no ZeroDivisionError and correct handling of empty masks.
    """
    clean_gt = np.zeros((640, 640), dtype=np.uint8)
    clean_pred = np.zeros((640, 640), dtype=np.uint8)

    res = evaluate_single_mask(clean_pred, clean_gt)

    assert res["total_gt"] == 0
    assert res["total_pred"] == 0
    assert res["fp"] == 0
    assert res["fn"] == 0
    assert res["recall"] == 1.0
    assert res["precision"] == 1.0
    assert res["f1"] == 1.0


def test_misalignment_simulation_pipeline():
    """
    Robustness Test:
    Applies conveyor shift and rotation, verifies pipeline runs without boundary errors.
    """
    test_img = np.full((640, 640), 128, dtype=np.uint8)
    cv2.rectangle(test_img, (100, 100), (200, 200), 255, -1)

    shifted, _ = apply_misalignment(test_img, dx=4.0, dy=-3.0, angle_deg=1.5)

    assert shifted.shape == (640, 640)
    assert shifted.dtype == np.uint8
    assert not np.isnan(shifted).any()
