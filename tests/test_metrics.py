import os
import sys
import numpy as np
import torch
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from src.metrics import evaluate_single_mask, InstanceDefectEvaluator


def test_perfect_match():
    gt = np.zeros((640, 640), dtype=np.uint8)
    gt[50:70, 50:70] = 1  # Defect 1
    gt[200:230, 200:230] = 2  # Defect 2

    pred = np.zeros((640, 640), dtype=np.uint8)
    pred[50:70, 50:70] = 1
    pred[200:230, 200:230] = 2

    res = evaluate_single_mask(pred, gt)
    assert res["total_gt"] == 2
    assert res["tp_gt"] == 2
    assert res["fn"] == 0
    assert res["fp"] == 0
    assert np.isclose(res["recall"], 1.0)
    assert np.isclose(res["precision"], 1.0)
    assert np.isclose(res["f1"], 1.0)
    print("[PASS] test_perfect_match passed")


def test_missed_defect():
    gt = np.zeros((640, 640), dtype=np.uint8)
    gt[50:70, 50:70] = 1  # Defect 1
    gt[200:230, 200:230] = 2  # Defect 2

    # Model only detected Defect 1, missed Defect 2
    pred = np.zeros((640, 640), dtype=np.uint8)
    pred[52:68, 52:68] = 1

    res = evaluate_single_mask(pred, gt)
    assert res["total_gt"] == 2
    assert res["tp_gt"] == 1
    assert res["fn"] == 1
    assert res["fp"] == 0
    assert np.isclose(res["recall"], 0.5)
    assert np.isclose(res["precision"], 1.0)
    assert np.isclose(res["f1"], 2 * (1.0 * 0.5) / 1.5)
    print("[PASS] test_missed_defect passed")


def test_false_alarm():
    gt = np.zeros((640, 640), dtype=np.uint8)
    gt[50:70, 50:70] = 1  # Defect 1

    # Model detected Defect 1, and created a phantom defect at 400:430
    pred = np.zeros((640, 640), dtype=np.uint8)
    pred[50:70, 50:70] = 1
    pred[400:430, 400:430] = 3

    res = evaluate_single_mask(pred, gt)
    assert res["total_gt"] == 1
    assert res["tp_gt"] == 1
    assert res["fn"] == 0
    assert res["total_pred"] == 2
    assert res["tp_pred"] == 1
    assert res["fp"] == 1
    assert np.isclose(res["recall"], 1.0)
    assert np.isclose(res["precision"], 0.5)
    assert np.isclose(res["f1"], 2 * (0.5 * 1.0) / 1.5)
    print("[PASS] test_false_alarm passed")


def test_evaluator_batch_and_speed():
    evaluator = InstanceDefectEvaluator()

    # Batch of 8 images (640x640)
    b_preds = torch.zeros((8, 640, 640), dtype=torch.long)
    b_targets = torch.zeros((8, 640, 640), dtype=torch.long)

    for i in range(8):
        b_targets[i, 100:130, 100:130] = 1
        b_preds[i, 105:125, 105:125] = 1

    t0 = time.time()
    evaluator.update(b_preds, b_targets)
    elapsed = time.time() - t0

    metrics = evaluator.compute()
    assert metrics["detected_gt_defects"] == 8
    assert metrics["total_gt_defects"] == 8
    assert metrics["false_alarms"] == 0
    assert np.isclose(metrics["defect_recall"], 1.0)
    assert np.isclose(metrics["defect_precision"], 1.0)
    assert np.isclose(metrics["defect_f1"], 1.0)
    print(f"[PASS] test_evaluator_batch_and_speed passed: 8 images processed in {elapsed * 1000:.1f} ms")


if __name__ == "__main__":
    test_perfect_match()
    test_missed_defect()
    test_false_alarm()
    test_evaluator_batch_and_speed()
    print("\nAll unit tests passed successfully!")
