import cv2
import numpy as np
import torch


# MARK: evaluate_single_mask
def evaluate_single_mask(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    min_area: int = 5,
    overlap_ratio: float = 0.1,
    min_overlap_pixels: int = 3,
):
    """
    Evaluates defect detection performance on a single image at the instance/component level.

    Args:
        pred_mask (np.ndarray): Predicted mask (H, W), integer class IDs (0 is background).
        gt_mask (np.ndarray): Ground truth mask (H, W), integer class IDs (0 is background).
        min_area (int): Minimum pixel area of a connected component to be considered a real defect (filters noise).
        overlap_ratio (float): Required overlap fraction of the component area to count as a detection.
        min_overlap_pixels (int): Absolute minimum overlapping pixels to count as a detection.

    Returns:
        dict: Counts of TP_gt, FN, TP_pred, FP, and derived Recall, Precision, F1.
    """
    pred_binary = (pred_mask > 0).astype(np.uint8)
    gt_binary = (gt_mask > 0).astype(np.uint8)

    num_gt, labels_gt, stats_gt, _ = cv2.connectedComponentsWithStats(gt_binary, connectivity=8)
    num_pred, labels_pred, stats_pred, _ = cv2.connectedComponentsWithStats(pred_binary, connectivity=8)

    tp_gt = 0
    fn = 0
    # Evaluate Ground Truth defects (Recall / Hit Rate)
    for i in range(1, num_gt):
        area = stats_gt[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue

        component_mask = (labels_gt == i)
        overlap = np.count_nonzero(pred_binary[component_mask])
        threshold = max(min_overlap_pixels, int(area * overlap_ratio))

        if overlap >= threshold:
            tp_gt += 1
        else:
            fn += 1

    # Evaluate Predicted defects (Precision / False Alarm Rate)
    tp_pred = 0
    fp = 0
    for j in range(1, num_pred):
        area = stats_pred[j, cv2.CC_STAT_AREA]
        if area < min_area:
            continue

        component_mask = (labels_pred == j)
        overlap = np.count_nonzero(gt_binary[component_mask])
        threshold = max(min_overlap_pixels, int(area * overlap_ratio))

        if overlap >= threshold:
            tp_pred += 1
        else:
            fp += 1

    total_gt = tp_gt + fn
    total_pred = tp_pred + fp

    recall = (tp_gt / total_gt) if total_gt > 0 else 1.0
    precision = (tp_pred / total_pred) if total_pred > 0 else 1.0

    if recall + precision > 0:
        f1 = 2.0 * (precision * recall) / (precision + recall)
    else:
        f1 = 0.0

    return {
        "tp_gt": tp_gt,
        "fn": fn,
        "total_gt": total_gt,
        "tp_pred": tp_pred,
        "fp": fp,
        "total_pred": total_pred,
        "recall": recall,
        "precision": precision,
        "f1": f1,
    }


# MARK: InstanceDefectEvaluator
class InstanceDefectEvaluator:
    """
    Accumulator for instance-level defect metrics across an entire validation epoch or test set.
    """
    def __init__(self, min_area: int = 5, overlap_ratio: float = 0.1, min_overlap_pixels: int = 3):
        self.min_area = min_area
        self.overlap_ratio = overlap_ratio
        self.min_overlap_pixels = min_overlap_pixels
        self.reset()

    def reset(self):
        self.total_gt = 0
        self.detected_gt = 0
        self.total_fn = 0
        self.total_pred = 0
        self.valid_pred = 0
        self.total_fp = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """
        Processes a batch of predictions and targets.

        Args:
            preds (torch.Tensor): Shape (B, H, W) or (H, W), integer class IDs or boolean mask.
            targets (torch.Tensor): Shape (B, H, W) or (H, W), integer class IDs or boolean mask.
        """
        preds_np = preds.detach().cpu().numpy()
        targets_np = targets.detach().cpu().numpy()

        if preds_np.ndim == 2:
            preds_np = np.expand_dims(preds_np, axis=0)
            targets_np = np.expand_dims(targets_np, axis=0)

        batch_size = preds_np.shape[0]
        for b in range(batch_size):
            res = evaluate_single_mask(
                preds_np[b],
                targets_np[b],
                min_area=self.min_area,
                overlap_ratio=self.overlap_ratio,
                min_overlap_pixels=self.min_overlap_pixels,
            )
            self.detected_gt += res["tp_gt"]
            self.total_fn += res["fn"]
            self.total_gt += res["total_gt"]

            self.valid_pred += res["tp_pred"]
            self.total_fp += res["fp"]
            self.total_pred += res["total_pred"]

    def compute(self) -> dict:
        """
        Calculates cumulative metrics across all accumulated batches.
        """
        recall = (self.detected_gt / self.total_gt) if self.total_gt > 0 else 1.0
        precision = (self.valid_pred / self.total_pred) if self.total_pred > 0 else 1.0

        if recall + precision > 0:
            f1 = 2.0 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0

        return {
            "defect_recall": float(recall),
            "defect_precision": float(precision),
            "defect_f1": float(f1),
            "total_gt_defects": int(self.total_gt),
            "detected_gt_defects": int(self.detected_gt),
            "missed_gt_defects": int(self.total_fn),
            "total_pred_defects": int(self.total_pred),
            "valid_pred_defects": int(self.valid_pred),
            "false_alarms": int(self.total_fp),
        }
