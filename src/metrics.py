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
    num_classes: int = 6,
):
    """
    Evaluates defect detection and multiclass classification performance on a single image
    at the instance/component level.

    Args:
        pred_mask (np.ndarray): Predicted mask (H, W), integer class IDs (0 is background).
        gt_mask (np.ndarray): Ground truth mask (H, W), integer class IDs (0 is background).
        min_area (int): Minimum pixel area of a connected component to be considered a real defect.
        overlap_ratio (float): Required overlap fraction of the component area to count as a detection.
        min_overlap_pixels (int): Absolute minimum overlapping pixels to count as a detection.
        num_classes (int): Number of defect classes (default 6: 1..6).

    Returns:
        dict: Counts of binary detection and class-specific detection/classification.
    """
    pred_binary = (pred_mask > 0).astype(np.uint8)
    gt_binary = (gt_mask > 0).astype(np.uint8)

    num_gt, labels_gt, stats_gt, _ = cv2.connectedComponentsWithStats(gt_binary, connectivity=8)
    num_pred, labels_pred, stats_pred, _ = cv2.connectedComponentsWithStats(pred_binary, connectivity=8)

    tp_gt = 0
    fn = 0
    tp_gt_cls = {c: 0 for c in range(1, num_classes + 1)}
    total_gt_cls = {c: 0 for c in range(1, num_classes + 1)}

    # Evaluate Ground Truth defects (Recall / Hit Rate)
    for i in range(1, num_gt):
        area = stats_gt[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue

        component_mask = (labels_gt == i)
        gt_vals = gt_mask[component_mask]
        gt_vals_defects = gt_vals[gt_vals > 0]
        gt_class = int(np.bincount(gt_vals_defects).argmax()) if len(gt_vals_defects) > 0 else 0
        if gt_class < 1 or gt_class > num_classes:
            continue

        total_gt_cls[gt_class] += 1

        overlap = np.count_nonzero(pred_binary[component_mask])
        threshold = max(min_overlap_pixels, int(area * overlap_ratio))

        if overlap >= threshold:
            tp_gt += 1
            # Check if majority predicted class on the overlapping region matches gt_class
            pred_overlap = pred_mask[component_mask]
            pred_overlap_defects = pred_overlap[pred_overlap > 0]
            if len(pred_overlap_defects) > 0:
                pred_majority_class = int(np.bincount(pred_overlap_defects).argmax())
                if pred_majority_class == gt_class:
                    tp_gt_cls[gt_class] += 1
        else:
            fn += 1

    # Evaluate Predicted defects (Precision / False Alarm Rate)
    tp_pred = 0
    fp = 0
    tp_pred_cls = {c: 0 for c in range(1, num_classes + 1)}
    total_pred_cls = {c: 0 for c in range(1, num_classes + 1)}

    for j in range(1, num_pred):
        area = stats_pred[j, cv2.CC_STAT_AREA]
        if area < min_area:
            continue

        component_mask = (labels_pred == j)
        pred_vals = pred_mask[component_mask]
        pred_vals_defects = pred_vals[pred_vals > 0]
        pred_class = int(np.bincount(pred_vals_defects).argmax()) if len(pred_vals_defects) > 0 else 0
        if pred_class < 1 or pred_class > num_classes:
            continue

        total_pred_cls[pred_class] += 1

        overlap = np.count_nonzero(gt_binary[component_mask])
        threshold = max(min_overlap_pixels, int(area * overlap_ratio))

        if overlap >= threshold:
            tp_pred += 1
            gt_overlap = gt_mask[component_mask]
            gt_overlap_defects = gt_overlap[gt_overlap > 0]
            if len(gt_overlap_defects) > 0:
                gt_majority_class = int(np.bincount(gt_overlap_defects).argmax())
                if gt_majority_class == pred_class:
                    tp_pred_cls[pred_class] += 1
        else:
            fp += 1

    total_gt = tp_gt + fn
    total_pred = tp_pred + fp

    recall = (tp_gt / total_gt) if total_gt > 0 else 1.0
    precision = (tp_pred / total_pred) if total_pred > 0 else 1.0
    f1 = 2.0 * (precision * recall) / (precision + recall) if (recall + precision > 0) else 0.0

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
        "tp_gt_cls": tp_gt_cls,
        "total_gt_cls": total_gt_cls,
        "tp_pred_cls": tp_pred_cls,
        "total_pred_cls": total_pred_cls,
    }


# MARK: InstanceDefectEvaluator
class InstanceDefectEvaluator:
    """
    Accumulator for instance-level defect metrics across an entire validation epoch or test set.
    Computes both binary defect detection metrics and multiclass instance classification metrics.
    """
    def __init__(self, min_area: int = 5, overlap_ratio: float = 0.1, min_overlap_pixels: int = 3, num_classes: int = 6):
        self.min_area = min_area
        self.overlap_ratio = overlap_ratio
        self.min_overlap_pixels = min_overlap_pixels
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        self.total_gt = 0
        self.detected_gt = 0
        self.total_fn = 0
        self.total_pred = 0
        self.valid_pred = 0
        self.total_fp = 0

        self.tp_gt_cls = {c: 0 for c in range(1, self.num_classes + 1)}
        self.total_gt_cls = {c: 0 for c in range(1, self.num_classes + 1)}
        self.tp_pred_cls = {c: 0 for c in range(1, self.num_classes + 1)}
        self.total_pred_cls = {c: 0 for c in range(1, self.num_classes + 1)}

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """
        Processes a batch of predictions and targets.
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
                num_classes=self.num_classes,
            )
            self.detected_gt += res["tp_gt"]
            self.total_fn += res["fn"]
            self.total_gt += res["total_gt"]

            self.valid_pred += res["tp_pred"]
            self.total_fp += res["fp"]
            self.total_pred += res["total_pred"]

            for c in range(1, self.num_classes + 1):
                self.tp_gt_cls[c] += res["tp_gt_cls"][c]
                self.total_gt_cls[c] += res["total_gt_cls"][c]
                self.tp_pred_cls[c] += res["tp_pred_cls"][c]
                self.total_pred_cls[c] += res["total_pred_cls"][c]

    def compute(self) -> dict:
        """
        Calculates cumulative metrics across all accumulated batches.
        """
        # Binary defect detection metrics
        recall = (self.detected_gt / self.total_gt) if self.total_gt > 0 else 1.0
        precision = (self.valid_pred / self.total_pred) if self.total_pred > 0 else 1.0
        f1 = 2.0 * (precision * recall) / (precision + recall) if (recall + precision > 0) else 0.0

        # Multiclass instance classification metrics
        class_recalls = []
        class_precisions = []
        class_f1s = []
        per_class = {}

        for c in range(1, self.num_classes + 1):
            n_gt = self.total_gt_cls[c]
            n_pred = self.total_pred_cls[c]
            tp_g = self.tp_gt_cls[c]
            tp_p = self.tp_pred_cls[c]

            r = (tp_g / n_gt) if n_gt > 0 else None
            p = (tp_p / n_pred) if n_pred > 0 else 0.0

            if r is not None:
                class_recalls.append(r)
                c_f1 = 2.0 * (p * r) / (p + r) if (p + r > 0) else 0.0
                class_f1s.append(c_f1)
                class_precisions.append(p)
                per_class[c] = {
                    "recall": float(r),
                    "precision": float(p),
                    "f1": float(c_f1),
                    "gt_count": int(n_gt),
                    "pred_count": int(n_pred),
                }

        macro_class_recall = float(np.mean(class_recalls)) if class_recalls else 0.0
        macro_class_precision = float(np.mean(class_precisions)) if class_precisions else 0.0
        macro_class_f1 = float(np.mean(class_f1s)) if class_f1s else 0.0

        return {
            "defect_recall": float(recall),
            "defect_precision": float(precision),
            "defect_f1": float(f1),
            "class_recall": macro_class_recall,
            "class_precision": macro_class_precision,
            "class_f1": macro_class_f1,
            "per_class": per_class,
            "total_gt_defects": int(self.total_gt),
            "detected_gt_defects": int(self.detected_gt),
            "missed_gt_defects": int(self.total_fn),
            "total_pred_defects": int(self.total_pred),
            "valid_pred_defects": int(self.valid_pred),
            "false_alarms": int(self.total_fp),
        }
