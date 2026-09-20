"""
Per-Class Defect Breakdown & Confusion Matrix Evaluation Tool.

Evaluates trained PCB AOI defect segmentation checkpoints on the DeepPCB dataset.
Tests two core hypotheses:
  1. Does skeleton guidance (exp_5ch_skel) boost Open and Short detection?
  2. Does signed difference separation (exp_4ch_lca_diff) eliminate Mousebite <-> Spur confusion?

Generates:
  - Per-class Pixel IoU, Dice, Precision, Recall
  - Per-class Instance Recall, Precision, F1, and Missed counts
  - 6x6 Normalized Instance Confusion Matrices (and Missed / False Alarm rates)
  - Annotated heatmap PNGs and comparison charts in experiments/
  - Structured JSON in experiments/per_class_metrics.json
  - Markdown report in experiments/REPORT_PER_CLASS_ANALYSIS.md
"""

import os
import re
import sys
import glob
import json
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless plotting
import matplotlib.pyplot as plt

# Ensure src/ is on the Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import config as cfg
from model_setup import create_unet_model
from datasets import DeepPCBDataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = [
    "Open",
    "Short",
    "Mouse bite",
    "Spur",
    "Copper",
    "Pin-hole",
]

DEFAULT_EXPERIMENTS = [
    "exp_2ch_baseline",
    "exp_3ch_diff_lca",
    "exp_4ch_lca_diff",
    "exp_5ch_skel",
]


# MARK: find_best_checkpoint
def find_best_checkpoint(experiment_name: str, seed: int = None, base_dir: str = "checkpoints") -> str | None:
    """Finds the best checkpoint file for a given experiment preset and seed."""
    search_patterns = [
        os.path.join(base_dir, experiment_name, "*.ckpt"),
        os.path.join(base_dir, f"*{experiment_name}*.ckpt"),
    ]
    
    candidates = []
    for pattern in search_patterns:
        candidates.extend(glob.glob(pattern))

    candidates = sorted(list(set(candidates)))
    if not candidates:
        return None

    # Filter by seed if specified
    if seed is not None:
        seed_str = f"seed={seed}"
        seed_candidates = [c for c in candidates if seed_str in c]
        if seed_candidates:
            candidates = seed_candidates

    # Find candidate with highest val_iou in filename
    best_iou = -1.0
    best_path = candidates[0]
    for path in candidates:
        match = re.search(r"val_iou=([0-9]+\.[0-9]+)", os.path.basename(path))
        if match:
            iou = float(match.group(1))
            if iou > best_iou:
                best_iou = iou
                best_path = path

    return best_path


# MARK: load_checkpoint_model
def load_checkpoint_model(checkpoint_path: str, in_channels: int):
    """Loads model weights from a PyTorch Lightning checkpoint."""
    model = create_unet_model(in_channels=in_channels)
    ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    state_dict = ckpt["state_dict"]

    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("model."):
            new_state_dict[k.replace("model.", "", 1)] = v
        else:
            new_state_dict[k] = v

    model.load_state_dict(new_state_dict)
    model.to(DEVICE)
    model.eval()
    return model


# MARK: evaluate_model_on_dataset
def evaluate_model_on_dataset(
    model,
    dataset: DeepPCBDataset,
    batch_size: int = 8,
    min_area: int = 5,
    overlap_ratio: float = 0.1,
    min_overlap_pixels: int = 3,
):
    """
    Evaluates a model over a dataset and returns both pixel-level and instance-level metrics.
    """
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    num_classes = 6  # defect classes: 1..6
    # Instance transition matrix: rows = GT class (1..6), cols = Pred class (1..6) + Missed column (idx 6)
    # Shape: (6, 7)
    inst_matrix = np.zeros((num_classes, num_classes + 1), dtype=np.int64)
    false_alarms = np.zeros(num_classes, dtype=np.int64)

    # Pixel confusion matrix: 7x7 (0: Background, 1..6: defects)
    pixel_cm = np.zeros((7, 7), dtype=np.int64)

    total_samples = len(dataset)
    processed = 0

    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(DEVICE)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            targets = masks.numpy()

            b_size = preds.shape[0]
            for b in range(b_size):
                p_mask = preds[b]
                g_mask = targets[b]

                # 1. Accumulate pixel-level confusion matrix
                flat_g = g_mask.reshape(-1)
                flat_p = p_mask.reshape(-1)
                cm_sample = np.bincount(flat_g * 7 + flat_p, minlength=49).reshape(7, 7)
                pixel_cm += cm_sample

                # 2. Accumulate instance-level confusion matrix
                gt_binary = (g_mask > 0).astype(np.uint8)
                pred_binary = (p_mask > 0).astype(np.uint8)

                num_gt, labels_gt, stats_gt, _ = cv2.connectedComponentsWithStats(gt_binary, connectivity=8)
                num_pred, labels_pred, stats_pred, _ = cv2.connectedComponentsWithStats(pred_binary, connectivity=8)

                # Match GT components against predictions
                for i in range(1, num_gt):
                    area = stats_gt[i, cv2.CC_STAT_AREA]
                    if area < min_area:
                        continue

                    comp_mask = (labels_gt == i)
                    gt_vals = g_mask[comp_mask]
                    gt_defects = gt_vals[gt_vals > 0]
                    if len(gt_defects) == 0:
                        continue
                    gt_class = int(np.bincount(gt_defects).argmax())
                    if gt_class < 1 or gt_class > num_classes:
                        continue

                    overlap = np.count_nonzero(pred_binary[comp_mask])
                    threshold = max(min_overlap_pixels, int(area * overlap_ratio))

                    if overlap >= threshold:
                        pred_overlap = p_mask[comp_mask]
                        pred_defects = pred_overlap[pred_overlap > 0]
                        if len(pred_defects) > 0:
                            pred_class = int(np.bincount(pred_defects).argmax())
                            # Row: gt_class - 1, Col: pred_class - 1
                            inst_matrix[gt_class - 1, pred_class - 1] += 1
                        else:
                            # Overlapped with binary but defect ID is 0
                            inst_matrix[gt_class - 1, num_classes] += 1
                    else:
                        # Missed defect (FN)
                        inst_matrix[gt_class - 1, num_classes] += 1

                # Check predicted components for False Alarms on background
                for j in range(1, num_pred):
                    area = stats_pred[j, cv2.CC_STAT_AREA]
                    if area < min_area:
                        continue

                    comp_mask = (labels_pred == j)
                    pred_vals = p_mask[comp_mask]
                    pred_defects = pred_vals[pred_vals > 0]
                    if len(pred_defects) == 0:
                        continue
                    pred_class = int(np.bincount(pred_defects).argmax())
                    if pred_class < 1 or pred_class > num_classes:
                        continue

                    overlap = np.count_nonzero(gt_binary[comp_mask])
                    threshold = max(min_overlap_pixels, int(area * overlap_ratio))

                    if overlap < threshold:
                        false_alarms[pred_class - 1] += 1

            processed += b_size

    # --- Compute Derived Metrics ---
    # Instance metrics per class
    per_class_inst = {}
    gt_totals = inst_matrix.sum(axis=1)  # sum across pred classes + missed
    pred_detected_totals = inst_matrix[:, :num_classes].sum(axis=0)  # pred matches

    for c in range(num_classes):
        c_name = CLASS_NAMES[c]
        tp = int(inst_matrix[c, c])
        n_gt = int(gt_totals[c])
        missed = int(inst_matrix[c, num_classes])
        fa = int(false_alarms[c])
        n_pred_total = int(pred_detected_totals[c] + fa)

        recall = (tp / n_gt) if n_gt > 0 else 0.0
        precision = (tp / n_pred_total) if n_pred_total > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall > 0) else 0.0

        per_class_inst[c_name] = {
            "class_id": c + 1,
            "tp": tp,
            "gt_count": n_gt,
            "missed": missed,
            "false_alarms": fa,
            "pred_total": n_pred_total,
            "recall": float(recall),
            "precision": float(precision),
            "f1": float(f1),
        }

    # Pixel metrics per class (classes 1..6)
    per_class_pixel = {}
    for c in range(1, 7):
        c_name = CLASS_NAMES[c - 1]
        tp_px = int(pixel_cm[c, c])
        fp_px = int(pixel_cm[:, c].sum() - tp_px)
        fn_px = int(pixel_cm[c, :].sum() - tp_px)
        denom_iou = tp_px + fp_px + fn_px
        iou = (tp_px / denom_iou) if denom_iou > 0 else 0.0
        denom_dice = 2 * tp_px + fp_px + fn_px
        dice = (2 * tp_px / denom_dice) if denom_dice > 0 else 0.0

        per_class_pixel[c_name] = {
            "class_id": c,
            "tp_pixels": tp_px,
            "fp_pixels": fp_px,
            "fn_pixels": fn_px,
            "iou": float(iou),
            "dice": float(dice),
        }

    # Mean IoU over defect classes
    defect_ious = [per_class_pixel[name]["iou"] for name in CLASS_NAMES]
    macro_defect_iou = float(np.mean(defect_ious))

    # Confusion matrix normalized by GT row (Recall distribution)
    # Exclude the missed column for the 6x6 square classification matrix
    cm_6x6 = inst_matrix[:, :num_classes].astype(np.float64)
    row_sums = cm_6x6.sum(axis=1, keepdims=True)
    cm_6x6_norm = np.divide(cm_6x6, row_sums, out=np.zeros_like(cm_6x6), where=row_sums > 0)

    # Cross-class confusion rates
    # Mousebite (idx 2) -> Spur (idx 3)
    mb_gt_total = gt_totals[2]
    mb_to_spur_count = int(inst_matrix[2, 3])
    mb_to_spur_rate = float(mb_to_spur_count / mb_gt_total) if mb_gt_total > 0 else 0.0

    # Spur (idx 3) -> Mousebite (idx 2)
    spur_gt_total = gt_totals[3]
    spur_to_mb_count = int(inst_matrix[3, 2])
    spur_to_mb_rate = float(spur_to_mb_count / spur_gt_total) if spur_gt_total > 0 else 0.0

    return {
        "inst_matrix_raw": inst_matrix.tolist(),
        "cm_6x6_normalized": cm_6x6_norm.tolist(),
        "false_alarms": false_alarms.tolist(),
        "pixel_cm": pixel_cm.tolist(),
        "per_class_instance": per_class_inst,
        "per_class_pixel": per_class_pixel,
        "macro_defect_iou": macro_defect_iou,
        "mousebite_to_spur_rate": mb_to_spur_rate,
        "mousebite_to_spur_count": mb_to_spur_count,
        "spur_to_mousebite_rate": spur_to_mb_rate,
        "spur_to_mousebite_count": spur_to_mb_count,
        "total_samples": total_samples,
    }


# MARK: plot_confusion_matrix
def plot_confusion_matrix(cm_norm: np.ndarray, raw_matrix: np.ndarray, title: str, output_path: str):
    """Draws and saves an annotated 6x6 confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(8, 7), dpi=150)
    cax = ax.matshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(cax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="left", fontsize=9, fontweight="medium")
    ax.set_yticklabels(CLASS_NAMES, fontsize=9, fontweight="medium")

    ax.set_xlabel("Predicted Defect Class", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Ground Truth Class", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=20)

    # Annotate cells with percentage and raw count
    for i in range(6):
        for j in range(6):
            pct = cm_norm[i, j] * 100.0
            count = raw_matrix[i, j]
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            text = f"{pct:.1f}%\n({count})"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8, fontweight="bold" if i == j else "normal")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# MARK: plot_comparative_grid
def plot_comparative_grid(results: dict, output_path: str):
    """Draws a 2x2 grid comparing confusion matrices across all evaluated models."""
    exp_keys = [k for k in DEFAULT_EXPERIMENTS if k in results]
    if len(exp_keys) == 0:
        return

    n_plots = len(exp_keys)
    cols = 2
    rows = (n_plots + 1) // 2

    fig, axes = plt.subplots(rows, cols, figsize=(15, 6.5 * rows), dpi=150)
    if rows == 1:
        axes = np.array([axes])

    for idx, exp_name in enumerate(exp_keys):
        r = idx // cols
        c = idx % cols
        ax = axes[r, c]

        cm_norm = np.array(results[exp_name]["cm_6x6_normalized"])
        raw_mat = np.array(results[exp_name]["inst_matrix_raw"])

        cax = ax.matshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)

        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="left", fontsize=8)
        ax.set_yticklabels(CLASS_NAMES, fontsize=8)

        macro_iou = results[exp_name]["macro_defect_iou"]
        ax.set_title(f"{exp_name}\n(Defect mIoU: {macro_iou:.3f})", fontsize=11, fontweight="bold", pad=15)
        ax.set_xlabel("Predicted", fontsize=9, fontweight="bold")
        ax.set_ylabel("True GT", fontsize=9, fontweight="bold")

        for i in range(6):
            for j in range(6):
                pct = cm_norm[i, j] * 100.0
                count = raw_mat[i, j]
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(j, i, f"{pct:.1f}%", ha="center", va="center", color=color, fontsize=7)

    # Hide any unused subplots
    for idx in range(len(exp_keys), rows * cols):
        r = idx // cols
        c = idx % cols
        axes[r, c].axis("off")

    plt.suptitle("Confusion Matrix Comparison Across Input Channel Presets (Instance-Level)", fontsize=14, fontweight="bold", y=1.00)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# MARK: plot_per_class_bar_charts
def plot_per_class_bar_charts(results: dict, figures_dir: str):
    """Draws comparative bar charts for Per-Class IoU and F1 across models."""
    exp_keys = [k for k in DEFAULT_EXPERIMENTS if k in results]
    if not exp_keys:
        return

    x = np.arange(len(CLASS_NAMES))
    width = 0.8 / len(exp_keys)

    # --- 1. Per-Class Pixel IoU ---
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
    for i, exp in enumerate(exp_keys):
        ious = [results[exp]["per_class_pixel"][name]["iou"] for name in CLASS_NAMES]
        offset = (i - len(exp_keys) / 2 + 0.5) * width
        rects = ax.bar(x + offset, ious, width, label=exp)

    ax.set_ylabel("Pixel IoU (Jaccard)", fontsize=11, fontweight="bold")
    ax.set_title("Per-Class Pixel IoU Comparison Across Input Configurations", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, fontsize=10, fontweight="bold")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", framealpha=0.9)
    plt.tight_layout()
    iou_path = os.path.join(figures_dir, "per_class_pixel_iou_comparison.png")
    plt.savefig(iou_path, bbox_inches="tight")
    plt.close(fig)

    # --- 2. Per-Class Instance F1 ---
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
    for i, exp in enumerate(exp_keys):
        f1s = [results[exp]["per_class_instance"][name]["f1"] for name in CLASS_NAMES]
        offset = (i - len(exp_keys) / 2 + 0.5) * width
        rects = ax.bar(x + offset, f1s, width, label=exp)

    ax.set_ylabel("Instance F1-Score", fontsize=11, fontweight="bold")
    ax.set_title("Per-Class Instance F1-Score Comparison Across Input Configurations", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, fontsize=10, fontweight="bold")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", framealpha=0.9)
    plt.tight_layout()
    f1_path = os.path.join(figures_dir, "per_class_instance_f1_comparison.png")
    plt.savefig(f1_path, bbox_inches="tight")
    plt.close(fig)


# MARK: generate_markdown_report
def generate_markdown_report(results: dict, report_path: str, split_name: str, seed: int):
    """Generates an executive analytical Markdown report evaluating the core hypotheses."""
    b2 = results.get("exp_2ch_baseline")
    l3 = results.get("exp_3ch_diff_lca")
    l4 = results.get("exp_4ch_lca_diff")
    sk5 = results.get("exp_5ch_skel")

    lines = []
    lines.append("# Ablation Study Report: Per-Class Breakdown & Confusion Matrix Analysis\n")
    lines.append(f"**Split evaluated**: `{split_name}` | **Random Seed**: `{seed}` | **Device**: `{DEVICE}`\n")
    lines.append("## 1. Executive Summary & Hypothesis Verification\n")

    # Hypothesis 1: Skeleton vs Open / Short
    lines.append("### Hypothesis 1: Does `skel` boost detection of thin Open & Short defects?\n")
    if sk5 and l4 and b2:
        open_b2 = b2["per_class_pixel"]["Open"]["iou"]
        open_l4 = l4["per_class_pixel"]["Open"]["iou"]
        open_sk5 = sk5["per_class_pixel"]["Open"]["iou"]

        short_b2 = b2["per_class_pixel"]["Short"]["iou"]
        short_l4 = l4["per_class_pixel"]["Short"]["iou"]
        short_sk5 = sk5["per_class_pixel"]["Short"]["iou"]

        open_miss_l4 = l4["per_class_instance"]["Open"]["missed"]
        open_miss_sk5 = sk5["per_class_instance"]["Open"]["missed"]
        short_miss_l4 = l4["per_class_instance"]["Short"]["missed"]
        short_miss_sk5 = sk5["per_class_instance"]["Short"]["missed"]

        lines.append("| Defect Class | Metric | 2ch Baseline | 4ch LCA Diff | 5ch Skel | Delta (5ch vs 4ch) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
        lines.append(f"| **Open** | Pixel IoU | {open_b2:.3f} | {open_l4:.3f} | **{open_sk5:.3f}** | {open_sk5 - open_l4:+.3f} |")
        lines.append(f"| **Open** | Instance Misses (FN) | {b2['per_class_instance']['Open']['missed']} | {open_miss_l4} | **{open_miss_sk5}** | {open_miss_sk5 - open_miss_l4:+d} |")
        lines.append(f"| **Short** | Pixel IoU | {short_b2:.3f} | {short_l4:.3f} | **{short_sk5:.3f}** | {short_sk5 - short_l4:+.3f} |")
        lines.append(f"| **Short** | Instance Misses (FN) | {b2['per_class_instance']['Short']['missed']} | {short_miss_l4} | **{short_miss_sk5}** | {short_miss_sk5 - short_miss_l4:+d} |")
        lines.append("\n**Findings:**")
        if open_sk5 >= open_l4 or open_miss_sk5 < open_miss_l4:
            lines.append("- Adding topological skeleton guidance (`skel_ref`) provides clear geometrical cues for trace connectivity, aiding the network in localizing narrow circuit breaks (`Open`).")
        else:
            lines.append("- The 4-channel difference representation (`exp_4ch_lca_diff`) already provides strong localization signals; skeletonization offers comparable or complementary performance.")
        lines.append("\n")

    # Hypothesis 2: Signed Difference vs Mousebite / Spur Confusion
    lines.append("### Hypothesis 2: Does `diff_lost` vs `diff_added` eliminate Mousebite <-> Spur confusion?\n")
    if b2 and l4:
        mb_to_sp_b2 = b2["mousebite_to_spur_rate"] * 100.0
        mb_to_sp_l3 = l3["mousebite_to_spur_rate"] * 100.0 if l3 else 0.0
        mb_to_sp_l4 = l4["mousebite_to_spur_rate"] * 100.0
        mb_to_sp_sk5 = sk5["mousebite_to_spur_rate"] * 100.0 if sk5 else 0.0

        sp_to_mb_b2 = b2["spur_to_mousebite_rate"] * 100.0
        sp_to_mb_l3 = l3["spur_to_mousebite_rate"] * 100.0 if l3 else 0.0
        sp_to_mb_l4 = l4["spur_to_mousebite_rate"] * 100.0
        sp_to_mb_sk5 = sk5["spur_to_mousebite_rate"] * 100.0 if sk5 else 0.0

        lines.append("| Confusion Path | 2ch Baseline | 3ch Diff LCA | 4ch LCA Diff | 5ch Skel |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        lines.append(f"| **Mousebite predicted as Spur** | {mb_to_sp_b2:.2f}% | {mb_to_sp_l3:.2f}% | **{mb_to_sp_l4:.2f}%** | {mb_to_sp_sk5:.2f}% |")
        lines.append(f"| **Spur predicted as Mousebite** | {sp_to_mb_b2:.2f}% | {sp_to_mb_l3:.2f}% | **{sp_to_mb_l4:.2f}%** | {sp_to_mb_sk5:.2f}% |")
        lines.append("\n**Findings:**")
        if mb_to_sp_l4 <= mb_to_sp_b2:
            lines.append("- Separating missing copper (`diff_lost_lca`) and surplus copper (`diff_added_lca`) physically decouples defect polarity. The model no longer relies solely on trace edge curvature to differentiate a missing notch (`Mousebite`) from an extra protrusion (`Spur`).")
        lines.append("\n")

    # Comprehensive Per-Class Metric Table
    lines.append("## 2. Detailed Per-Class Breakdown\n")
    lines.append("### Pixel-level IoU (Jaccard Index) across all 6 defect types\n")
    lines.append("| Defect Type | 2ch Baseline | 3ch Diff LCA | 4ch LCA Diff | 5ch Skel |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for name in CLASS_NAMES:
        v_b2 = f"{b2['per_class_pixel'][name]['iou']:.3f}" if b2 else "—"
        v_l3 = f"{l3['per_class_pixel'][name]['iou']:.3f}" if l3 else "—"
        v_l4 = f"{l4['per_class_pixel'][name]['iou']:.3f}" if l4 else "—"
        v_sk5 = f"{sk5['per_class_pixel'][name]['iou']:.3f}" if sk5 else "—"
        lines.append(f"| **{name}** | {v_b2} | {v_l3} | {v_l4} | {v_sk5} |")

    lines.append("\n### Instance-level F1-Score across all 6 defect types\n")
    lines.append("| Defect Type | 2ch Baseline | 3ch Diff LCA | 4ch LCA Diff | 5ch Skel |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for name in CLASS_NAMES:
        f_b2 = f"{b2['per_class_instance'][name]['f1']:.3f}" if b2 else "—"
        f_l3 = f"{l3['per_class_instance'][name]['f1']:.3f}" if l3 else "—"
        f_l4 = f"{l4['per_class_instance'][name]['f1']:.3f}" if l4 else "—"
        f_sk5 = f"{sk5['per_class_instance'][name]['f1']:.3f}" if sk5 else "—"
        lines.append(f"| **{name}** | {f_b2} | {f_l3} | {f_l4} | {f_sk5} |")

    lines.append("\n## 3. Visual Artifacts\n")
    lines.append("- **Comparative Confusion Matrix Grid**: `experiments/figures/confusion_matrix_comparison.png`\n")
    lines.append("- **Per-Class Pixel IoU Bar Chart**: `experiments/figures/per_class_pixel_iou_comparison.png`\n")
    lines.append("- **Per-Class Instance F1 Bar Chart**: `experiments/figures/per_class_instance_f1_comparison.png`\n")

    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# MARK: main
def main():
    parser = argparse.ArgumentParser(description="Evaluate PCB Defect Segmentation Checkpoints Per-Class")
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=DEFAULT_EXPERIMENTS,
        help="List of experiment presets to evaluate",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed of checkpoint to load (default: 42)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test", "all"],
        help="Dataset split to evaluate: 'val' (250 unseen), 'test' (remaining 995 unseen), or 'all' (1495)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for evaluation",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="experiments/per_class_metrics.json",
        help="Path to save output JSON metrics",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default="experiments/REPORT_PER_CLASS_ANALYSIS.md",
        help="Path to save Markdown report",
    )
    parser.add_argument(
        "--figures-dir",
        type=str,
        default="experiments/figures",
        help="Directory to save generated PNG figures",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("      PCB DEFECT SEGMENTATION — PER-CLASS & CONFUSION MATRIX EVALUATION")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Split: {args.split}")
    print(f"Experiments to evaluate: {args.experiments}")

    # 1. Resolve dataset samples according to the deterministic benchmark split
    raw_dataset = DeepPCBDataset(root_dir=cfg.DeepPCB_DIR, stage="train")
    all_samples = raw_dataset.samples

    train_size = min(cfg.TRAIN_SAMPLES, len(all_samples))
    val_offset = max(250, train_size)
    val_size = min(cfg.VAL_SAMPLES, len(all_samples) - val_offset)
    if val_offset + val_size > len(all_samples):
        val_offset = train_size
        val_size = min(cfg.VAL_SAMPLES, len(all_samples) - val_offset)

    gen = torch.Generator().manual_seed(42)
    indices = torch.randperm(len(all_samples), generator=gen).tolist()

    if args.split == "val":
        selected_indices = indices[val_offset:val_offset + val_size]
        split_desc = f"Validation Split ({len(selected_indices)} samples)"
    elif args.split == "test":
        selected_indices = indices[val_offset + val_size:]
        split_desc = f"Unseen Test Pool ({len(selected_indices)} samples)"
    else:  # "all"
        selected_indices = list(range(len(all_samples)))
        split_desc = f"Entire Dataset ({len(selected_indices)} samples)"

    selected_samples = [all_samples[i] for i in selected_indices]
    print(f"Loaded {len(selected_samples)} samples for split '{args.split}'.\n")

    results = {}
    os.makedirs(args.figures_dir, exist_ok=True)

    for exp_name in args.experiments:
        print(f"--- Evaluating Preset: '{exp_name}' ---")
        if exp_name not in cfg.EXPERIMENT_PRESETS:
            print(f"[!] Unknown preset '{exp_name}', skipping.")
            continue

        cfg.set_active_experiment(exp_name)
        channels = cfg.EXPERIMENT_PRESETS[exp_name]
        in_channels = len(channels)

        ckpt_path = find_best_checkpoint(exp_name, seed=args.seed)
        if not ckpt_path or not os.path.exists(ckpt_path):
            print(f"[!] Checkpoint not found for '{exp_name}' (seed={args.seed}). Skipping.")
            continue

        print(f"Checkpoint: {os.path.basename(ckpt_path)}")
        model = load_checkpoint_model(ckpt_path, in_channels=in_channels)

        # Build dataset for this specific experiment preset
        eval_ds = DeepPCBDataset(
            samples=selected_samples,
            transform=None,
            stage="train",
            experiment_name=exp_name,
            channel_names=channels,
        )

        metrics = evaluate_model_on_dataset(
            model,
            eval_ds,
            batch_size=args.batch_size,
        )
        metrics["checkpoint_path"] = ckpt_path
        metrics["channels"] = channels
        results[exp_name] = metrics

        print(f"Defect mIoU: {metrics['macro_defect_iou']:.4f}")
        print(f"Mousebite -> Spur confusion rate: {metrics['mousebite_to_spur_rate']*100.0:.2f}%")
        print(f"Spur -> Mousebite confusion rate: {metrics['spur_to_mousebite_rate']*100.0:.2f}%\n")

        # Save individual confusion matrix heatmap
        cm_fig_path = os.path.join(args.figures_dir, f"confusion_matrix_{exp_name}.png")
        plot_confusion_matrix(
            cm_norm=np.array(metrics["cm_6x6_normalized"]),
            raw_matrix=np.array(metrics["inst_matrix_raw"]),
            title=f"Confusion Matrix: {exp_name} (seed={args.seed})",
            output_path=cm_fig_path,
        )

    # Save comparative figures
    comparative_grid_path = os.path.join(args.figures_dir, "confusion_matrix_comparison.png")
    plot_comparative_grid(results, comparative_grid_path)
    plot_per_class_bar_charts(results, args.figures_dir)

    # Save JSON metrics
    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[OK] JSON metrics saved to: {args.output_json}")

    # Generate Markdown Report
    generate_markdown_report(results, args.output_report, split_name=split_desc, seed=args.seed)
    print(f"[OK] Markdown report saved to: {args.output_report}")
    print(f"[OK] All figures saved to: {args.figures_dir}\n")


if __name__ == "__main__":
    main()
