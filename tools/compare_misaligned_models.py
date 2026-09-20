"""
Comparative Evaluation Tool: 2-Channel Baseline vs 4-Channel LCA under Misalignment.

Evaluates 500 unseen DeepPCB test samples across three conditions:
  1. Aligned (0 px) - Canonical ideal template alignment
  2. Conveyor Micro-Shift (2.0 px, 0.3 deg) - Nominal manufacturing conveyor disturbance
  3. Stress-Test Jitter (4.0 px, 0.8 deg) - Severe out-of-distribution mechanical shift

Computes:
  - Overall Mean IoU (all 7 classes)
  - Defect-Only Mean IoU (classes 1-6)
  - Per-class IoU breakdown (Open, Short, Mousebite, Spur, Copper, Pinhole)
  - Instance-level Defect Recall, Precision, F1 (and edge false alarm analysis)
"""

import os
import sys
import glob
import json
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torchmetrics
from tqdm import tqdm

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import config as cfg
from model_setup import create_unet_model
from datasets import DeepPCBDataset
from image_processing.input_builder import prepare_multichannel_input
from image_processing.misalignment_utils import apply_misalignment
from metrics import evaluate_single_mask

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = [
    "Open",
    "Short",
    "Mouse bite",
    "Spur",
    "Copper",
    "Pin-hole",
]


def load_model(ckpt_path: str, in_channels: int):
    """Loads UNet model weights from PyTorch Lightning checkpoint."""
    model = create_unet_model(in_channels=in_channels, encoder_name="resnet18")
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    state_dict = {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def prepare_sample_worker(task: tuple):
    """Worker function to prepare input tensor and ground-truth mask."""
    sample, channel_names, dx, dy, angle_deg, lca_search_range = task

    test_img = cv2.imread(sample["test_path"], cv2.IMREAD_GRAYSCALE)
    ref_img = cv2.imread(sample["temp_path"], cv2.IMREAD_GRAYSCALE)

    if sample.get("mask_path") and os.path.exists(sample["mask_path"]):
        mask_img = cv2.imread(sample["mask_path"], cv2.IMREAD_GRAYSCALE)
        mask_img = cv2.resize(mask_img, cfg.IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)
    else:
        mask_img = np.zeros(cfg.IMAGE_SIZE, dtype=np.uint8)

    test_img = cv2.resize(test_img, cfg.IMAGE_SIZE)
    ref_img = cv2.resize(ref_img, cfg.IMAGE_SIZE)

    if dx != 0.0 or dy != 0.0 or angle_deg != 0.0:
        test_img, mask_img = apply_misalignment(
            test_img,
            mask=mask_img,
            dx=dx,
            dy=dy,
            angle_deg=angle_deg,
            img_interpolation=cv2.INTER_NEAREST,
        )

    combined_np = prepare_multichannel_input(
        test_img,
        ref_img,
        size=cfg.IMAGE_SIZE,
        channel_names=channel_names,
        lca_search_range=lca_search_range,
    )
    return combined_np, mask_img


def evaluate_model_on_condition(
    model,
    samples: list[dict],
    channel_names: list[str],
    dx: float,
    dy: float,
    angle_deg: float,
    desc: str = "",
    batch_size: int = 16,
    num_threads: int = 8,
):
    """Evaluates a model over a list of samples under a specific geometric perturbation."""
    tasks = [(s, channel_names, dx, dy, angle_deg, 2) for s in samples]

    # Metrics
    metric_all = torchmetrics.JaccardIndex(task="multiclass", num_classes=7).to(DEVICE)
    metric_per_class = torchmetrics.JaccardIndex(task="multiclass", num_classes=7, average="none").to(DEVICE)

    tp_total = 0
    fn_total = 0
    fp_total = 0
    tp_cls = {c: 0 for c in range(1, 7)}
    gt_cls = {c: 0 for c in range(1, 7)}

    # Batch processing with ThreadPoolExecutor
    n_batches = (len(tasks) + batch_size - 1) // batch_size
    with ThreadPoolExecutor(max_workers=min(num_threads, os.cpu_count() or 4)) as executor:
        for b in tqdm(range(n_batches), desc=desc, leave=False):
            b_tasks = tasks[b * batch_size : (b + 1) * batch_size]
            results = list(executor.map(prepare_sample_worker, b_tasks))

            imgs = [r[0] for r in results]
            masks = [r[1] for r in results]

            inp_tensor = torch.from_numpy(np.stack(imgs, axis=0)).float().permute(0, 3, 1, 2).to(DEVICE)
            mask_tensor = torch.from_numpy(np.stack(masks, axis=0)).long().to(DEVICE)

            with torch.no_grad():
                logits = model(inp_tensor)
                preds = torch.argmax(logits, dim=1)

            metric_all.update(preds, mask_tensor)
            metric_per_class.update(preds, mask_tensor)

            # Component level metrics
            preds_np = preds.cpu().numpy()
            masks_np = mask_tensor.cpu().numpy()
            for p, m in zip(preds_np, masks_np):
                eval_res = evaluate_single_mask(p, m, min_area=5, overlap_ratio=0.1)
                tp_total += eval_res["tp_gt"]
                fn_total += eval_res["fn"]
                fp_total += eval_res["fp"]
                for c in range(1, 7):
                    tp_cls[c] += eval_res["tp_gt_cls"][c]
                    gt_cls[c] += eval_res["total_gt_cls"][c]

    # Compute aggregate scores
    miou_all = float(metric_all.compute().item())
    per_class_scores = metric_per_class.compute().cpu().numpy()
    
    # Class 0 is background, classes 1-6 are defects
    defect_ious = [float(per_class_scores[c]) for c in range(1, 7)]
    miou_defects = float(np.mean(defect_ious))

    precision = float(tp_total / (tp_total + fp_total)) if (tp_total + fp_total) > 0 else 0.0
    recall = float(tp_total / (tp_total + fn_total)) if (tp_total + fn_total) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    per_class_dict = {}
    for i, name in enumerate(CLASS_NAMES):
        c_id = i + 1
        c_rec = float(tp_cls[c_id] / gt_cls[c_id]) if gt_cls[c_id] > 0 else 0.0
        per_class_dict[name] = {
            "iou": round(float(per_class_scores[c_id]), 4),
            "instance_recall": round(c_rec, 4),
            "total_instances": gt_cls[c_id],
        }

    return {
        "miou_all": round(miou_all, 4),
        "miou_defects": round(miou_defects, 4),
        "background_iou": round(float(per_class_scores[0]), 4),
        "instance_recall": round(recall, 4),
        "instance_precision": round(precision, 4),
        "instance_f1": round(f1, 4),
        "total_false_alarms": fp_total,
        "per_class": per_class_dict,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare 2ch baseline vs 4ch LCA on unseen test set.")
    parser.add_argument("--test_samples", type=int, default=500, help="Number of unseen test samples")
    parser.add_argument("--batch_size", type=int, default=16, help="Inference batch size")
    parser.add_argument("--threads", type=int, default=8, help="Threads for input preparation")
    args = parser.parse_args()

    print("=" * 80)
    print(f"[*] MISALIGNMENT BENCHMARK: 2ch Baseline vs 4ch LCA on {args.test_samples} Unseen Test Samples")
    print("=" * 80)

    # 1. Discover samples
    full_ds = DeepPCBDataset(root_dir=cfg.DeepPCB_DIR, stage="train")
    all_samples = full_ds.samples

    # Use seed=42 split to strictly isolate test set
    import random
    rng = random.Random(42)
    shuffled = list(all_samples)
    rng.shuffle(shuffled)

    # Train was 0:250, Val was 250:350. Unseen test is 350 onwards.
    test_samples = shuffled[350 : 350 + args.test_samples]
    print(f"Test split: {len(test_samples)} samples (indices 350 to {350 + len(test_samples)}).")

    # 2. Locate checkpoints
    ckpt_2ch = sorted(glob.glob("checkpoints/misaligned/exp_2ch_baseline/*.ckpt"))[-1]
    ckpt_4ch = sorted(glob.glob("checkpoints/misaligned/exp_4ch_lca_diff/*.ckpt"))[-1]

    print(f"Loading 2ch model: {os.path.basename(ckpt_2ch)}")
    model_2ch = load_model(ckpt_2ch, in_channels=2)

    print(f"Loading 4ch model: {os.path.basename(ckpt_4ch)}")
    model_4ch = load_model(ckpt_4ch, in_channels=4)

    # 3. Define Evaluation Conditions
    conditions = [
        {
            "name": "Aligned (0 px)",
            "dx": 0.0,
            "dy": 0.0,
            "angle": 0.0,
            "desc": "Perfect golden alignment",
        },
        {
            "name": "Conveyor Misalignment (2.0 px, 0.3 deg)",
            "dx": 2.0,
            "dy": 1.0,
            "angle": 0.3,
            "desc": "Nominal factory conveyor jitter (in-distribution)",
        },
        {
            "name": "Stress-Test Jitter (4.0 px, 0.8 deg)",
            "dx": 4.0,
            "dy": -2.5,
            "angle": 0.8,
            "desc": "Severe mechanical disturbance (out-of-distribution)",
        },
    ]

    results = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "test_samples": len(test_samples),
            "ckpt_2ch": os.path.basename(ckpt_2ch),
            "ckpt_4ch": os.path.basename(ckpt_4ch),
        },
        "experiments": {
            "2ch_baseline": {},
            "4ch_lca_diff": {},
        },
    }

    # Evaluate 2ch Baseline
    print("\n" + "-" * 60)
    print("[1/2] Evaluating 2-Channel Baseline...")
    for cond in conditions:
        print(f"  -> Scenario: {cond['name']} ...")
        t0 = time.time()
        res = evaluate_model_on_condition(
            model=model_2ch,
            samples=test_samples,
            channel_names=["test", "ref"],
            dx=cond["dx"],
            dy=cond["dy"],
            angle_deg=cond["angle"],
            desc=f"2ch [{cond['name']}]",
            batch_size=args.batch_size,
            num_threads=args.threads,
        )
        dt = time.time() - t0
        res["eval_time_sec"] = round(dt, 2)
        results["experiments"]["2ch_baseline"][cond["name"]] = res
        print(f"     mIoU (All): {res['miou_all']:.4f} | Defect mIoU: {res['miou_defects']:.4f} | F1: {res['instance_f1']:.4f} | False Alarms: {res['total_false_alarms']} ({dt:.1f}s)")

    # Evaluate 4ch LCA Diff
    print("\n" + "-" * 60)
    print("[2/2] Evaluating 4-Channel LCA Difference...")
    for cond in conditions:
        print(f"  -> Scenario: {cond['name']} ...")
        t0 = time.time()
        res = evaluate_model_on_condition(
            model=model_4ch,
            samples=test_samples,
            channel_names=["test", "ref", "diff_lost_lca", "diff_added_lca"],
            dx=cond["dx"],
            dy=cond["dy"],
            angle_deg=cond["angle"],
            desc=f"4ch [{cond['name']}]",
            batch_size=args.batch_size,
            num_threads=args.threads,
        )
        dt = time.time() - t0
        res["eval_time_sec"] = round(dt, 2)
        results["experiments"]["4ch_lca_diff"][cond["name"]] = res
        print(f"     mIoU (All): {res['miou_all']:.4f} | Defect mIoU: {res['miou_defects']:.4f} | F1: {res['instance_f1']:.4f} | False Alarms: {res['total_false_alarms']} ({dt:.1f}s)")

    # Save results to JSON
    os.makedirs("experiments", exist_ok=True)
    out_json = os.path.join("experiments", "misalignment_comparison_500_samples.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 80)
    print(f"[OK] Full comparative evaluation saved to: {out_json}")
    print("=" * 80)


if __name__ == "__main__":
    main()
