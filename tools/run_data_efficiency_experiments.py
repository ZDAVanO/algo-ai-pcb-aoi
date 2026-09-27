"""
Batch Runner for PCB Defect Segmentation: Data Efficiency (Few-Shot) Study.

Evaluates model performance on reduced training sets (e.g. 50 or 25 samples)
across 2-channel (baseline), 3-channel (Diff+LCA), and 4-channel (LCA Diff) architectures.
All metrics, checkpoints, and logs are isolated to prevent modifying full-dataset results.
"""

import os
import sys
import json
import time
import argparse
import subprocess
from pathlib import Path
import numpy as np


def run_single_experiment(
    exp_name: str,
    seed: int,
    train_samples: int,
    val_samples: int,
    epochs: int | None,
    output_metrics_file: str,
    checkpoints_dir: str,
    logs_dir: str,
    log_file_path: str,
    lr_patience: int = 30,
    early_stop_patience: int = 60,
) -> dict:
    """Runs a single training run via src/train.py and captures output and metrics."""
    os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_metrics_file), exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    cmd = [
        sys.executable,
        "src/train.py",
        "--experiment", exp_name,
        "--seed", str(seed),
        "--train-samples", str(train_samples),
        "--val-samples", str(val_samples),
        "--metrics-file", output_metrics_file,
        "--checkpoints-dir", checkpoints_dir,
        "--logs-dir", logs_dir,
        "--log-file", log_file_path,
        "--lr-patience", str(lr_patience),
        "--early-stop-patience", str(early_stop_patience),
    ]
    if epochs is not None:
        cmd.extend(["--epochs", str(epochs)])

    run_env = os.environ.copy()
    run_env["PCB_ACTIVE_EXPERIMENT"] = exp_name
    # Ensure src is on PYTHONPATH
    project_root = Path(__file__).resolve().parent.parent
    src_dir = str(project_root / "src")
    existing_pythonpath = run_env.get("PYTHONPATH", "")
    run_env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else src_dir

    start_time = time.time()

    # Direct console execution preserves TTY attributes, enabling smooth in-place \r progress bar
    proc = subprocess.run(cmd, env=run_env)

    elapsed_sec = time.time() - start_time
    elapsed_min = elapsed_sec / 60.0
    status = "OK" if proc.returncode == 0 else f"FAILED (code {proc.returncode})"

    # Read the latest metric record from output_metrics_file
    metric_record = {}
    if os.path.exists(output_metrics_file):
        try:
            with open(output_metrics_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list) and len(data) > 0:
                    metric_record = data[-1]
        except Exception as e:
            print(f"Warning: Could not parse {output_metrics_file}: {e}")

    return {
        "experiment": exp_name,
        "seed": seed,
        "train_samples": train_samples,
        "val_samples": val_samples,
        "status": status,
        "duration_min": elapsed_min,
        "val_iou": metric_record.get("final_val_iou", None),
        "val_defect_recall": metric_record.get("final_defect_recall", None),
        "val_defect_precision": metric_record.get("final_defect_precision", None),
        "val_defect_f1": metric_record.get("final_defect_f1", None),
        "val_class_recall": metric_record.get("final_class_recall", None),
        "val_class_precision": metric_record.get("final_class_precision", None),
        "val_class_f1": metric_record.get("final_class_f1", None),
        "epochs_completed": metric_record.get("epochs_completed", None),
    }


def compute_statistics(records: list[dict]) -> dict:
    """Computes mean and std for runs of each experiment."""
    grouped = {}
    for r in records:
        if r["status"] != "OK":
            continue
        exp = r["experiment"]
        if exp not in grouped:
            grouped[exp] = {
                "val_iou": [],
                "val_defect_recall": [],
                "val_defect_precision": [],
                "val_defect_f1": [],
                "val_class_recall": [],
                "val_class_precision": [],
                "val_class_f1": [],
                "duration_min": [],
                "epochs_completed": [],
            }
        for k in grouped[exp].keys():
            v = r.get(k)
            if v is not None:
                grouped[exp][k].append(v)

    stats = {}
    for exp, vals in grouped.items():
        stats[exp] = {
            "n_runs": len(vals["val_iou"]),
            "val_iou_mean": float(np.mean(vals["val_iou"])) if vals["val_iou"] else None,
            "val_iou_std": float(np.std(vals["val_iou"])) if vals["val_iou"] else None,
            "defect_recall_mean": float(np.mean(vals["val_defect_recall"])) if vals["val_defect_recall"] else None,
            "defect_recall_std": float(np.std(vals["val_defect_recall"])) if vals["val_defect_recall"] else None,
            "defect_precision_mean": float(np.mean(vals["val_defect_precision"])) if vals["val_defect_precision"] else None,
            "defect_precision_std": float(np.std(vals["val_defect_precision"])) if vals["val_defect_precision"] else None,
            "defect_f1_mean": float(np.mean(vals["val_defect_f1"])) if vals["val_defect_f1"] else None,
            "defect_f1_std": float(np.std(vals["val_defect_f1"])) if vals["val_defect_f1"] else None,
            "class_recall_mean": float(np.mean(vals["val_class_recall"])) if vals["val_class_recall"] else None,
            "class_precision_mean": float(np.mean(vals["val_class_precision"])) if vals["val_class_precision"] else None,
            "class_f1_mean": float(np.mean(vals["val_class_f1"])) if vals["val_class_f1"] else None,
            "class_f1_std": float(np.std(vals["val_class_f1"])) if vals["val_class_f1"] else None,
            "duration_mean_min": float(np.mean(vals["duration_min"])) if vals["duration_min"] else None,
            "epochs_mean": float(np.mean(vals["epochs_completed"])) if vals["epochs_completed"] else None,
        }
    return stats


def generate_markdown_report(records: list[dict], stats: dict, train_samples: int, val_samples: int, report_path: str):
    """Generates an organized Markdown report comparing all configurations."""
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Data Efficiency (Few-Shot) Experiment Report\n\n")
        f.write(f"- **Training Samples (`TRAIN_SAMPLES`)**: {train_samples}\n")
        f.write(f"- **Validation Benchmark Samples (`VAL_SAMPLES`)**: {val_samples}\n")
        f.write(f"- **Generated on**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## 1. Summary Comparison (Mean ± Std Across Seeds)\n\n")
        f.write("| Experiment Preset | Channels | Runs | Val IoU | Defect F1 (Det) | Class F1 (Cls) | Defect Recall | Defect Precision | Avg Time |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")

        channel_map = {
            "exp_2ch_baseline": 2,
            "exp_3ch_diff_lca": 3,
            "exp_4ch_lca_diff": 4,
            "exp_3ch_lca": 3,
            "exp_5ch_skel": 5,
        }

        for exp, s in stats.items():
            ch = channel_map.get(exp, "?")
            iou_str = f"{s['val_iou_mean']:.4f} ± {s['val_iou_std']:.4f}" if s['val_iou_mean'] else "N/A"
            rec_str = f"{s['defect_recall_mean']*100:.1f}% ± {s['defect_recall_std']*100:.1f}%" if s['defect_recall_mean'] else "N/A"
            prec_str = f"{s['defect_precision_mean']*100:.1f}% ± {s['defect_precision_std']*100:.1f}%" if s['defect_precision_mean'] else "N/A"
            f1_str = f"{s['defect_f1_mean']:.4f} ± {s['defect_f1_std']:.4f}" if s['defect_f1_mean'] else "N/A"
            cls_f1_str = f"{s['class_f1_mean']:.4f} ± {s['class_f1_std']:.4f}" if s['class_f1_mean'] else "N/A"
            dur_str = f"{s['duration_mean_min']:.1f} min" if s['duration_mean_min'] else "N/A"
            f.write(f"| `{exp}` | {ch} | {s['n_runs']} | **{iou_str}** | **{f1_str}** | **{cls_f1_str}** | {rec_str} | {prec_str} | {dur_str} |\n")

        f.write("\n## 2. Detailed Per-Run Results\n\n")
        f.write("| Experiment | Seed | Status | Epochs | Val IoU | Det F1 | Cls F1 | Recall | Precision | Time (min) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for r in records:
            iou_val = f"{r['val_iou']:.4f}" if r['val_iou'] is not None else "-"
            rec_val = f"{r['val_defect_recall']*100:.1f}%" if r['val_defect_recall'] is not None else "-"
            prec_val = f"{r['val_defect_precision']*100:.1f}%" if r['val_defect_precision'] is not None else "-"
            f1_val = f"{r['val_defect_f1']:.4f}" if r['val_defect_f1'] is not None else "-"
            cls_f1_val = f"{r['val_class_f1']:.4f}" if r.get('val_class_f1') is not None else "-"
            ep_val = str(r['epochs_completed']) if r['epochs_completed'] is not None else "-"
            f.write(f"| `{r['experiment']}` | {r['seed']} | {r['status']} | {ep_val} | {iou_val} | {f1_val} | {cls_f1_val} | {rec_val} | {prec_val} | {r['duration_min']:.2f} |\n")

    print(f"\n[OK] Markdown report saved to: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Run Data Efficiency / Few-Shot PCB Experiments")
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["exp_2ch_baseline", "exp_3ch_diff_lca", "exp_4ch_lca_diff"],
        help="List of experiment presets to evaluate (default: 2ch, 3ch with LCA, 4ch with LCA)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 100, 777, 2026],
        help="List of random seeds (default: 42 100 777 2026 -> 4 runs per experiment)",
    )
    parser.add_argument(
        "--train-samples", "-ts",
        type=int,
        default=50,
        help="Number of training samples (e.g. 50 or 25, default: 50)",
    )
    parser.add_argument(
        "--val-samples", "-vs",
        type=int,
        default=250,
        help="Number of validation benchmark samples (default: 250)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override max training epochs (default: uses config.MAX_EPOCHS)",
    )
    parser.add_argument(
        "--lr-patience",
        type=int,
        default=30,
        help="Patience epochs for ReduceLROnPlateau scheduler (default: 30)",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=60,
        help="Patience epochs for EarlyStopping (default: 60)",
    )
    args = parser.parse_args()

    total_runs = len(args.experiments) * len(args.seeds)
    base_out_dir = Path("experiments") / "data_efficiency" / f"ts{args.train_samples}"
    logs_dir = base_out_dir / "logs"
    checkpoints_base = Path("checkpoints") / "data_efficiency" / f"ts{args.train_samples}"
    tb_logs_base = Path("lightning_logs") / "data_efficiency" / f"ts{args.train_samples}"

    print("="*75)
    print(f"      STARTING DATA EFFICIENCY STUDY (TRAIN_SAMPLES = {args.train_samples})")
    print(f"      Total Runs: {total_runs} ({len(args.experiments)} experiments x {len(args.seeds)} seeds)")
    print(f"      Experiments: {args.experiments}")
    print(f"      Seeds: {args.seeds}")
    print(f"      LR Patience: {args.lr_patience} epochs | EarlyStop Patience: {args.early_stop_patience} epochs")
    print(f"      Results Directory: {base_out_dir}")
    print("="*75)

    all_records = []
    run_idx = 0
    start_all = time.time()

    try:
        for exp in args.experiments:
            exp_metrics_file = str(base_out_dir / f"metrics_ts{args.train_samples}_{exp}.json")
            for seed in args.seeds:
                run_idx += 1
                run_log_file = str(logs_dir / f"run_ts{args.train_samples}_{exp}_seed{seed}.log")
                print(f"\n[{run_idx}/{total_runs}] >>> RUNNING {exp} | seed={seed} | samples={args.train_samples} <<<")

                record = run_single_experiment(
                    exp_name=exp,
                    seed=seed,
                    train_samples=args.train_samples,
                    val_samples=args.val_samples,
                    epochs=args.epochs,
                    output_metrics_file=exp_metrics_file,
                    checkpoints_dir=str(checkpoints_base),
                    logs_dir=str(tb_logs_base),
                    log_file_path=run_log_file,
                    lr_patience=args.lr_patience,
                    early_stop_patience=args.early_stop_patience,
                )
                all_records.append(record)

                if record["status"] == "OK":
                    cls_f1_disp = f", Class F1: {record['val_class_f1']:.4f}" if record.get('val_class_f1') is not None else ""
                    print(
                        f"[OK] {exp} (seed={seed}) done in {record['duration_min']:.2f} min. "
                        f"Val IoU: {record['val_iou']:.4f}, Defect F1: {record['val_defect_f1']:.4f}{cls_f1_disp}"
                    )
                else:
                    print(f"[ERROR] {exp} (seed={seed}) finished with status: {record['status']}")

    except KeyboardInterrupt:
        print("\n[!] Batch execution interrupted by user (Ctrl+C). Generating partial report...")

    summary_json_path = str(base_out_dir / f"summary_ts{args.train_samples}.json")
    
    # Load existing records if summary file already exists to prevent data loss on partial runs
    merged_record_map = {}
    if os.path.exists(summary_json_path):
        try:
            with open(summary_json_path, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
                for r in existing_data.get("records", []):
                    merged_record_map[(r["experiment"], r["seed"])] = r
        except Exception as e:
            print(f"[!] Warning: Could not read existing summary file: {e}")
            
    # Update with new records from this execution
    for r in all_records:
        merged_record_map[(r["experiment"], r["seed"])] = r
        
    combined_records = list(merged_record_map.values())

    # Calculate statistics and save artifacts
    stats = compute_statistics(combined_records)

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": stats, "records": combined_records}, f, indent=4)
    print(f"\n[OK] Summary JSON saved to: {summary_json_path}")

    report_md_path = str(base_out_dir / f"report_ts{args.train_samples}.md")
    generate_markdown_report(combined_records, stats, args.train_samples, args.val_samples, report_md_path)

    total_time_min = (time.time() - start_all) / 60.0
    print("\n" + "="*92)
    print(f"            DATA EFFICIENCY EXECUTION SUMMARY (ts={args.train_samples})")
    print("="*92)
    print(f"{'Experiment':<20} | {'Seed':<6} | {'Status':<7} | {'Val IoU':<8} | {'Det F1':<7} | {'Cls F1':<7} | {'Recall':<7} | {'Time'}")
    print("-"*92)
    for r in all_records:
        iou_s = f"{r['val_iou']:.4f}" if r['val_iou'] is not None else "-"
        rec_s = f"{r['val_defect_recall']*100:.1f}%" if r['val_defect_recall'] is not None else "-"
        det_f1_s = f"{r['val_defect_f1']:.4f}" if r['val_defect_f1'] is not None else "-"
        cls_f1_s = f"{r['val_class_f1']:.4f}" if r.get('val_class_f1') is not None else "-"
        print(f"{r['experiment']:<20} | {r['seed']:<6} | {r['status']:<7} | {iou_s:<8} | {det_f1_s:<7} | {cls_f1_s:<7} | {rec_s:<7} | {r['duration_min']:.1f}m")
    print("="*92)
    print(f"Total time: {total_time_min:.2f} minutes ({total_time_min / 60.0:.2f} hours).\n")


if __name__ == "__main__":
    main()
