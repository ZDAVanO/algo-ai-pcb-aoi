"""
Batch Experiment Runner for Ablation Study.
Runs multiple experiment presets and seeds sequentially without manual intervention.
"""
import subprocess
import sys
import argparse
import time

def run_experiments(experiments: list[str], seeds: list[int]):
    total = len(experiments) * len(seeds)
    count = 0
    start_total = time.time()

    print(f"=== Starting Batch Execution: {total} runs ({len(experiments)} experiments x {len(seeds)} seeds) ===")
    
    for exp in experiments:
        for seed in seeds:
            count += 1
            print(f"\n[{count}/{total}] >>> RUNNING: experiment='{exp}', seed={seed} <<<")
            cmd = [
                sys.executable,
                "src/train.py",
                "--experiment", exp,
                "--seed", str(seed)
            ]
            run_start = time.time()
            res = subprocess.run(cmd)
            elapsed = time.time() - run_start
            if res.returncode == 0:
                print(f"[OK] Completed '{exp}' (seed={seed}) in {elapsed / 60.0:.2f} min.")
            else:
                print(f"[ERROR] Failed '{exp}' (seed={seed}) with returncode {res.returncode}.")

    total_min = (time.time() - start_total) / 60.0
    print(f"\n=== All experiments completed in {total_min:.2f} minutes. ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch Runner for PCB Ablation Experiments")
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["exp_2ch_baseline", "exp_3ch_diff", "exp_4ch_lca_diff", "exp_5ch_edges"],
        help="List of experiment names to run",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42],
        help="List of random seeds to run (e.g. 42 123 777)",
    )
    args = parser.parse_args()
    run_experiments(args.experiments, args.seeds)
