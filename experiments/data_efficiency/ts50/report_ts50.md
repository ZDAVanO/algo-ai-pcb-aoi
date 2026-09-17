# Data Efficiency (Few-Shot) Experiment Report

- **Training Samples (`TRAIN_SAMPLES`)**: 50
- **Validation Benchmark Samples (`VAL_SAMPLES`)**: 250
- **Generated on**: 2026-09-18 00:39:59

## 1. Summary Comparison (Mean ± Std Across Seeds)

| Experiment Preset | Channels | Runs | Val IoU | Defect Recall | Defect Precision | Defect F1 | Avg Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_2ch_baseline` | 2 | 4 | **0.8123 ± 0.0136** | 95.1% ± 0.5% | 89.6% ± 2.7% | **0.9226 ± 0.0141** | 59.2 min |
| `exp_3ch_diff_lca` | 3 | 4 | **0.7716 ± 0.0395** | 86.1% ± 9.5% | 87.1% ± 3.1% | **0.8628 ± 0.0522** | 66.2 min |
| `exp_4ch_lca_diff` | 4 | 2 | **0.7708 ± 0.0244** | 86.7% ± 9.3% | 88.8% ± 2.4% | **0.8732 ± 0.0362** | 68.5 min |

## 2. Detailed Per-Run Results

| Experiment | Seed | Status | Epochs | Val IoU | Recall | Precision | F1 Score | Time (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_2ch_baseline` | 42 | OK | 300 | 0.7907 | 94.5% | 87.1% | 0.9063 | 58.97 |
| `exp_2ch_baseline` | 100 | OK | 300 | 0.8270 | 95.9% | 89.1% | 0.9235 | 61.27 |
| `exp_2ch_baseline` | 777 | OK | 300 | 0.8121 | 94.9% | 94.0% | 0.9446 | 57.35 |
| `exp_2ch_baseline` | 2026 | OK | 300 | 0.8196 | 95.2% | 88.3% | 0.9161 | 59.12 |
| `exp_3ch_diff_lca` | 42 | OK | 300 | 0.7804 | 94.7% | 88.6% | 0.9154 | 67.68 |
| `exp_3ch_diff_lca` | 100 | OK | 300 | 0.7378 | 80.6% | 81.9% | 0.8121 | 65.63 |
| `exp_3ch_diff_lca` | 777 | OK | 300 | 0.8325 | 95.6% | 87.6% | 0.9146 | 66.09 |
| `exp_3ch_diff_lca` | 2026 | OK | 300 | 0.7356 | 73.4% | 90.2% | 0.8091 | 65.20 |
| `exp_4ch_lca_diff` | 42 | OK | 300 | 0.7464 | 77.3% | 91.2% | 0.8370 | 70.10 |
| `exp_4ch_lca_diff` | 100 | OK | 300 | 0.7952 | 96.0% | 86.4% | 0.9094 | 66.93 |
