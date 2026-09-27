# Data Efficiency (Few-Shot) Experiment Report

- **Training Samples (`TRAIN_SAMPLES`)**: 50
- **Validation Benchmark Samples (`VAL_SAMPLES`)**: 250
- **Generated on**: 2026-09-26 23:35:40

## 1. Summary Comparison (Mean ± Std Across Seeds)

| Experiment Preset | Channels | Runs | Val IoU | Defect F1 (Det) | Class F1 (Cls) | Defect Recall | Defect Precision | Avg Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_2ch_baseline` | 2 | 4 | **0.8123 ± 0.0136** | **0.9226 ± 0.0141** | **N/A** | 95.1% ± 0.5% | 89.6% ± 2.7% | 59.2 min |
| `exp_3ch_diff_lca` | 3 | 4 | **0.7716 ± 0.0395** | **0.8628 ± 0.0522** | **N/A** | 86.1% ± 9.5% | 87.1% ± 3.1% | 66.2 min |
| `exp_4ch_lca_diff` | 4 | 4 | **0.7680 ± 0.0310** | **0.8695 ± 0.0357** | **0.7936 ± 0.0746** | 87.3% ± 8.4% | 87.2% ± 2.3% | 67.4 min |

## 2. Detailed Per-Run Results

| Experiment | Seed | Status | Epochs | Val IoU | Det F1 | Cls F1 | Recall | Precision | Time (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_2ch_baseline` | 42 | OK | 300 | 0.7907 | 0.9063 | - | 94.5% | 87.1% | 58.97 |
| `exp_2ch_baseline` | 100 | OK | 300 | 0.8270 | 0.9235 | - | 95.9% | 89.1% | 61.27 |
| `exp_2ch_baseline` | 777 | OK | 300 | 0.8121 | 0.9446 | - | 94.9% | 94.0% | 57.35 |
| `exp_2ch_baseline` | 2026 | OK | 300 | 0.8196 | 0.9161 | - | 95.2% | 88.3% | 59.12 |
| `exp_3ch_diff_lca` | 42 | OK | 300 | 0.7804 | 0.9154 | - | 94.7% | 88.6% | 67.68 |
| `exp_3ch_diff_lca` | 100 | OK | 300 | 0.7378 | 0.8121 | - | 80.6% | 81.9% | 65.63 |
| `exp_3ch_diff_lca` | 777 | OK | 300 | 0.8325 | 0.9146 | - | 95.6% | 87.6% | 66.09 |
| `exp_3ch_diff_lca` | 2026 | OK | 300 | 0.7356 | 0.8091 | - | 73.4% | 90.2% | 65.20 |
| `exp_4ch_lca_diff` | 42 | OK | 300 | 0.7464 | 0.8370 | - | 77.3% | 91.2% | 70.10 |
| `exp_4ch_lca_diff` | 100 | OK | 300 | 0.7952 | 0.9094 | - | 96.0% | 86.4% | 66.93 |
| `exp_4ch_lca_diff` | 777 | OK | 299 | 0.7290 | 0.8310 | 0.7190 | 80.6% | 86.0% | 67.00 |
| `exp_4ch_lca_diff` | 2026 | OK | 300 | 0.8013 | 0.9006 | 0.8682 | 95.4% | 85.3% | 65.69 |
