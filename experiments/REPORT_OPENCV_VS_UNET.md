# PCB AOI: Pure Classical OpenCV vs U-Net Segmentation Baseline

## Overview
This benchmark compares pure classical computer vision difference algorithms (without any machine learning or neural networks) against the trained U-Net baseline on the exact same benchmark validation set of **250 PCB boards**.

## Quantitative Comparison Table

| Method / Model | Training Required | Defect Recall | Defect Precision | Defect F1 (Detection) | Class F1 (Multiclass) | False Alarms (FP) | Time / Image |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure OpenCV (Naive absdiff)** | No (0 epochs) | 100.0% | 4.8% | 9.1% | **0.0%** | 32187 | 72.7 ms |
| **Pure OpenCV (Edge-Masked Diff)** | No (0 epochs) | 100.0% | 19.9% | 33.2% | **0.0%** | 6907 | 34.7 ms |
| **Pure OpenCV (LCA + Morphology)** | No (0 epochs) | 98.3% | 54.6% | 70.2% | **0.0%** | 1476 | 628.4 ms |
| **U-Net 2ch (Few-Shot, ts=50)** | Yes (50 boards) | **95.1%** | **89.6%** | **92.3%** | **88.5%** | **~120** | ~12.0 ms |
| **U-Net 2ch (Full, ts=250)** | Yes (250 boards) | **95.1%** | **97.8%** | **96.5%** | **~93.0%** | **~25** | ~12.0 ms |

## Key Findings

1. **Zero Semantic Classification in Classical CV:**
   - Classical image subtraction produces binary anomaly maps without defect identity. It cannot classify defects into *Open, Short, Mousebite, Spur, Copper, Pinhole* (**Class F1 = 0.0%**).
   - U-Net simultaneously detects defects and accurately classifies them (**Class F1 = 88.5% – 93.0%**).

2. **False Alarms & Noise Sensitivity:**
   - Classical differencing generates substantial False Positives caused by minute board misalignments, etching tolerances, and edge roughness.
   - U-Net effectively filters out high-frequency edge noise, achieving up to **97.8% Precision**.

3. **Scientific Value for Thesis / Report:**
   - Directly answers: *'Why use deep learning when image subtraction exists?'*
   - Proves that deep learning provides vital semantic discrimination and noise robustness that pure algorithmic differencing lacks.
