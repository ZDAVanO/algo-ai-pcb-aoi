# Comparative Benchmark: 2-Channel Baseline vs 4-Channel LCA under Misalignment

**Evaluation Dataset:** 500 strictly unseen DeepPCB test samples (indices 350–850).  
**Model Architecture:** U-Net (ResNet-18 backbone), trained for 100 epochs with stochastic misalignment augmentation ($\pm 2.5$ px, $\pm 0.5^\circ$).  
**Evaluated Models:**
- **2ch Baseline:** `misaligned-exp_2ch_baseline_seed=42-shift=2.5px-epoch=99`
- **4ch LCA Diff:** `misaligned-exp_4ch_lca_diff_seed=42-shift=2.5px-epoch=94`

---

## 1. Executive Summary & Comprehensive Comparison

| Operational Scenario | Metric | 2-Channel Baseline | 4-Channel LCA Diff | Tradeoff / Root Cause Analysis |
| :--- | :--- | :---: | :---: | :--- |
| **Scenario 1: Aligned**<br>($\Delta = 0\text{ px}, \theta = 0^\circ$) | **Defect mIoU**<br>Instance Recall<br>Instance Precision<br>False Alarms<br>Eval Time (500 samples) | 0.8319<br>**95.14%**<br>96.62%<br>115<br>**77.6 s** | **0.8563** (+2.4%)<br>94.39% (-0.7%)<br>**97.49%**<br>**84** (-27.0%)<br>249.2 s (3.2x slower) | **Marginal / Latency Penalty**<br>Slightly higher mIoU on Open/Short, but 3.2x slower inference due to CPU LCA overhead. |
| **Scenario 2: Conveyor Shift**<br>($\Delta = 2.0\text{ px}, \theta = 0.3^\circ$) | **Defect mIoU**<br>**Instance Recall**<br>Instance Precision<br>False Alarms<br>Eval Time | **0.8051**<br>**94.62%**<br>95.12%<br>168<br>**76.1 s** | 0.7894 (-1.6%)<br>91.90% (-2.7%)<br>**96.10%**<br>**129** (-23.2%)<br>227.7 s (3.0x slower) | ⚠️ **2ch Wins on Accuracy & Recall**<br>2ch has higher mIoU and detects more true defects. 4ch produces fewer alarms primarily because it predicts fewer defect pixels overall. |
| **Scenario 3: Stress-Test Jitter**<br>($\Delta = 4.0\text{ px}, \theta = 0.8^\circ$) | **Defect mIoU**<br>**Instance Recall**<br>Instance Precision<br>False Alarms<br>Eval Time | 0.6450<br>**90.55%**<br>48.31%<br>3,352<br>**78.8 s** | 0.6492 (+0.4%)<br>**81.33%** (**-9.22%**)<br>**71.15%**<br>**1,141** (-66.0%)<br>216.7 s (2.8x slower) | ❌ **No True Advantage: Under-Prediction Artifact**<br>Defect mIoU is virtually identical (+0.004). 4ch reduces false alarms **only by severely under-segmenting**, causing a catastrophic drop in Recall (missing real defects). |

---

## 2. In-Depth Analysis: The Under-Prediction & False Alarm Illusion

A superficial inspection of false alarms (1,141 vs 3,352) might suggest that 4-channel LCA provides superior robustness. However, an objective multi-metric evaluation reveals that this is an **under-prediction artifact**:

1. **Defect mIoU Does Not Improve:**
   - Under 4.0 px jitter, Defect mIoU is **0.6450 (2ch) vs 0.6492 (4ch)** — a negligible difference of +0.0042. The 4-channel model does not achieve better spatial segmentation accuracy.
2. **Catastrophic Recall Drop (False Negatives Explosion):**
   - 4-channel LCA achieves fewer false alarms simply because it becomes overly conservative and outputs significantly fewer positive pixels overall.
   - Overall Instance Recall drops from **90.55% down to 81.33%** (a 9.2% loss of detected defects).
   - In safety-critical industrial AOI, **False Negatives (letting defective boards pass into production) are vastly worse than False Positives (manual reinspection)**.
3. **Per-Class Instance Misses:**
   - **Open circuits:** Recall collapses from **84.29% to 68.43%** (-15.86% absolute drop!). 4ch misses nearly 1 out of every 3 broken traces!
   - **Short circuits:** Recall drops from **85.08% to 74.03%** (-11.05%).
   - **Mouse bite:** Recall drops from **82.60% to 72.12%** (-10.48%).
   - **Spur:** Recall drops from **82.92% to 69.37%** (-13.55%).
4. **Computational Latency Bottleneck:**
   - Precomputing LCA takes 2.8x – 3.2x longer per batch on CPU, rendering 4-channel inspection completely infeasible for 60 FPS real-time conveyors.

---

## 3. Per-Class Metrics Breakdown (Detailed Comparison)

### Scenario 1: Aligned ($\Delta = 0\text{ px}, \theta = 0^\circ$)
| Defect Class | 2ch Baseline IoU | 4ch LCA Diff IoU | 2ch Recall | 4ch Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Open** | 0.7711 | **0.8228** | **91.76%** | **91.76%** |
| **Short** | 0.8298 | **0.8778** | **88.93%** | **88.93%** |
| **Mouse bite** | **0.7500** | 0.7498 | **91.15%** | 89.53% |
| **Spur** | 0.7414 | **0.8009** | **90.49%** | **90.49%** |
| **Copper** | **0.9611** | 0.9593 | **98.54%** | 98.34% |
| **Pin-hole** | **0.9378** | 0.9275 | **97.05%** | 96.86% |

### Scenario 3: Stress Jitter ($\Delta = 4.0\text{ px}, \theta = 0.8^\circ$)
| Defect Class | 2ch Baseline IoU | 4ch LCA Diff IoU | 2ch Recall | 4ch Recall | Recall Delta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Open** | **0.6549** | 0.6064 | **84.29%** | 68.43% | **-15.86%** |
| **Short** | **0.6529** | 0.5949 | **85.08%** | 74.03% | **-11.05%** |
| **Mouse bite** | 0.2909 | **0.4998** | **82.60%** | 72.12% | **-10.48%** |
| **Spur** | **0.4257** | 0.3572 | **82.92%** | 69.37% | **-13.55%** |
| **Copper** | 0.9387 | **0.9412** | **98.54%** | 97.71% | -0.83% |
| **Pin-hole** | **0.9071** | 0.8958 | **95.28%** | 93.32% | -1.96% |

---

## 4. Engineering Conclusion & Final Verdict

1. **4-Channel LCA does NOT provide a genuine advantage under misalignment:**
   - The lower count of false alarms is an artifact of **severe under-prediction**, leading to an unacceptable loss of Recall on critical defects (Open and Short traces).
   - In overall defect mIoU, 4ch offers zero practical improvement over 2ch (0.6492 vs 0.6450).
2. **Neither model resolves out-of-distribution geometric jitter purely via input channels:**
   - Both models suffer substantial degradation under 4.0 px shift (mIoU drops from ~0.85 to ~0.65).
   - Resolving physical mechanical misalignment requires hardware alignment fixtures or dedicated spatial registration modules (e.g., Spatial Transformer Networks or affine homography alignment prior to inspection), rather than feeding classical difference features into the network.
3. **Operational Recommendation:**
   - The **2-channel baseline remains superior in production**: it maintains significantly higher defect recall (90.55% vs 81.33%), trains and evaluates 3x faster, and avoids the heavy CPU latency of classical feature generation.
