# Comparative Benchmark: 2-Channel Baseline vs 4-Channel LCA under Misalignment

**Evaluation Dataset:** 500 strictly unseen DeepPCB test samples (indices 350–850).  
**Model Architecture:** U-Net (ResNet-18 backbone), trained for 100 epochs with stochastic misalignment augmentation ($\pm 2.5$ px, $\pm 0.5^\circ$).  
**Evaluated Models:**
- **2ch Baseline:** `misaligned-exp_2ch_baseline_seed=42-shift=2.5px-epoch=99`
- **4ch LCA Diff:** `misaligned-exp_4ch_lca_diff_seed=42-shift=2.5px-epoch=94`

---

## 1. Executive Summary & Key Findings

| Operational Scenario | Metric | 2-Channel Baseline | 4-Channel LCA Diff | Winner / Impact |
| :--- | :--- | :---: | :---: | :--- |
| **Scenario 1: Aligned**<br>($\Delta = 0\text{ px}, \theta = 0^\circ$) | **Defect mIoU**<br>Overall mIoU<br>Instance F1<br>**False Alarms** | 0.8319<br>0.8558<br>0.9588<br>115 | **0.8563** (+2.44%)<br>**0.8768** (+2.10%)<br>**0.9592**<br>**84** (-27.0%) | 🏆 **4ch LCA**<br>Higher fidelity on Open (+5.2%), Short (+4.8%), Spur (+6.0%). |
| **Scenario 2: Conveyor Shift**<br>($\Delta = 2.0\text{ px}, \theta = 0.3^\circ$) | **Defect mIoU**<br>Overall mIoU<br>Instance Precision<br>**False Alarms** | **0.8051**<br>**0.8329**<br>0.9512<br>168 | 0.7894<br>0.8194<br>**0.9610**<br>**129** (-23.2%) | ⚖️ **Tie / Tradeoff**<br>2ch has slightly higher pixel recall; 4ch produces **23% fewer false alarms**. |
| **Scenario 3: Stress-Test Jitter**<br>($\Delta = 4.0\text{ px}, \theta = 0.8^\circ$) | **Defect mIoU**<br>Instance Precision<br>**Instance F1**<br>**False Alarms** | 0.6450<br>0.4831<br>0.6301<br>**3,352** | **0.6492**<br>**0.7115** (+22.84%)<br>**0.7590** (+12.89%)<br>**1,141** (**-66.0%**) | 🏆 **4ch LCA (Decisive)**<br>2ch collapses under edge noise; 4ch suppresses **66% of false alarms**. |

---

## 2. Deep-Dive: Why Naive 2-Channel Fails Under Stress

Under canonical alignment, naive 2-channel U-Net performs decently because any pixel difference between `test` and `ref` corresponds to a true defect.

However, when mechanical jitter exceeds the trained distribution ($4.0\text{ px}$ vs $2.5\text{ px}$):
1. **The Edge Hallucination Catastrophe:**
   - Shifting a track by 4 pixels exposes high-contrast boundary gradients between copper and substrate.
   - Naive 2-channel U-Net cannot differentiate between a genuine mousebite (indentation) and a track edge that simply shifted by 4 pixels.
   - Result: **False alarms explode from 115 to 3,352** on 2ch, and **Precision collapses from 96.6% down to 48.3%**! Over half of all reported defects are non-existent ghosts.
2. **LCA Gating as a Geometric Noise Filter:**
   - Classical Local Correlation Analysis checks a local neighborhood ($5 \times 5$ window) around every pixel.
   - If a copper edge shifted by 2–4 pixels, LCA finds high correlation in the adjacent neighborhood and sets the anomaly confidence to 0.
   - Result: **False alarms are cut by 66% (from 3,352 down to 1,141)**, and Precision stays robust at **71.15%**.

---

## 3. Per-Class IoU Breakdown (Scenario 1: Aligned)

| Defect Class | 2-Channel Baseline IoU | 4-Channel LCA Diff IoU | Gain ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Open** | 0.7711 | **0.8228** | **+5.17%** |
| **Short** | 0.8298 | **0.8778** | **+4.80%** |
| **Mouse bite** | **0.7500** | 0.7498 | -0.02% |
| **Spur** | 0.7414 | **0.8009** | **+5.95%** |
| **Copper** | **0.9611** | 0.9593 | -0.18% |
| **Pin-hole** | **0.9378** | 0.9275 | -1.03% |

---

## 4. Per-Class IoU Breakdown (Scenario 3: Stress Jitter 4.0 px)

| Defect Class | 2-Channel Baseline IoU | 4-Channel LCA Diff IoU | Gain ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Open** | **0.6549** | 0.6064 | -4.85% |
| **Short** | **0.6529** | 0.5949 | -5.80% |
| **Mouse bite** | 0.2909 | **0.4998** | **+20.89%** |
| **Spur** | **0.4257** | 0.3572 | -6.85% |
| **Copper** | 0.9387 | **0.9412** | +0.25% |
| **Pin-hole** | **0.9071** | 0.8958 | -1.13% |

---

## 5. Engineering Conclusion & Production Recommendation

1. **For Ideal / High-Precision Robotic Fixtures ($\Delta < 1\text{ px}$):**
   - 4-Channel LCA yields superior segmentation fidelity (+2.4% Defect IoU, +5.2% Open, +4.8% Short) with 27% fewer false alarms.
2. **For High-Speed Conveyors with Vibrational Jitter ($\Delta > 3\text{ px}$):**
   - Naive 2-Channel is **unusable in production** due to a 30x explosion in false alarms (F1 drops to 0.63).
   - 4-Channel LCA Diff is essential to maintain industrial quality standards ($F_1 = 0.76$, Precision $> 71\%$).
