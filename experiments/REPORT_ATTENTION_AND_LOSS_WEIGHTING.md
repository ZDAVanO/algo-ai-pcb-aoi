# PCB AOI Defect Segmentation — Attention Gating & Heuristic Loss Weighting Study

**Study Scope:** Investigation of Mid-Fusion (Spatial Attention Gating on Skip Connections) and Guided Learning (Heuristic-Guided Loss Weighting) versus Early Fusion and Pure 2-Channel Baseline on DeepPCB.  
**Date:** 2026-09-21  
**Dataset:** DeepPCB (6 defect types: *open, short, mousebite, spur, copper, pinhole* + background)  

---

## 1. Context & Motivation

* In standard **Early Fusion**, concatenating handcrafted algorithmic feature channels (such as Local Correlation Analysis — `diff_lca` or morphological copper difference maps) into the initial convolutional layer provides little to no empirical benefit over a pure 2-channel (`[test, ref]`) baseline.
* The neural network's initial filters frequently learn to prioritize high-contrast binary trace edges from the raw image pair, effectively ignoring the auxiliary channels during backpropagation (gradient dominance).
* **Research Question:** Does shifting the injection point of the classical feature from input concatenation to **Skip-Connection Attention Gating** (Mid-Fusion) or **Heuristic Loss Weighting** enable the network to effectively leverage domain knowledge without the pitfalls of Early Fusion?

---

## 2. Architectures & Methods

### 2.1 Attention Gated U-Net (`src/attention_gated_unet.py`)
* The visual encoder (`resnet18`) takes only the 2 raw image channels (`test`, `ref`).
* Auxiliary algorithmic channels (`diff_lca`, etc.) are routed to lightweight `SpatialAttentionGate` modules placed along the feature pyramid skip-connections ($f_1 \dots f_5$).
* The skip-connections are modulated via residual spatial attention:
  $$f_i^{\text{gated}} = f_i \odot (1.0 + \text{scale}_i \cdot \text{Gate}(\text{downsampled\_aux}))$$
* The residual $+1.0$ term ensures gradient flow and prevents feature degradation in non-suspicious regions.

### 2.2 Heuristic-Guided Loss Weighting (`src/guided_losses.py`)
* The model receives only 2 visual channels (`test`, `ref`).
* Auxiliary channels act as a spatial penalty mask in `HeuristicWeightedFocalLoss`:
  $$W(x, y) = 1.0 + \beta \cdot M_{\text{heur}}(x, y)$$
* Misclassifications occurring in areas where the heuristic detects suspicious discrepancies are penalized proportionally to $1 + \beta$.

### 2.3 Standalone Training Pipeline (`src/train_guided.py`)
* Supports `--mode attention`, `--mode loss_weight`, `--mode both`, and `--mode baseline` under identical data splitting and evaluation metrics (`val_defect_f1`, `val_defect_recall`, `val_defect_precision`, `val_class_f1`, `val_iou`).

---

## 3. Experimental Results (50 Train Samples, 150 Epochs, Seed 42)

| Metric | Early Fusion Baseline (3ch) | Attention Gating (Mid-Fusion) | Heuristic Loss Weighting ($\beta=3.0$) | Pure 2-Channel Baseline* (Historical) |
| :--- | :---: | :---: | :---: | :---: |
| **Defect F1 (Det)** | **0.8891** | **0.9202** *(+3.1%)* | **0.7892** | **0.9226 ± 0.0141** |
| **Defect Precision** | 83.2% | **89.8%** *(+6.6%)* | 67.3% | **89.6% ± 2.7%** |
| **Defect Recall** | **95.5%** | 94.3% | 95.4% | **95.1% ± 0.5%** |
| **Class F1 (Cls)** | 0.8356 | **0.8612** *(+2.5%)* | 0.7096 | **0.8854 ± 0.0124** |
| **Val IoU** | **0.7672** (best: 0.789) | 0.7547 (best: 0.770) | 0.5016 (best: 0.548) | **0.8123 ± 0.0136** |
| **Avg Epoch Time** | 13.33 s | 14.17 s *(+6.3%)* | 13.35 s | **11.38 s** |

*\* Historical pure 2-channel reference from multi-seed ablation (`experiments/data_efficiency/ts50/FINAL_SUMMARY_REPORT.md`).*

---

## 4. Key Findings & Scientific Conclusion

1. **Attention Gating Restores Stability:**
   * Early Fusion of 3 channels degraded detection precision to 83.2% and suffered high variance across seeds (as demonstrated in prior ts50 multi-seed trials where recall dropped to 73.4% on some seeds).
   * Attention Gating on skip connections filtered background noise and restored defect precision up to **89.8%**, resulting in a Defect F1 of **0.9202**.
2. **Comparison Against Pure 2-Channel Baseline:**
   * While Attention Gating outperforms 3-channel Early Fusion on this seed, its performance ($F1 \approx 0.920$) reaches parity with the pure 2-channel baseline ($F1 = 0.9226 \pm 0.0141$).
   * It does not exceed the pure 2-channel baseline, confirming that modern deep encoders natively learn hierarchical spatial differencing filters when given clean aligned pairs.
3. **Loss Weighting Over-Penalization:**
   * Using $\beta = 3.0$ in focal loss caused over-prediction in defect-adjacent regions, lowering precision to 67.3% while maintaining high recall (95.4%). Tuning $\beta \le 1.0$ is required if loss weighting is pursued further.
4. **Overall Takeaway:**
   * Classical algorithmic features do not provide an additive performance advantage on DeepPCB compared to an end-to-end 2-channel model. If auxiliary features must be integrated due to external design constraints, Mid-Fusion via Attention Gating is structurally superior to Early Fusion, avoiding optimization degradation.
