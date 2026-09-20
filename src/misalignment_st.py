import os
import time
import glob
import re

import cv2
import numpy as np
from PIL import Image
import pandas as pd
import torch
import streamlit as st

import config as cfg
from config_st import setup_streamlit_config
from datasets import DeepPCBDataset
from image_processing.ImageUtils import ImageUtils as iu
from image_processing.input_builder import PCBFeatureBuilder, prepare_multichannel_input
from image_processing.mask_generator import generate_mask
from image_processing.misalignment_utils import (
    apply_misalignment,
    estimate_phase_correlation,
    compensate_translation,
)
from model_setup import create_unet_model
from metrics import evaluate_single_mask

# Setup page layout
setup_streamlit_config(
    page_title="PCB AOI: Misalignment & Geometric Noise Explorer",
    page_icon="📐",
    layout="wide",
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# MARK: Checkpoint Helpers
def detect_checkpoint_encoder(model_path: str) -> str:
    """Infers encoder name (e.g. resnet18, mobilenet_v2) from checkpoint filename."""
    base_name = os.path.basename(model_path).lower()
    m = re.search(r"enc=([a-zA-Z0-9_]+?)(?:_ic|_bs|_lr|$)", base_name)
    if m:
        return m.group(1)
    return cfg.ENCODER_NAME


def is_compatible_unet_checkpoint(ckpt_path: str, target_channels: int) -> bool:
    """Fast check: verifies that the checkpoint is not siamese/old and matches target channels."""
    c_low = ckpt_path.replace("\\", "/").lower()
    if "siamese" in c_low or "multistream" in c_low or "/old/" in c_low or "/lightning_logs" in c_low:
        return False
    m = re.search(r"ic[=_]?(\d+)", c_low)
    if m and int(m.group(1)) == target_channels:
        return True
    return False


def format_checkpoint_label(model_path: str) -> str:
    """Formats model checkpoint path for display in dropdown."""
    if model_path == "None":
        return "None"
    rel_path = os.path.relpath(model_path, cfg.CHECKPOINTS_DIR) if model_path.startswith(cfg.CHECKPOINTS_DIR) else os.path.basename(model_path)
    return rel_path.replace("\\", "/")


@st.cache_resource
def load_model(model_path: str, in_channels: int):
    """Loads a PyTorch Lightning or standard model checkpoint safely."""
    try:
        enc_name = detect_checkpoint_encoder(model_path)
        model = create_unet_model(in_channels=in_channels, encoder_name=enc_name)
        if model_path.endswith(".ckpt"):
            checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
            state_dict = checkpoint.get("state_dict", checkpoint)
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith("model."):
                    new_state_dict[k.replace("model.", "", 1)] = v
                else:
                    new_state_dict[k] = v
            model.load_state_dict(new_state_dict)
        else:
            model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=False))

        model.to(DEVICE)
        model.eval()
        return model
    except Exception as e:
        st.error(f"Failed to load checkpoint `{os.path.basename(model_path)}`: {e}")
        return None


def find_checkpoints_by_channel(target_channels: int) -> list[str]:
    """Finds compatible checkpoints matching target channel count, prioritized by active experiments."""
    ckpts = []
    if os.path.exists(cfg.CHECKPOINTS_DIR):
        all_ckpts = sorted(glob.glob(os.path.join(cfg.CHECKPOINTS_DIR, "**", "*.ckpt"), recursive=True))
        for c in all_ckpts:
            if is_compatible_unet_checkpoint(c, target_channels):
                ckpts.append(c)

    # Sort priority:
    # 1. Main experiment subfolders: checkpoints/exp_2ch_baseline, checkpoints/exp_4ch_lca_diff
    # 2. data_efficiency subfolders
    # 3. other checkpoints
    def priority_score(path: str) -> tuple[int, float]:
        p_lower = path.replace("\\", "/").lower()
        if f"/exp_{target_channels}ch" in p_lower:
            p_rank = 0
        elif "data_efficiency" in p_lower:
            p_rank = 1
        else:
            p_rank = 2
        return (p_rank, -os.path.getmtime(path))

    ckpts.sort(key=priority_score)
    return ckpts


# MARK: Metric Computation Helpers
def compute_segmentation_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray):
    """Computes binary and multiclass segmentation metrics."""
    p_bin = (pred_mask > 0).astype(bool)
    g_bin = (gt_mask > 0).astype(bool)

    intersection = np.logical_and(p_bin, g_bin).sum()
    union = np.logical_or(p_bin, g_bin).sum()
    defect_iou = float(intersection / union) if union > 0 else (1.0 if not np.any(p_bin) else 0.0)

    fp_pixels = int(np.logical_and(p_bin, ~g_bin).sum())
    fn_pixels = int(np.logical_and(~p_bin, g_bin).sum())
    tp_pixels = int(intersection)

    precision = float(tp_pixels / (tp_pixels + fp_pixels)) if (tp_pixels + fp_pixels) > 0 else 0.0
    recall = float(tp_pixels / (tp_pixels + fn_pixels)) if (tp_pixels + fn_pixels) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Multiclass mean IoU across defect classes 1..6
    class_ious = []
    for c in range(1, len(cfg.DEFECT_CLASSES)):
        p_c = (pred_mask == c)
        g_c = (gt_mask == c)
        inter_c = np.logical_and(p_c, g_c).sum()
        union_c = np.logical_or(p_c, g_c).sum()
        if union_c > 0:
            class_ious.append(float(inter_c / union_c))
    mean_class_iou = float(np.mean(class_ious)) if class_ious else defect_iou

    return {
        "defect_iou": defect_iou,
        "mean_class_iou": mean_class_iou,
        "fp_pixels": fp_pixels,
        "fn_pixels": fn_pixels,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def create_error_diff_vis(pred_mask: np.ndarray, gt_mask: np.ndarray) -> np.ndarray:
    """
    Creates an RGB visualization of segmentation errors:
    Green: True Positive
    Red: False Positive (Edge noise / false alarms)
    Blue: False Negative (Missed defect)
    """
    p_bin = (pred_mask > 0)
    g_bin = (gt_mask > 0)

    h, w = pred_mask.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)

    # True Positives: Green
    vis[p_bin & g_bin] = [0, 255, 0]
    # False Positives: Red (critical for highlighting edge explosion)
    vis[p_bin & ~g_bin] = [255, 0, 0]
    # False Negatives: Blue
    vis[~p_bin & g_bin] = [0, 100, 255]

    return vis


def create_cyan_red_overlay(ref_img: np.ndarray, test_img: np.ndarray) -> np.ndarray:
    """Creates a cyan-magenta/red-green overlay showing registration misalignment."""
    h, w = ref_img.shape[:2]
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    # Red channel = Test, Green + Blue (Cyan) = Ref
    overlay[:, :, 0] = test_img
    overlay[:, :, 1] = ref_img
    overlay[:, :, 2] = ref_img
    return overlay


# MARK: Sidebar Controls
st.sidebar.title("📐 Misalignment Explorer")
st.sidebar.caption("Evaluate Classical CV & Deep Learning resilience under conveyor micro-shifts and geometric noise.")

# 1. Dataset or Upload Selection
input_source = st.sidebar.radio("Input Source", ["Dataset", "Upload"], index=0)

img1_raw = None
img2_raw = None
gt_mask_raw = None
sample_id = "Custom"

if input_source == "Dataset":
    root_dir = st.sidebar.text_input("Data Root Directory", cfg.DeepPCB_DIR)
    if "dataset_pairs" not in st.session_state:
        ds = DeepPCBDataset(root_dir=root_dir, stage="inference")
        st.session_state["dataset_pairs"] = ds.samples

    pairs = st.session_state.get("dataset_pairs", [])
    if pairs:
        pair_labels = [f"{i+1}: {p['id']}" for i, p in enumerate(pairs)]
        selected_idx = st.sidebar.selectbox("Select Sample", range(len(pair_labels)), format_func=lambda i: pair_labels[i])
        selected_pair = pairs[selected_idx]
        sample_id = selected_pair["id"]

        test_img_path = selected_pair["test_path"]
        temp_img_path = selected_pair["temp_path"]
        ann_path = selected_pair["annotation_path"]

        img1_raw = cv2.imread(test_img_path, cv2.IMREAD_GRAYSCALE)
        img2_raw = cv2.imread(temp_img_path, cv2.IMREAD_GRAYSCALE)

        if ann_path and os.path.exists(ann_path):
            with open(ann_path, "r") as f:
                lines = f.readlines()
            gt_mask_raw, _ = generate_mask(img1_raw, img2_raw, lines)
else:
    f_test = st.sidebar.file_uploader("Upload Test Image", type=["png", "jpg", "jpeg"])
    f_ref = st.sidebar.file_uploader("Upload Reference Template", type=["png", "jpg", "jpeg"])
    if f_test and f_ref:
        img1_raw = np.array(Image.open(f_test).convert("L"))
        img2_raw = np.array(Image.open(f_ref).convert("L"))

if img1_raw is None or img2_raw is None:
    st.info("Please select or upload an image pair to begin.")
    st.stop()

# Ensure images match target dimensions
h_t, w_t = cfg.IMAGE_SIZE
img1 = cv2.resize(img1_raw, (w_t, h_t))
img2 = cv2.resize(img2_raw, (w_t, h_t))
gt_mask = cv2.resize(gt_mask_raw, (w_t, h_t), interpolation=cv2.INTER_NEAREST) if gt_mask_raw is not None else np.zeros((h_t, w_t), dtype=np.uint8)

# 2. Geometric Misalignment Settings in Sidebar
st.sidebar.markdown("---")
st.sidebar.subheader("🕹️ Misalignment Injection")

# Session state for quick presets
if "shift_x" not in st.session_state:
    st.session_state.shift_x = 0.0
if "shift_y" not in st.session_state:
    st.session_state.shift_y = 0.0
if "rot_deg" not in st.session_state:
    st.session_state.rot_deg = 0.0

col_p1, col_p2, col_p3 = st.sidebar.columns(3)
if col_p1.button("0 px", help="Reset to ideal alignment"):
    st.session_state.shift_x = 0.0
    st.session_state.shift_y = 0.0
    st.session_state.rot_deg = 0.0
if col_p2.button("1.5 px", help="Conveyor micro-vibration"):
    st.session_state.shift_x = 1.5
    st.session_state.shift_y = 0.0
    st.session_state.rot_deg = 0.0
if col_p3.button("3.0 px", help="Conveyor shift"):
    st.session_state.shift_x = 3.0
    st.session_state.shift_y = 1.0
    st.session_state.rot_deg = 0.0

col_p4, col_p5 = st.sidebar.columns(2)
if col_p4.button("5.0 px", help="Severe conveyor shift"):
    st.session_state.shift_x = 5.0
    st.session_state.shift_y = 2.0
    st.session_state.rot_deg = 0.0
if col_p5.button("0.8° Rot", help="Slight angular rotation"):
    st.session_state.shift_x = 1.0
    st.session_state.shift_y = 0.0
    st.session_state.rot_deg = 0.8

shift_x = st.sidebar.slider("Shift X (pixels)", -10.0, 10.0, float(st.session_state.shift_x), 0.5, key="slider_shift_x")
shift_y = st.sidebar.slider("Shift Y (pixels)", -10.0, 10.0, float(st.session_state.shift_y), 0.5, key="slider_shift_y")
rot_deg = st.sidebar.slider("Rotation (degrees)", -3.0, 3.0, float(st.session_state.rot_deg), 0.1, key="slider_rot_deg")

interp_choice = st.sidebar.radio("Interpolation", ["Linear (Subpixel)", "Nearest"], index=0)
cv_interp = cv2.INTER_LINEAR if interp_choice.startswith("Linear") else cv2.INTER_NEAREST

# Apply transformation to Test image and GT mask synchronously
test_shifted, mask_shifted = apply_misalignment(
    image=img1,
    mask=gt_mask,
    dx=shift_x,
    dy=shift_y,
    angle_deg=rot_deg,
    img_interpolation=cv_interp,
)

# 3. Automatic Phase Correlation Estimation & Compensation
st.sidebar.markdown("---")
st.sidebar.subheader("⚡ Fourier Phase Registration")
enable_phase_est = st.sidebar.checkbox("Run Phase Correlation", value=True)
apply_phase_comp = False

if enable_phase_est:
    det_dx, det_dy, det_resp = estimate_phase_correlation(img2, test_shifted)
    st.sidebar.caption(f"Detected Shift: `dx = {det_dx:.2f} px`, `dy = {det_dy:.2f} px`")
    st.sidebar.caption(f"Correlation Confidence: `{det_resp:.3f}`")
    apply_phase_comp = st.sidebar.checkbox("Compensate Shift Before Processing", value=False)
    if apply_phase_comp:
        test_shifted = compensate_translation(test_shifted, det_dx, det_dy)
        mask_shifted = compensate_translation(mask_shifted, det_dx, det_dy, interpolation=cv2.INTER_NEAREST)
        st.sidebar.success("Shift compensated by phase correlation!")

# 4. Checkpoint Selection for Benchmark
st.sidebar.markdown("---")
st.sidebar.subheader("🤖 Model Checkpoints")
ckpts_2ch = find_checkpoints_by_channel(2)
ckpts_4ch = find_checkpoints_by_channel(4)

sel_2ch = st.sidebar.selectbox("2ch Baseline Model", ["None"] + ckpts_2ch, index=1 if ckpts_2ch else 0, format_func=format_checkpoint_label)
sel_4ch = st.sidebar.selectbox("4ch LCA Hybrid Model", ["None"] + ckpts_4ch, index=1 if ckpts_4ch else 0, format_func=format_checkpoint_label)

with st.sidebar.expander("Defect Legend"):
    st.markdown(cfg.get_legend_markdown(), unsafe_allow_html=True)


# MARK: Main Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "👁️ Visual Misalignment & Overlay",
    "🔬 Classical Diff vs. LCA Gating",
    "🤖 2ch vs. 4ch Model Inference",
    "📈 Stress-Test Sensitivity Sweep",
])


# ==============================================================================
# TAB 1: Visual Overlay
# ==============================================================================
with tab1:
    st.header(f"Visual Overlay Analysis — Sample: `{sample_id}`")
    st.caption("Inspect the physical manifestation of micro-shifts between the defective test board and reference template.")

    col1, col2, col3 = st.columns(3)

    # 1. Ideal Overlay (0 px shift)
    overlay_ideal = create_cyan_red_overlay(img2, img1)
    col1.image(
        overlay_ideal,
        caption="Ideal Alignment Overlay (Red = Test, Cyan = Ref)",
        width="stretch",
    )

    # 2. Misaligned Overlay
    overlay_shifted = create_cyan_red_overlay(img2, test_shifted)
    col2.image(
        overlay_shifted,
        caption=f"Misaligned Overlay (dx={shift_x}px, dy={shift_y}px, rot={rot_deg}°)",
        width="stretch",
    )

    # 3. Shifted Ground Truth Mask
    colors = cfg.get_color_palette()
    mask_vis = colors[mask_shifted.astype(int)]
    col3.image(
        mask_vis,
        caption="Shifted Ground Truth Mask (Synchronous with Test)",
        width="stretch",
    )

    # Detail crop around defect or center
    st.subheader("🔍 Local Edge Misalignment Zoom (200x200 crop)")
    # Find center of ground truth defect if present
    gt_coords = np.argwhere(mask_shifted > 0)
    if len(gt_coords) > 0:
        cy, cx = gt_coords[len(gt_coords) // 2]
    else:
        cy, cx = h_t // 2, w_t // 2

    # Crop bounds
    crop_r = 100
    y1, y2 = max(0, cy - crop_r), min(h_t, cy + crop_r)
    x1, x2 = max(0, cx - crop_r), min(w_t, cx + crop_r)

    zc1, zc2, zc3 = st.columns(3)
    zc1.image(overlay_ideal[y1:y2, x1:x2], caption="Aligned Trace Edges (Clean grey)", width="stretch")
    zc2.image(overlay_shifted[y1:y2, x1:x2], caption="Shifted Trace Edges (Red/Cyan Fringes)", width="stretch")

    diff_crop = cv2.absdiff(img2[y1:y2, x1:x2], test_shifted[y1:y2, x1:x2])
    zc3.image(diff_crop, caption="Raw AbsDiff on Trace Edges", width="stretch")


# ==============================================================================
# TAB 2: Classical Diff vs. LCA Gating
# ==============================================================================
with tab2:
    st.header("Classical CV: Direct Differencing vs. Local Correlation Analysis (LCA)")
    st.markdown("""
    **Core Mechanism:**
    - **Naive Differencing** subtracts test from template directly. A shift of just 1–2 pixels causes the high-contrast boundaries of all PCB traces to light up as spurious defects.
    - **LCA (Local Correlation Analysis)** computes normalized cross-correlation over a search radius (`search_range`). When a trace shifts by $\\le \\text{search\\_range}$, LCA finds the matching pattern locally and suppresses false edge alarms!
    """)

    clca_col1, clca_col2 = st.columns(2)
    with clca_col1:
        lca_search_range = st.slider("LCA Search Range (radius in pixels)", 1, 6, 2, help="Radius where LCA searches for local correspondence.")
    with clca_col2:
        lca_win_size = st.select_slider("LCA Window Size", options=[5, 7, 9, 11], value=7, help="Window size for local correlation analysis.")

    with st.spinner("Computing multi-channel features with LCA..."):
        t0 = time.time()
        builder = PCBFeatureBuilder(
            test_shifted,
            img2,
            size=(w_t, h_t),
            lca_win_size=lca_win_size,
            lca_search_range=lca_search_range,
        )

        diff_clean = builder.diff_clean
        diff_lost = builder.diff_lost
        diff_added = builder.diff_added

        lca_raw = builder.lca_raw
        lca_post = builder.lca
        diff_lost_lca = builder.diff_lost_lca
        diff_added_lca = builder.diff_added_lca
        diff_lca = builder.diff_lca
        lca_calc_time = time.time() - t0

    st.caption(f"Feature computation completed in `{lca_calc_time:.3f} s`")

    # Visual Comparison: Naive vs LCA
    st.subheader("1. Naive Differencing Channels (Vulnerable to Shift)")
    nd_col1, nd_col2, nd_col3 = st.columns(3)
    nd_col1.image(diff_clean, caption="Clean AbsDiff (Edge Masked)", clamp=True, width="stretch")
    nd_col2.image(diff_lost, caption="Raw Lost Copper (Ref - Test)", clamp=True, width="stretch")
    nd_col3.image(diff_added, caption="Raw Added Copper (Test - Ref)", clamp=True, width="stretch")

    st.subheader("2. LCA-Gated Channels (Resilient to Shift)")
    lca_col1, lca_col2, lca_col3, lca_col4 = st.columns(4)
    lca_col1.image(lca_raw, caption=f"Raw LCA (search={lca_search_range}px)", clamp=True, width="stretch")
    lca_col2.image(lca_post, caption="Post-processed LCA Anomaly Map", clamp=True, width="stretch")
    lca_col3.image(diff_lost_lca, caption="LCA-Gated Lost Copper", clamp=True, width="stretch")
    lca_col4.image(diff_added_lca, caption="LCA-Gated Added Copper", clamp=True, width="stretch")

    # Quantitative Noise Suppression Analysis
    st.subheader("3. Quantitative False Alarm Area Analysis")
    # Defect region dilation mask to define ground-truth defect zone
    gt_dilated = cv2.dilate((mask_shifted > 0).astype(np.uint8), np.ones((15, 15), np.uint8), iterations=1)
    non_defect_region = (gt_dilated == 0)

    # Spurious anomaly pixels outside true defect areas
    noise_naive = int(np.count_nonzero((diff_clean > 0.25) & non_defect_region))
    noise_lca = int(np.count_nonzero((diff_lca > 0.25) & non_defect_region))
    suppression_ratio = float((noise_naive - noise_lca) / noise_naive * 100.0) if noise_naive > 0 else 0.0

    qm1, qm2, qm3 = st.columns(3)
    qm1.metric("Naive Diff Edge Noise Pixels", f"{noise_naive:,} px")
    qm2.metric("LCA-Gated Edge Noise Pixels", f"{noise_lca:,} px")
    qm3.metric("Edge Noise Suppression", f"{suppression_ratio:.1f}%")

    if shift_x > lca_search_range or shift_y > lca_search_range:
        st.warning(
            f"⚠️ The applied shift ({max(abs(shift_x), abs(shift_y))} px) exceeds the LCA search radius ({lca_search_range} px). "
            f"Increase the search range slider above to absorb larger shifts!"
        )
    elif max(abs(shift_x), abs(shift_y)) > 0:
        st.success(
            f"✅ The applied shift ({max(abs(shift_x), abs(shift_y))} px) is within the LCA search radius ({lca_search_range} px). "
            f"LCA successfully cancels out trace edge shifts while preserving defect anomalies!"
        )


# ==============================================================================
# TAB 3: Model Inference Benchmark (2ch Baseline vs 4ch LCA)
# ==============================================================================
with tab3:
    st.header("🤖 Deep Learning Model Benchmark: 2ch Baseline vs. 4ch LCA")
    st.markdown("""
    Evaluate how deep neural networks behave when presented with misaligned inputs.
    - **2-Channel Baseline (`exp_2ch_baseline`)**: Receives `[test, ref]`. Must learn difference and alignment implicitly.
    - **4-Channel LCA Hybrid (`exp_4ch_lca_diff`)**: Receives `[test, ref, diff_lost_lca, diff_added_lca]`. Guided by invariant LCA correlation.
    """)

    if sel_2ch == "None" and sel_4ch == "None":
        st.info("Please select at least one trained checkpoint in the sidebar to run inference.")
    else:
        # Prepare inputs for 2ch and 4ch
        input_2ch = prepare_multichannel_input(
            test_shifted,
            img2,
            size=(w_t, h_t),
            channel_names=["test", "ref"],
        )
        input_4ch = prepare_multichannel_input(
            test_shifted,
            img2,
            size=(w_t, h_t),
            channel_names=["test", "ref", "diff_lost_lca", "diff_added_lca"],
            lca_search_range=lca_search_range,
            lca_win_size=lca_win_size,
        )

        pred_2ch = None
        metrics_2ch = None
        pred_4ch = None
        metrics_4ch = None

        if sel_2ch != "None":
            m2 = load_model(sel_2ch, in_channels=2)
            if m2 is not None:
                t_in2 = torch.from_numpy(input_2ch).float().permute(2, 0, 1).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    out2 = m2(t_in2)
                    pred_2ch = torch.argmax(out2, dim=1).cpu().squeeze().numpy()
                metrics_2ch = compute_segmentation_metrics(pred_2ch, mask_shifted)

        if sel_4ch != "None":
            m4 = load_model(sel_4ch, in_channels=4)
            if m4 is not None:
                t_in4 = torch.from_numpy(input_4ch).float().permute(2, 0, 1).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    out4 = m4(t_in4)
                    pred_4ch = torch.argmax(out4, dim=1).cpu().squeeze().numpy()
                metrics_4ch = compute_segmentation_metrics(pred_4ch, mask_shifted)

        # Visual Grid
        st.subheader("Segmentation Results")
        cols_pred = st.columns(3)
        cols_pred[0].image(colors[mask_shifted.astype(int)], caption="Ground Truth Defect Mask", width="stretch")

        if pred_2ch is not None:
            cols_pred[1].image(
                colors[pred_2ch.astype(int)],
                caption=f"2ch Baseline Prediction (IoU: {metrics_2ch['defect_iou']:.3f})",
                width="stretch",
            )
        else:
            cols_pred[1].info("2ch checkpoint not selected.")

        if pred_4ch is not None:
            cols_pred[2].image(
                colors[pred_4ch.astype(int)],
                caption=f"4ch LCA Hybrid Prediction (IoU: {metrics_4ch['defect_iou']:.3f})",
                width="stretch",
            )
        else:
            cols_pred[2].info("4ch checkpoint not selected.")

        # Error Maps (Green = TP, Red = False Alarms, Blue = Missed)
        st.subheader("Segmentation Error Maps (Red = Ghost Edge Alarms, Green = TP, Blue = Missed)")
        cols_err = st.columns(3)
        cols_err[0].image(test_shifted, caption=f"Input Test (Shift: {shift_x}px, {shift_y}px)", width="stretch")

        if pred_2ch is not None:
            err_2ch = create_error_diff_vis(pred_2ch, mask_shifted)
            cols_err[1].image(err_2ch, caption=f"2ch Errors (FP pixels: {metrics_2ch['fp_pixels']:,})", width="stretch")

        if pred_4ch is not None:
            err_4ch = create_error_diff_vis(pred_4ch, mask_shifted)
            cols_err[2].image(err_4ch, caption=f"4ch Errors (FP pixels: {metrics_4ch['fp_pixels']:,})", width="stretch")

        # Metric Table Comparison
        st.subheader("Quantitative Metric Comparison")
        records = []
        if metrics_2ch is not None:
            records.append({
                "Model": "2ch Baseline (Raw test + ref)",
                "Defect IoU": f"{metrics_2ch['defect_iou']:.4f}",
                "Mean Class IoU": f"{metrics_2ch['mean_class_iou']:.4f}",
                "False Alarm Pixels": f"{metrics_2ch['fp_pixels']:,}",
                "Precision": f"{metrics_2ch['precision']:.4f}",
                "Recall": f"{metrics_2ch['recall']:.4f}",
                "F1-Score": f"{metrics_2ch['f1']:.4f}",
            })
        if metrics_4ch is not None:
            records.append({
                "Model": "4ch LCA Hybrid (+ LCA diff lost/added)",
                "Defect IoU": f"{metrics_4ch['defect_iou']:.4f}",
                "Mean Class IoU": f"{metrics_4ch['mean_class_iou']:.4f}",
                "False Alarm Pixels": f"{metrics_4ch['fp_pixels']:,}",
                "Precision": f"{metrics_4ch['precision']:.4f}",
                "Recall": f"{metrics_4ch['recall']:.4f}",
                "F1-Score": f"{metrics_4ch['f1']:.4f}",
            })

        if records:
            st.table(pd.DataFrame(records).set_index("Model"))


# ==============================================================================
# TAB 4: Stress-Test Sensitivity Sweep
# ==============================================================================
with tab4:
    st.header("📈 Automated Stress-Test Sweep: Resilience vs. Shift Magnitude")
    st.markdown("""
    Automatically sweeps the translation shift magnitude from **0 to 5 pixels** and measures how rapidly each architecture degrades.
    This produces the core empirical curve for verifying the research hypothesis:
    > *"While 2ch performs well at 0 px, its IoU degrades catastrophically under micro-shifts, whereas LCA maintains robustness up to its search radius."*
    """)

    sw_col1, sw_col2, sw_col3 = st.columns(3)
    with sw_col1:
        sweep_axis = st.selectbox("Shift Direction", ["X-axis only", "Y-axis only", "Diagonal (dx = dy)"])
    with sw_col2:
        max_shift = st.slider("Maximum Shift (pixels)", 2.0, 6.0, 4.0, 0.5)
    with sw_col3:
        shift_step = st.select_slider("Step Size (pixels)", options=[0.5, 1.0], value=0.5)

    if sel_2ch == "None" or sel_4ch == "None":
        st.warning("Please ensure both a 2ch baseline and a 4ch LCA model are selected in the sidebar to run the comparative sweep.")
    else:
        if st.button("🚀 Run Sensitivity Sweep", type="primary"):
            m2 = load_model(sel_2ch, in_channels=2)
            m4 = load_model(sel_4ch, in_channels=4)
            if m2 is None or m4 is None:
                st.error("One or both selected models could not be loaded. Please select valid checkpoints.")
                st.stop()

            shifts = np.arange(0.0, max_shift + 1e-4, shift_step)
            results_2ch = []
            results_4ch = []

            prog_bar = st.progress(0.0)
            status = st.empty()

            for idx, s in enumerate(shifts):
                status.text(f"Evaluating shift = {s:.1f} px...")
                if sweep_axis == "X-axis only":
                    cur_dx, cur_dy = s, 0.0
                elif sweep_axis == "Y-axis only":
                    cur_dx, cur_dy = 0.0, s
                else:
                    cur_dx, cur_dy = s, s

                t_s, m_s = apply_misalignment(img1, gt_mask, dx=cur_dx, dy=cur_dy, img_interpolation=cv_interp)

                # 2ch
                in_2 = prepare_multichannel_input(t_s, img2, size=(w_t, h_t), channel_names=["test", "ref"])
                t_2 = torch.from_numpy(in_2).float().permute(2, 0, 1).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    p2 = torch.argmax(m2(t_2), dim=1).cpu().squeeze().numpy()
                met2 = compute_segmentation_metrics(p2, m_s)
                results_2ch.append(met2)

                # 4ch
                in_4 = prepare_multichannel_input(
                    t_s,
                    img2,
                    size=(w_t, h_t),
                    channel_names=["test", "ref", "diff_lost_lca", "diff_added_lca"],
                    lca_search_range=lca_search_range,
                    lca_win_size=lca_win_size,
                )
                t_4 = torch.from_numpy(in_4).float().permute(2, 0, 1).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    p4 = torch.argmax(m4(t_4), dim=1).cpu().squeeze().numpy()
                met4 = compute_segmentation_metrics(p4, m_s)
                results_4ch.append(met4)

                prog_bar.progress((idx + 1) / len(shifts))

            status.success("Sweep completed!")

            # Prepare DataFrames for Plotting
            df_iou = pd.DataFrame({
                "Shift (px)": shifts,
                "2ch Baseline IoU": [r["defect_iou"] for r in results_2ch],
                "4ch LCA Hybrid IoU": [r["defect_iou"] for r in results_4ch],
            }).set_index("Shift (px)")

            df_fp = pd.DataFrame({
                "Shift (px)": shifts,
                "2ch False Alarms (px)": [r["fp_pixels"] for r in results_2ch],
                "4ch False Alarms (px)": [r["fp_pixels"] for r in results_4ch],
            }).set_index("Shift (px)")

            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                st.subheader("📊 Defect IoU vs. Shift Magnitude")
                st.line_chart(df_iou)

            with chart_col2:
                st.subheader("🚨 False Positive Pixels vs. Shift Magnitude")
                st.line_chart(df_fp)

            # Combined Summary Table
            st.subheader("Detailed Sensitivity Summary Table")
            summary_rows = []
            for i, s in enumerate(shifts):
                summary_rows.append({
                    "Shift (px)": f"{s:.1f}",
                    "2ch IoU": f"{results_2ch[i]['defect_iou']:.4f}",
                    "4ch IoU": f"{results_4ch[i]['defect_iou']:.4f}",
                    "IoU Δ (4ch - 2ch)": f"{(results_4ch[i]['defect_iou'] - results_2ch[i]['defect_iou']):+.4f}",
                    "2ch FP Pixels": f"{results_2ch[i]['fp_pixels']:,}",
                    "4ch FP Pixels": f"{results_4ch[i]['fp_pixels']:,}",
                })
            df_summary = pd.DataFrame(summary_rows)
            st.dataframe(df_summary, use_container_width=True)
