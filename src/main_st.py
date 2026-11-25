import os
import time
import glob

import cv2
import numpy as np
from PIL import Image
import torch
import streamlit as st

import config as cfg
from image_processing.ImageUtils import ImageUtils as iu
from image_processing.input_builder import prepare_multichannel_input, PCBFeatureBuilder, AVAILABLE_CHANNELS
from image_processing.mask_generator import generate_mask
from model_setup import create_unet_model, get_train_augmentations
from datasets import DeepPCBDataset

# from skimage.color import label2rgb

import math
# from skimage.metrics import structural_similarity as ssim

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


from config_st import setup_streamlit_config
setup_streamlit_config("algo-ai-pcb-aoi", layout="wide")




# MARK: get_patches
def get_patches(img, patch_size=256, overlap=64):
    step = patch_size - overlap
    patches = []

    for y in range(0, img.shape[0] - patch_size + 1, step):
        for x in range(0, img.shape[1] - patch_size + 1, step):
            patches.append(img[y:y+patch_size, x:x+patch_size])

    return np.array(patches)




# MARK: get_checkpoint_in_channels
@st.cache_data
def get_checkpoint_in_channels(model_path: str) -> int | None:
    """Detects expected in_channels for a checkpoint from filename or state dict."""
    import re

    # 1. Regex check from filename (e.g. _ic=4, ic=2, _ic5_)
    base_name = os.path.basename(model_path)
    m = re.search(r"ic[=_]?(\d+)", base_name)
    if m:
        return int(m.group(1))

    # 2. Inspect state dict if regex fails
    if os.path.exists(model_path) and model_path.endswith((".ckpt", ".pth")):
        try:
            ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
            sd = ckpt.get("state_dict", ckpt)
            for k, v in sd.items():
                if "conv1.weight" in k:
                    return v.shape[1]
        except Exception:
            pass
    return None


# MARK: load_model
@st.cache_resource
def load_model(model_path, in_channels: int = None):
    if in_channels is None:
        detected_ch = get_checkpoint_in_channels(model_path)
        in_channels = detected_ch if detected_ch is not None else cfg.IN_CHANNELS

    model = create_unet_model(in_channels=in_channels)
    
    # Load model weights depending on format
    if model_path.endswith(".ckpt"):
        # Load Lightning checkpoint
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        state_dict = checkpoint["state_dict"]
        
        # LightningModule adds prefix "model." to keys if the model was saved as self.model
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_state_dict[k.replace("model.", "", 1)] = v
            else:
                new_state_dict[k] = v
        
        model.load_state_dict(new_state_dict)
    else:
        # Standard PyTorch .pth loading
        model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=False))

    model.to(DEVICE)
    model.eval()

    return model




# MARK: sidebar
with st.sidebar:

    # col_sb_1, col_sb_2 = st.columns([1,1])
    reload_button = st.button("Reload", 
                              help="Reload the app",
                              # width="stretch", 
                              # type="primary"
                              )

    # Experiment Preset Selection
    exp_options = list(cfg.EXPERIMENT_PRESETS.keys())
    if "active_experiment" not in st.session_state:
        st.session_state.active_experiment = cfg.ACTIVE_EXPERIMENT

    def on_experiment_change():
        cfg.set_active_experiment(st.session_state.active_experiment)

    selected_exp = st.selectbox(
        "Experiment Preset", 
        exp_options, 
        key="active_experiment",
        on_change=on_experiment_change
    )
    if cfg.ACTIVE_EXPERIMENT != selected_exp:
        cfg.set_active_experiment(selected_exp)
    st.caption(f"Channels ({cfg.IN_CHANNELS}): `{' + '.join(cfg.ACTIVE_CHANNELS)}`")

    # Input Source Selection
    input_source = st.radio("Input Source", ["Upload", "Dataset"], index=1)

    img1 = None
    img2 = None

    if input_source == "Upload":
        img1_file = st.file_uploader("Upload test image", type=["jpg", "jpeg", "png"])
        img2_file = st.file_uploader("Upload ref image", type=["jpg", "jpeg", "png"])

        if img1_file:
            img1 = Image.open(img1_file)
            # st.caption(f"Image 1 size: {img1.width} x {img1.height}")
        if img2_file:
            img2 = Image.open(img2_file)
            # st.caption(f"Image 2 size: {img2.width} x {img2.height}")

    elif input_source == "Dataset":
        root_dir = st.text_area("Data Root Directory", cfg.DeepPCB_DIR)
        
        if st.button("Scan for Files"):
            with st.spinner("Scanning...", show_time=True):
                # Use dataset class in inference mode to inspect pairs without requiring masks
                ds = DeepPCBDataset(root_dir=root_dir, stage='inference')
                
                # Store sample dictionary list in session_state
                st.session_state['dataset_pairs'] = ds.samples

                st.success(f"Found {len(ds)} valid pairs.")
        
        if 'dataset_pairs' in st.session_state and st.session_state['dataset_pairs']:
            pairs = st.session_state['dataset_pairs']

            # Reconstruct exact deterministic train/val/test split from train.py (seed=42)
            masked_ids = [p['id'] for p in pairs if p.get('mask_path')]
            split_by_id = {}
            if masked_ids:
                gen = torch.Generator().manual_seed(42)
                perm = torch.randperm(len(masked_ids), generator=gen).tolist()
                tr_n = min(cfg.TRAIN_SAMPLES, len(masked_ids))
                val_off = max(250, tr_n)
                val_n = min(cfg.VAL_SAMPLES, len(masked_ids) - val_off)
                if val_off + val_n > len(masked_ids):
                    val_off = tr_n
                    val_n = min(cfg.VAL_SAMPLES, len(masked_ids) - val_off)
                train_ids = {masked_ids[idx] for idx in perm[:tr_n]}
                val_ids = {masked_ids[idx] for idx in perm[val_off:val_off + val_n]}
                for pid in masked_ids:
                    if pid in train_ids:
                        split_by_id[pid] = "TRAIN"
                    elif pid in val_ids:
                        split_by_id[pid] = "VAL"
                    else:
                        split_by_id[pid] = "TEST"

            split_filter = st.selectbox(
                "Split Filter (seed=42)",
                ["All", "TEST (Unseen)", "VAL", "TRAIN"],
                index=0,
                help="Matches train.py split: TRAIN = 0..250, VAL = 250..500, TEST = 500+ (never seen by the model)."
            )

            filtered_pairs = []
            for i, p in enumerate(pairs):
                tag = split_by_id.get(p['id'], "TEST")
                if split_filter == "All" or split_filter.startswith(tag):
                    filtered_pairs.append((i, tag, p))

            pair_options = {f"{i + 1}: [{tag}] {p['id']}": p for i, tag, p in filtered_pairs}

            selected_keys = st.multiselect(f"Select Sample ({len(pair_options)})", options=list(pair_options.keys()))
            if selected_keys:
                last_key = selected_keys[-1]
                pair = pair_options[last_key]
                base_name = pair['id']
                test_path = pair['test_path']
                temp_path = pair['temp_path']

                img1 = Image.open(test_path)
                img2 = Image.open(temp_path)


    # st.markdown("**Legend**")
    st.markdown(cfg.get_legend_markdown(), unsafe_allow_html=True)


    

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Skeletonization", 
    "Difference", 
    "Multichannel Input", 
    "Mask Generator", 
    "Augmentation Preview",
    "Patch Viewer",
    # "Feature Explorer",
])

# if not (img1 and img2):
#     st.info("upload/select two images to proceed.")
#     st.stop()  # Stop further Streamlit execution



if (img1 and img2):
    img1_np = np.array(img1.convert("RGB"))
    img2_np = np.array(img2.convert("RGB"))




# MARK: Tab 1
with tab1:
    # if (img1 and img2):
    if (img2):
        # Measure skeletonization time
        start_time_skel = time.time()
        # processed1 = iu.process_pcb_skeleton(img1_np, invert=True)
        processed2 = iu.process_pcb_skeleton(img2_np, invert=True)
        elapsed_time_skel = time.time() - start_time_skel

        m_col1, m_col2, m_col3 = st.columns(3)
        # m_col1.image(processed1['binary'] * 255, caption="Binary Image 1", channels="GRAY")
        # m_col1.image(processed1['skeleton'].astype(np.uint8) * 255, caption="Skeleton Image 1", channels="GRAY")
        # m_col1.image(processed1['result_rgb'], caption="Result Image 1", channels="RGB")

        m_col1.image(processed2['binary']* 255, caption="Binary Image 2", channels="GRAY")
        m_col2.image(processed2['skeleton'].astype(np.uint8) * 255, caption="Skeleton Image 2", channels="GRAY")
        m_col3.image(processed2['result_rgb'], caption="Result Image 2", channels="RGB")

        # Display skeletonization time
        st.info(f"process_pcb_skeleton took {elapsed_time_skel:.3f} s")

# MARK: Tab 2
with tab2:
    if (img1 and img2):
        m_col1, m_col2, m_col3 = st.columns(3)

        m_col1.image(img1_np, caption="Image 1")
        m_col2.image(img2_np, caption="Image 2")

        pos, neg = iu.compare_binary_images(img1_np, img2_np)
        combined_mask = iu.combine_masks_color(pos, neg)
        m_col3.image(combined_mask, caption="Differences")
        combined = pos + neg

        # # --- Screenshot Row ---
        # st.write("---")
        # st.write("### Comparison for Screenshot: Opening vs Reconstruction")
        
        # kernel_ss = 5
        # kernel = np.ones((kernel_ss, kernel_ss), np.uint8)
        # # Use the noisy combined mask as the base
        # binary_combined = (iu.filter_thin(combined, thickness=2) * 255).astype(np.uint8)
        # eroded = cv2.erode(binary_combined, kernel, iterations=1)

        # # Row 1: Opening
        # st.write("#### Morphological Opening: Raw -> Erosion -> Opening")
        # c1, c2, c3 = st.columns(3)
        # c1.image(binary_combined, caption="Raw")
        # c2.image(eroded, caption=f"Erosion Step (Marker, kernel={kernel_ss})")
        # res_open = iu.remove_noise_opening(iu.filter_thin(combined, thickness=2), kernel_size=kernel_ss)
        # c3.image(res_open * 255, caption="Result: Opening")
        
        # # Row 2: Reconstruction
        # st.write("#### Morphological Reconstruction: Raw -> Erosion -> Reconstruction")
        # r1, r2, r3 = st.columns(3)
        # r1.image(combined * 255, caption="Raw")
        # r2.image(eroded, caption=f"Erosion Step (Marker, kernel={kernel_ss})")
        # res_rec = iu.remove_noise_reconstruction(combined, kernel_size=kernel_ss, iterations=1)
        # r3.image(res_rec * 255, caption="Result: Reconstruction")
        # st.write("---")

        # --- Global auto-update switch ---
        auto_update = st.toggle("Execute", value=False)

        f_col1, f_col2, f_col3 = st.columns(3)

        # --- filter_thin ---
        with f_col1.expander("filter_thin", expanded=True):
            thickness_thin = st.number_input("thickness", min_value=1, max_value=20, value=3, step=1, key="thickness_thin_tab2")
            if auto_update:
                with st.spinner("Execution...", show_time=True):
                    start_time_thin = time.time()
                    res = iu.filter_thin(combined, thickness=int(thickness_thin))
                    elapsed_time_thin = time.time() - start_time_thin
                    st.image(res.astype(np.uint8) * 255, caption="")
                    st.success(f"filter_thin took {elapsed_time_thin:.3f} s")

        # --- remove_noise_opening ---
        with f_col3.expander("remove_noise_opening", expanded=True):
            kernel_size_open = st.number_input("kernel_size", min_value=1, max_value=15, value=3, step=1, key="kernel_size_open_tab2")
            if auto_update:
                with st.spinner("Execution...", show_time=True):
                    start_time_open = time.time()
                    res = iu.remove_noise_opening(pos, kernel_size=int(kernel_size_open))
                    elapsed_time_open = time.time() - start_time_open
                    st.image(res * 255, caption="")
                    st.success(f"remove_noise_opening pos took {elapsed_time_open:.3f} s")

                    start_time_open = time.time()
                    res = iu.remove_noise_opening(neg, kernel_size=int(kernel_size_open))
                    elapsed_time_open = time.time() - start_time_open
                    st.image(res * 255, caption="")
                    st.success(f"remove_noise_opening neg took {elapsed_time_open:.3f} s")
                    
                    start_time_open = time.time()
                    res = iu.remove_noise_opening(combined, kernel_size=int(kernel_size_open))
                    elapsed_time_open = time.time() - start_time_open
                    st.image(res * 255, caption="")
                    st.success(f"remove_noise_opening combined took {elapsed_time_open:.3f} s")

        # --- remove_noise_reconstruction ---
        with f_col1.expander("remove_noise_reconstruction", expanded=True):
            kernel_size_rec = st.number_input("kernel_size", min_value=1, max_value=15, value=3, step=1, key="kernel_size_rec_tab2")
            iterations_rec = st.number_input("iterations", min_value=1, max_value=10, value=1, step=1, key="iterations_rec_tab2")
            if auto_update:
                with st.spinner("Execution...", show_time=True):
                    start_time_rec = time.time()
                    res = iu.remove_noise_reconstruction(pos, kernel_size=int(kernel_size_rec), iterations=int(iterations_rec))
                    elapsed_time_rec = time.time() - start_time_rec
                    st.image(res * 255, caption="")
                    st.success(f"remove_noise_reconstruction took {elapsed_time_rec:.3f} s")

        # --- remove_noise_geometry ---
        with f_col2.expander("remove_noise_geometry", expanded=True):
            min_area_geom = st.number_input("min_area", min_value=1, max_value=1000, value=10, step=1, key="min_area_geom_tab2")
            min_width_geom = st.number_input("min_width", min_value=1, max_value=50, value=2, step=1, key="min_width_geom_tab2")
            if auto_update:
                with st.spinner("Execution...", show_time=True):
                    start_time_geom = time.time()
                    res = iu.remove_noise_geometry(pos, min_area=int(min_area_geom), min_width=int(min_width_geom))
                    elapsed_time_geom = time.time() - start_time_geom
                    st.image(res * 255, caption="")
                    st.success(f"remove_noise_geometry took {elapsed_time_geom:.3f} s")


        # # --- filter_thin_ignore_large ---
        # with f_col2.expander("filter_thin_ignore_large", expanded=True):
        #     thickness = st.number_input("thickness", 
        #                                 min_value=1, 
        #                                 max_value=20, 
        #                                 value=3, 
        #                                 step=1, 
        #                                 key="thickness_tab2")
        #     min_area = st.number_input("min_area", 
        #                             min_value=1, 
        #                             max_value=1000, 
        #                             value=100, 
        #                             step=1, 
        #                             key="min_area_tab2")
        #     if auto_update:
        #         with st.spinner("Execution...", show_time=True):
        #             start_time_cmp = time.time()
        #             res = iu.filter_thin_ignore_large(combined_mask, thickness=int(thickness), min_area=int(min_area))
        #             elapsed_time_cmp = time.time() - start_time_cmp
        #             st.image(res * 255, caption="")
        #             st.success(f"filter_thin_ignore_large (twise) took {elapsed_time_cmp:.3f} s")


    

# MARK: Tab 3
with tab3:

    if (img1 and img2):

        cols_per_row = 4

        main_col_in1, main_col_in2 = st.columns(2)

        with main_col_in1:
            # with st.expander("Input Images", expanded=True):
                col_in1, col_in2= st.columns(2)
                col_in1.image(img1_np, caption=f"Input 1 (Test) ({img1_np.shape[1]}x{img1_np.shape[0]})")
                col_in2.image(img2_np, caption=f"Input 2 (Ref) ({img2_np.shape[1]}x{img2_np.shape[0]})")
        

        # Measure execution time
        start_time = time.time()
        multichannel_data = prepare_multichannel_input(img1_np, img2_np, size=cfg.IMAGE_SIZE)
        elapsed_time = time.time() - start_time
        st.write(f"prepare_multichannel_input took `{elapsed_time:.3f} s`")

        # Check if channels are binary
        # binary_check_failed = False
        # for ch_idx in range(multichannel_data.shape[2]):
        #     channel = multichannel_data[:, :, ch_idx]
        #     unique_vals = np.unique(channel)
        #     if not np.all(np.isin(unique_vals, [0, 1])):
        #         binary_check_failed = True
        #         main_col_in2.error(f"Channel {ch_idx} is not binary! Unique values: {unique_vals}")
        # if not binary_check_failed:
        #     main_col_in2.success("All channels are binary masks (only 0 and 1 values).")

        # Move channels to first dimension for easier iteration: (Channels, H, W)
        channels_data = np.transpose(multichannel_data, (2, 0, 1))
        # channels_data = multichannel_data
        
        
        num_channels = channels_data.shape[0]
        
        
        # with st.expander(f"Input Channels Visualization `prepare_multichannel_input - {elapsed_time:.3f} sec`"):
        # with st.expander(f"Input Channels", expanded=True):
            # Dynamically create rows
        for i in range(0, num_channels, cols_per_row):
            cols = st.columns(cols_per_row)
            for j in range(cols_per_row):
                idx = i + j
                if idx < num_channels:
                    ch_img = channels_data[idx]
                    ch_name = cfg.ACTIVE_CHANNELS[idx] if idx < len(cfg.ACTIVE_CHANNELS) else ""
                    caption_str = f"Channel {idx}: {ch_name}" if ch_name else f"Channel {idx}"
                    cols[j].image(ch_img, 
                                caption=caption_str, 
                                width="stretch",
                                )

        st.write(f"Output Shape: `{channels_data.shape}` (Channels, Height, Width)")

        col_model_1, col_model_2 = st.columns([3, 1])

        # Model selection
        model_files = []
        
        # 1. Legacy .pth files in current directory
        if os.path.exists('.'):
            model_files.extend([f for f in os.listdir('.') if f.endswith('.pth')])
            
        # 2. Modern .ckpt files in checkpoints directory (including experiment subfolders)
        if os.path.exists(cfg.CHECKPOINTS_DIR):
            ckpt_files = sorted(glob.glob(os.path.join(cfg.CHECKPOINTS_DIR, "**", "*.ckpt"), recursive=True))
            model_files.extend(ckpt_files)

        with col_model_2:
            st.write("")
            st.write("")
            filter_compatible = st.checkbox(
                f"Only {cfg.IN_CHANNELS}ch models", 
                value=True,
                help=f"Show only checkpoints trained for {cfg.IN_CHANNELS} channels (current experiment: {cfg.ACTIVE_EXPERIMENT})"
            )

        # Split into compatible and incompatible models for current experiment
        compatible_files = []
        incompatible_files = []
        for mf in model_files:
            ch = get_checkpoint_in_channels(mf)
            if ch == cfg.IN_CHANNELS:
                compatible_files.append(mf)
            else:
                incompatible_files.append(mf)

        # Options for selectbox
        available_choices = compatible_files if filter_compatible else (compatible_files + incompatible_files)

        def format_model_label(model_path):
            if model_path == "None":
                return "None"
            ch = get_checkpoint_in_channels(model_path)
            rel_p = os.path.relpath(model_path, ".") if (os.path.isabs(model_path) or model_path.startswith(cfg.CHECKPOINTS_DIR)) else model_path
            if ch == cfg.IN_CHANNELS:
                return f"✅ [{ch}ch] {rel_p}"
            elif ch is not None:
                return f"⚠️ [{ch}ch ≠ {cfg.IN_CHANNELS}ch] {rel_p}"
            else:
                return f"❓ [?ch] {rel_p}"

        with col_model_1:
            if not available_choices and filter_compatible:
                st.info(f"ℹ️ No checkpoints found for {cfg.IN_CHANNELS}-channel experiment (`{cfg.ACTIVE_EXPERIMENT}`). Uncheck the filter on the right to browse all files.")
                selected_model_file = "None"
            else:
                selected_model_file = st.selectbox(
                    f"Select Model (requires {cfg.IN_CHANNELS} channels for `{cfg.ACTIVE_EXPERIMENT}`)", 
                    ["None"] + available_choices,
                    format_func=format_model_label
                )

        if selected_model_file != "None":
            # Channel compatibility check prior to inference
            model_ch = get_checkpoint_in_channels(selected_model_file)
            if model_ch is not None and model_ch != cfg.IN_CHANNELS:
                st.error(
                    f"⛔ **Channel Architecture Mismatch!**\n\n"
                    f"- Selected model expects: **{model_ch}** inputs.\n"
                    f"- Current experiment `{cfg.ACTIVE_EXPERIMENT}` provides: **{cfg.IN_CHANNELS}** inputs: `{list(cfg.ACTIVE_CHANNELS)}`.\n\n"
                    f"👉 Select a model labeled with `✅ [{cfg.IN_CHANNELS}ch]` or switch presets in the Sidebar."
                )
                st.stop()

            # 2. Inference
            image_tensor = torch.from_numpy(multichannel_data).float().permute(2, 0, 1)
            input_tensor = image_tensor.unsqueeze(0).to(DEVICE)

            load_start_time = time.time()
            model = load_model(selected_model_file, in_channels=cfg.IN_CHANNELS)
            st.write(f"Model loaded in `{time.time() - load_start_time:.4f} s`")

            start_time = time.time()
            with torch.no_grad():
                output = model(input_tensor)
                # Obtain class with highest probability (Argmax)
                # output shape: (1, 7, H, W) -> (H, W)
                pred_mask = torch.argmax(output, dim=1).cpu().squeeze().numpy()

            st.write(f"Inference time: `{time.time() - start_time:.4f} s`")

            # 3. Visualization (Color map)
            # Create color map for visualization
            colors = cfg.get_color_palette()

            # Map class indices into RGB image
            color_result = colors[pred_mask.astype(int)]

            col_res1, col_res2, col_res3, col_res4 = st.columns(4)
            col_res2.image(color_result, 
                            caption=f"Predicted Defects (Multi-class)", 
                            clamp=True,
                            channels='RGB'
                            )
            col_res1.image(img1_np, caption=f"Input 1 (Test) ({img1_np.shape[1]}x{img1_np.shape[0]})")
            
            
            # # Legend
            # col_res2.markdown(cfg.get_legend_markdown(), unsafe_allow_html=True)

            # MARK: Inference Benchmark & Profiling
            st.write("---")
            with st.expander("⚡ Inference Benchmark & Profiling", expanded=False):
                st.markdown("""
                This tool profiles the performance of the model by executing a series (batch) of channel preparations and inferences.
                It measures CPU-bound image preparation and GPU/CPU-bound model execution separately.
                """)
                
                col_bench_1, col_bench_2 = st.columns(2)
                with col_bench_1:
                    num_iters = st.number_input("Number of iterations", min_value=1, max_value=500, value=30, step=1, key="bench_num_iters")
                with col_bench_2:
                    num_warmup = st.number_input("Warmup iterations", min_value=0, max_value=50, value=5, step=1, key="bench_num_warmup")
                
                if st.button("Run Benchmark", key="run_inference_benchmark", type="primary"):
                    import pandas as pd
                    
                    progress_bar = st.progress(0.0)
                    status_text = st.empty()
                    
                    # Warmup iterations to initialize CUDA context, load weights, compile, etc.
                    if num_warmup > 0:
                        status_text.info(f"Running {num_warmup} warmup iterations...")
                        for idx_warmup in range(num_warmup):
                            # Warmup prep
                            warmup_prep_data = prepare_multichannel_input(img1_np, img2_np, size=cfg.IMAGE_SIZE)
                            warmup_image_tensor = torch.from_numpy(warmup_prep_data).float().permute(2, 0, 1).unsqueeze(0).to(DEVICE)
                            # Warmup inference
                            with torch.no_grad():
                                _ = model(warmup_image_tensor)
                                if DEVICE == "cuda":
                                    torch.cuda.synchronize()
                    
                    prep_times = []
                    inference_times = []
                    
                    status_text.info("Running benchmark iterations...")
                    for idx_iter in range(num_iters):
                        # Measure Preparation Time (channel prep + tensor creation + moving to device)
                        start_prep = time.time()
                        prep_data = prepare_multichannel_input(img1_np, img2_np, size=cfg.IMAGE_SIZE)
                        image_tensor = torch.from_numpy(prep_data).float().permute(2, 0, 1)
                        input_tensor = image_tensor.unsqueeze(0).to(DEVICE)
                        if DEVICE == "cuda":
                            torch.cuda.synchronize()
                        end_prep = time.time()
                        prep_times.append(end_prep - start_prep)
                        
                        # Measure Inference Time
                        start_inf = time.time()
                        with torch.no_grad():
                            _ = model(input_tensor)
                            if DEVICE == "cuda":
                                torch.cuda.synchronize()
                        end_inf = time.time()
                        inference_times.append(end_inf - start_inf)
                        
                        progress_bar.progress((idx_iter + 1) / num_iters)
                    
                    status_text.success(f"Benchmark completed successfully! ({num_iters} iterations)")
                    
                    # Prepare Data
                    df = pd.DataFrame({
                        "Iteration": range(1, num_iters + 1),
                        "Prep Time (ms)": [t * 1000 for t in prep_times],
                        "Inference Time (ms)": [t * 1000 for t in inference_times],
                    })
                    df["Total Time (ms)"] = df["Prep Time (ms)"] + df["Inference Time (ms)"]
                    
                    # 1. Metric cards
                    avg_prep = df["Prep Time (ms)"].mean()
                    avg_inf = df["Inference Time (ms)"].mean()
                    avg_total = df["Total Time (ms)"].mean()
                    
                    col_m1, col_m2, col_m3 = st.columns(3)
                    col_m1.metric("Avg Prep Time", f"{avg_prep:.2f} ms")
                    col_m2.metric("Avg Inference Time", f"{avg_inf:.2f} ms")
                    col_m3.metric("Avg Total Time", f"{avg_total:.2f} ms")
                    
                    # 2. Charts
                    st.write("### 📈 Time per Iteration")
                    chart_df = df.set_index("Iteration")[["Prep Time (ms)", "Inference Time (ms)"]]
                    st.line_chart(chart_df)
                    
                    # 3. Stats Table
                    st.write("### 📊 Statistics")
                    stats_df = pd.DataFrame({
                        "Metric": ["Mean (Average)", "Min", "Max", "Std Dev"],
                        "Prep Time (ms)": [
                            df["Prep Time (ms)"].mean(),
                            df["Prep Time (ms)"].min(),
                            df["Prep Time (ms)"].max(),
                            df["Prep Time (ms)"].std(),
                        ],
                        "Inference Time (ms)": [
                            df["Inference Time (ms)"].mean(),
                            df["Inference Time (ms)"].min(),
                            df["Inference Time (ms)"].max(),
                            df["Inference Time (ms)"].std(),
                        ],
                        "Total Time (ms)": [
                            df["Total Time (ms)"].mean(),
                            df["Total Time (ms)"].min(),
                            df["Total Time (ms)"].max(),
                            df["Total Time (ms)"].std(),
                        ]
                    })
                    st.dataframe(stats_df.style.format({
                        "Prep Time (ms)": "{:.2f}",
                        "Inference Time (ms)": "{:.2f}",
                        "Total Time (ms)": "{:.2f}",
                    }), use_container_width=True)
                    
                    # 4. Detailed Data & Export
                    with st.expander("Show Raw Iteration Logs", expanded=False):
                        st.dataframe(df.style.format({
                            "Prep Time (ms)": "{:.2f}",
                            "Inference Time (ms)": "{:.2f}",
                            "Total Time (ms)": "{:.2f}",
                        }), use_container_width=True)
                        
                        # Generate Markdown Report
                        import datetime
                        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        
                        md_report = f"""# Inference Benchmark & Profiling Report

- **Date & Time:** {timestamp}
- **Model File:** `{selected_model_file}`
- **Device:** `{DEVICE}`
- **Iterations:** {num_iters}
- **Warmup Iterations:** {num_warmup}
- **Image Size:** {cfg.IMAGE_SIZE}

## Summary Metrics
- **Average Channel Prep Time:** {avg_prep:.2f} ms
- **Average Inference Time:** {avg_inf:.2f} ms
- **Average Total Time:** {avg_total:.2f} ms

## Statistics Table
| Metric | Prep Time (ms) | Inference Time (ms) | Total Time (ms) |
| :--- | :---: | :---: | :---: |
| **Mean (Average)** | {df["Prep Time (ms)"].mean():.2f} | {df["Inference Time (ms)"].mean():.2f} | {df["Total Time (ms)"].mean():.2f} |
| **Min** | {df["Prep Time (ms)"].min():.2f} | {df["Inference Time (ms)"].min():.2f} | {df["Total Time (ms)"].min():.2f} |
| **Max** | {df["Prep Time (ms)"].max():.2f} | {df["Inference Time (ms)"].max():.2f} | {df["Total Time (ms)"].max():.2f} |
| **Std Dev** | {df["Prep Time (ms)"].std():.2f} | {df["Inference Time (ms)"].std():.2f} | {df["Total Time (ms)"].std():.2f} |

## Detailed Iteration Log
| Iteration | Prep Time (ms) | Inference Time (ms) | Total Time (ms) |
| :---: | :---: | :---: | :---: |
"""
                        for idx_row, row in df.iterrows():
                            md_report += f"| {int(row['Iteration'])} | {row['Prep Time (ms)']:.2f} | {row['Inference Time (ms)']:.2f} | {row['Total Time (ms)']:.2f} |\n"
                        
                        st.download_button(
                            label="Download Markdown Report (.md)",
                            data=md_report.encode('utf-8'),
                            file_name=f"inference_benchmark_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                            mime="text/markdown",
                        )


# MARK: Tab 4
with tab4:

    # Bulk Generation controls: always show in Dataset mode
    if input_source == "Dataset":
        output_dir = st.text_input("Output Directory", cfg.DeepPCB_MASKS_DIR)
        if 'dataset_pairs' in st.session_state and st.session_state['dataset_pairs']:
            pairs = st.session_state['dataset_pairs']
            valid_count = len(pairs)
            if st.button(f"Generate {valid_count} Masks"):
                progress_bar = st.progress(0)
                status_text = st.empty()
                saved_count = 0
                total_files = valid_count
                for idx, pair in enumerate(pairs):
                    txt_path = pair['annotation_path']
                    test_path = pair['test_path']
                    temp_path = pair['temp_path']
                    base_name = pair['id']

                    # --- Load images and annotation lines ---
                    test_img = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)
                    temp_img = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)
                    with open(txt_path, "r") as f:
                        annotation_lines = f.readlines()
                    mask, error = generate_mask(test_img, temp_img, annotation_lines)
                    if mask is not None:
                        # Determine group name from txt folder
                        group_folder = os.path.basename(os.path.dirname(txt_path)).replace('_not', '')
                        save_folder = os.path.join(output_dir, group_folder)
                        os.makedirs(save_folder, exist_ok=True)
                        save_path = os.path.join(save_folder, f"{base_name}_mask.png")
                        cv2.imwrite(save_path, mask)
                        saved_count += 1
                    progress_bar.progress((idx + 1) / total_files)
                    if idx % 5 == 0:
                        status_text.text(f"Processing {idx + 1}/{total_files}...")
                status_text.success(f"✅ Successfully saved {saved_count} masks to {output_dir}")

            # MARK: TEST
            if st.button("Analyze Existing Masks"):
                mask_files = []
                for root, dirs, files in os.walk(output_dir):
                    for f in files:
                        if f.endswith("_mask.png"):
                            mask_files.append(os.path.join(root, f))
                
                if not mask_files:
                    st.warning(f"No masks found in {output_dir}")
                else:
                    all_unique_classes = set()
                    with st.spinner(f"Analyzing {len(mask_files)} masks..."):
                        for mf in mask_files:
                            m = cv2.imread(mf, cv2.IMREAD_GRAYSCALE)
                            if m is not None:
                                unique = np.unique(m)
                                all_unique_classes.update(unique)
                    
                    sorted_classes = sorted(list(all_unique_classes))
                    st.success(f"Analysis complete. Found {len(mask_files)} mask files.")
                    st.write(f"**Unique class indices found in masks:** `{sorted_classes}`")
                    
                    present_names = []
                    for c in sorted_classes:
                        name = cfg.DEFECT_CLASSES.get(c, ("Unknown",))[0]
                        present_names.append(f"{c}: {name}")
                    
                    st.write(f"**Corresponding names (per current config):**")
                    st.write(", ".join(present_names))
                    
                    if 5 in sorted_classes or 6 in sorted_classes:
                        st.info("💡 Your masks already contain 6-class data (indices 5/6 found).")
                    else:
                        st.warning("⚠️ Your masks ONLY contain classes up to 4. You should REGENERATE them to use all 6 types.")

    if (img1 and img2):
        # Preview for selected samples (if any)
        if input_source == "Dataset" and 'selected_keys' in locals() and selected_keys:
            for selected_key in selected_keys:
                pair = pair_options[selected_key]
                st.write(f"Preview for selected sample: {selected_key}")
                # --- Load images and annotation lines ---
                test_path = pair['test_path']
                test_filename = os.path.basename(test_path)
                temp_path = pair['temp_path']
                temp_filename = os.path.basename(temp_path)
                txt_path = pair['annotation_path']
                
                test_img_g = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)
                temp_img_g = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)

                
                with open(txt_path, "r") as f:
                    annotation_lines = f.readlines()
                mask_g, error_g = generate_mask(test_img_g, temp_img_g, annotation_lines)

                test_img_g_bgr = cv2.cvtColor(test_img_g, cv2.COLOR_GRAY2BGR)
                for line in annotation_lines:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        x1, y1, x2, y2, cls = map(int, parts)
                        color = (0, 255, 0)  # Distinct color can be assigned per class
                        cv2.rectangle(test_img_g_bgr, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(test_img_g_bgr, str(cls), (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


                if error_g:
                    st.error(error_g)
                else:
                    colors = cfg.get_color_palette()
                    vis_mask = colors[mask_g.astype(int)]

                    c1, c2, c3, c4 = st.columns(4)
                    c11, c21, c31, c41 = st.columns(4)

                    # c1.image(test_img_g, caption=f"Test Image {test_filename}", )
                    c1.image(temp_img_g, caption=f"Ref Image {temp_filename}", )
                    c2.image(test_img_g_bgr, caption=f"Test Image {test_filename}")
                    c3.image(vis_mask, caption="Generated Mask", )

                    # c11.image(temp_img_g, caption=f"Ref Image", )
                    # c21.image(test_img_g, caption=f"Test Image")
                    # c31.image(test_img_g_bgr, caption="Bounding Box", )
                    # c41.image(vis_mask, caption="Segmentation Mask", )

                    test_img_rgb = cv2.cvtColor(test_img_g, cv2.COLOR_GRAY2RGB)
                    overlay = cv2.addWeighted(test_img_rgb, 0.2, vis_mask, 0.8, 0)
                    c4.image(overlay, caption="Overlay", )
                    # vis_label2rgb = label2rgb(mask_g, bg_label=0)
                    # c4.image(vis_label2rgb, caption="label2rgb Mask", )


# MARK: Tab 5
with tab5:
    if (img1 and img2):
        # st.header("Augmentation Preview for Dataset Samples")
        if not (input_source == "Dataset"):
            st.info("Augmentation preview is available only for Dataset mode.")
        elif 'dataset_pairs' not in st.session_state or not st.session_state['dataset_pairs']:
            st.info("No valid dataset samples found. Please scan for files in the sidebar.")
        elif 'selected_keys' not in locals() or not selected_keys:
            st.info("Select dataset samples in the sidebar to preview augmentations.")
        else:
            pairs = st.session_state['dataset_pairs']
            num_aug = st.slider("Number of augmentations per sample", 1, 6, 4)
            aug_transform = get_train_augmentations()

            for selected_key in selected_keys:
                pair = pair_options[selected_key]
                st.subheader(f"Sample: {selected_key}")

                # Load images and mask
                test_path = pair['test_path']
                temp_path = pair['temp_path']
                txt_path = pair['annotation_path']
                test_img = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)
                temp_img = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)

                with open(txt_path, "r") as f:
                    annotation_lines = f.readlines()

                mask, error = generate_mask(test_img, temp_img, annotation_lines)
                if error:
                    st.error(error)
                    continue

                # Show original
                cols = st.columns(num_aug + 1)
                colors = cfg.get_color_palette()
                vis_mask = colors[mask.astype(int)]
                test_img_rgb = cv2.cvtColor(test_img, cv2.COLOR_GRAY2RGB)
                cols[0].image(test_img_rgb, caption="Original Image")
                cols[0].image(vis_mask, caption="Original Mask")

                # Show augmentations
                for i in range(num_aug):
                    augmented = aug_transform(image=test_img_rgb, mask=mask)
                    aug_img = augmented['image']
                    aug_mask = augmented['mask']
                    aug_mask_vis = colors[aug_mask.astype(int)]
                    cols[i+1].image(aug_img, caption=f"Aug. {i+1} Image")
                    cols[i+1].image(aug_mask_vis, caption=f"Aug. {i+1} Mask")


    def show_patches_grid(patches, container, cols_per_row=None):
        num_patches = patches.shape[0]
        cols_per_row = int(np.ceil(np.sqrt(num_patches)))
        if cols_per_row < 1:
            cols_per_row = 1

        container.write(f"Extracted `{num_patches}` patches of size `256x256` with `64` pixels overlap.")

        for i in range(0, num_patches, cols_per_row):
            patch_cols = container.columns(cols_per_row)
            for j in range(cols_per_row):
                idx = i + j
                if idx < num_patches:
                    patch_img = patches[idx]
                    patch_cols[j].image(patch_img, caption=f"Patch {idx}", width="stretch")


# MARK: Tab 6
with tab6:

    if (img1 and img2):

        t6_col1, t6_col2, t6_col3 = st.columns(3)

        t6_col1.image(img1_np, caption="Input 1 (Test)")
        t6_col2.image(img2_np, caption="Input 2 (Ref)")

        # --- Add full defect mask below the first two images ---
        defect_mask = None
        vis_mask = None
        mask_patches = None
        if not (input_source == "Dataset" and 'selected_keys' in locals() and selected_keys):
            t6_col3.info("Defect mask available for Dataset mode with a selected sample.")
        else:
            pair = pair_options[selected_keys[0]]
            test_path = pair['test_path']
            temp_path = pair['temp_path']
            txt_path = pair['annotation_path']
            test_img_g = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)
            temp_img_g = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)
            with open(txt_path, "r") as f:
                annotation_lines = f.readlines()
            defect_mask, error = generate_mask(test_img_g, temp_img_g, annotation_lines)
            if error:
                t6_col3.error(error)
            else:
                colors = cfg.get_color_palette()
                vis_mask = colors[defect_mask.astype(int)]
                t6_col3.image(vis_mask, caption="Defect Mask (full)", channels="RGB")
        
        patches1 = get_patches(img1_np, patch_size=256, overlap=64)
        patches2 = get_patches(img2_np, patch_size=256, overlap=64)

        show_patches_grid(patches1, t6_col1)
        show_patches_grid(patches2, t6_col2)

        # --- Add mask patches below the full mask ---
        if vis_mask is not None:
            mask_patches = get_patches(vis_mask, patch_size=256, overlap=64)
            show_patches_grid(mask_patches, t6_col3)


# MARK: Tab 7 - Feature Explorer (All Channels)
# with tab7:
#     if not (img1 and img2):
#         st.info("Please upload images or select a pair from the dataset in the sidebar.")
#     else:
#         st.header("🔬 Feature Explorer")
#         st.caption(f"Dynamic inspection of all channels registered in `PCBFeatureBuilder`. Active experiment: `{cfg.ACTIVE_EXPERIMENT}` ({cfg.IN_CHANNELS}ch)")
#
#         enable_feature_explorer = st.toggle(
#             "Generate and display all channels", 
#             value=False, 
#             key="fe_enable_toggle",
#             help="Enable to compute and inspect all available channels. Disabled by default to save CPU resources."
#         )
#
#         if not enable_feature_explorer:
#             st.info("💡 Enable the toggle above to generate and inspect all available channels. Disabled by default to conserve CPU resources while using other tabs.")
#         else:
#             builder = PCBFeatureBuilder(img1_np, img2_np, size=cfg.IMAGE_SIZE)
#             all_channels = builder.available_channels
#
#             cols_per_row = 3
#             for i in range(0, len(all_channels), cols_per_row):
#                 batch = all_channels[i:i + cols_per_row]
#                 cols = st.columns(cols_per_row)
#                 for j, ch_name in enumerate(batch):
#                     is_active = ch_name in cfg.ACTIVE_CHANNELS
#                     badge = "🟢 In Active Preset" if is_active else "⚪ Not In Preset"
#
#                     t0 = time.time()
#                     ch_img = builder.get_channel(ch_name)
#                     calc_time = (time.time() - t0) * 1000
#
#                     with cols[j]:
#                         st.markdown(f"#### `{ch_name}`")
#                         st.caption(f"Status: **{badge}** | ⏱️ `{calc_time:.1f} ms`")
#                         st.image(ch_img, caption=f"Shape: {ch_img.shape} | max: {ch_img.max():.2f}", width="stretch")






