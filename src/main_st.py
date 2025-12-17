import os
import glob
import time
import subprocess
import shutil

import cv2
import numpy as np
from PIL import Image
import torch
import streamlit as st
import segmentation_models_pytorch as smp

from ImageUtils import ImageUtils as iu
from input_prep import prepare_multichannel_input
from mask_generation import generate_mask_for_file, scan_dataset
import config as cfg

from train_lightning import create_unet_model


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# MARK: st config
st.set_page_config(
    page_title="algo-ai-pcb-aoi",
    page_icon= "🔬",
    layout="wide" # wide, centered
)

st.markdown("""
    <style>
    [data-testid=stSidebarUserContent] [data-testid=stExpanderDetails]:nth-of-type(1) [data-testid=stVerticalBlock]{
        gap: 0.15rem;
    }
    [data-testid=stExpanderDetails]:nth-of-type(1) [data-testid=stVerticalBlock]{
        gap: 0.5rem;
    }
    [data-testid=stExpanderDetails]:nth-of-type(1){
        padding: 0.75rem;
    }
    [data-testid=stMainBlockContainer]:nth-of-type(1){
        padding-left: 1rem;
        padding-right: 1rem;
    }
    
    
    .stAppDeployButton {
        display: none !important;
    }


    [data-testid=stHeader] {
        background: transparent !important;
        # opacity: 0.5;
        pointer-events: none;
    }
            
    [data-testid=stToolbar] {
        pointer-events: none;
    }

    [data-testid=stToolbar] > div {
        pointer-events: none !important;
    }

    [data-testid=stToolbar] > div * {
        pointer-events: auto;
    }


    </style>
    """,
    unsafe_allow_html=True
)



# Default paths
DEFAULT_ROOT_DIR = r"C:\Vault\GitHub\algo-ai-pcb-aoi\data\DeepPCB-master\PCBData"
DEFAULT_MASKS_DIR = r"C:\Vault\GitHub\algo-ai-pcb-aoi\data\DeepPCB-master\PCBData\masks"
CHECKPOINTS_DIR = "checkpoints"

# MARK: load_model
@st.cache_resource
def load_model(model_path):
    # model = smp.Unet(
    #     encoder_name="resnet18",
    #     encoder_weights=None,
    #     # encoder_weights="imagenet",
    #     # in_channels=6,
    #     in_channels=cfg.IN_CHANNELS,
    #     classes=len(cfg.DEFECT_CLASSES),
    #     activation=None
    # )
    model = create_unet_model()
    
    # Логіка завантаження ваг залежно від формату
    if model_path.endswith(".ckpt"):
        # Завантаження чекпоінту Lightning
        checkpoint = torch.load(model_path, map_location=DEVICE)
        state_dict = checkpoint["state_dict"]
        
        # LightningModule додає префікс "model." до ключів, якщо модель збережена як self.model
        # Видаляємо цей префікс, щоб завантажити в чистий smp.Unet
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_state_dict[k.replace("model.", "", 1)] = v
            else:
                new_state_dict[k] = v
        
        model.load_state_dict(new_state_dict)
    else:
        # Стандартне завантаження .pth
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))

    model.to(DEVICE)
    model.eval()
    return model



# MARK: sidebar
with st.sidebar:

    # col_sb_1, col_sb_2 = st.columns([1,1])
    reload_button = st.button("Reload", 
                                    help="Reload the app",
                                    # width="stretch",
                                    type="primary"
                                    )
    
    # Input Source Selection
    input_source = st.radio("Input Source", ["Upload", "Dataset"], index=0)

    img1 = None
    img2 = None
    selected_txt_path = None

    if input_source == "Upload":
        img1_file = st.file_uploader("Upload first image", type=["jpg", "jpeg", "png"])
        img2_file = st.file_uploader("Upload second image", type=["jpg", "jpeg", "png"])

        if img1_file:
            img1 = Image.open(img1_file)
            st.caption(f"Image 1 size: {img1.width} x {img1.height}")
        if img2_file:
            img2 = Image.open(img2_file)
            st.caption(f"Image 2 size: {img2.width} x {img2.height}")

    else: # Dataset
        root_dir = st.text_area("Data Root Directory", DEFAULT_ROOT_DIR)
        if st.button("🔍 Scan for Files"):
            with st.spinner("Scanning..."):
                valid_pairs = scan_dataset(root_dir, img_exts=[cfg.DATASET_IMAGE_EXTENSION])
                st.session_state['dataset_pairs'] = valid_pairs
                st.session_state['all_files_total'] = len(valid_pairs)
                st.success(f"Found {len(valid_pairs)} valid annotation files with both images.")
        
        if 'dataset_pairs' in st.session_state and st.session_state['dataset_pairs']:
            pairs = st.session_state['dataset_pairs']
            
            # Helper for display name
            def get_pair_label(p):
                parent = os.path.basename(os.path.dirname(p['txt_path']))
                return f"{parent}/{p['id']}.txt"

            pair_options = {get_pair_label(p): p for p in pairs}
            
            selected_keys = st.multiselect("Select Sample", options=list(pair_options.keys()))
            if selected_keys:
                # Show preview for each selected sample
                for selected_key in selected_keys:
                    pair = pair_options[selected_key]
                    base_name = pair['id']
                    test_path = pair['test_path']
                    temp_path = pair['temp_path']
                    
                    with st.expander(f"Images for {base_name}"):
                        # st.caption(f"Loaded: {base_name}")
                        img1 = Image.open(test_path)
                        img2 = Image.open(temp_path)

                        test_filename = os.path.basename(test_path)
                        temp_filename = os.path.basename(temp_path)

                        st.image([img1, img2], caption=[f"{test_filename}", f"{temp_filename}"])

        else:
            st.info("No valid files found. Please adjust the directory or add annotation files with corresponding images.")

    with st.expander("Legend", expanded=True):
        st.markdown(cfg.get_legend_markdown(), unsafe_allow_html=True)


    

tab1, tab2, tab3, tab4 = st.tabs(["Skeletonization", "Change Comparison", "Multichannel Input", "Mask Generator"])

if img1 and img2:

    # img1 = Image.open(img1_file)
    # img2 = Image.open(img2_file)
    img1_np = np.array(img1.convert("RGB"))
    img2_np = np.array(img2.convert("RGB"))

    binary1 = iu.binarize(img1_np)
    binary2 = iu.binarize(img2_np)
    # st.image(iu.mask_to_vis(binary1), caption="Binarized Image 1")


    # MARK: Tab 1
    with tab1:
        # Вимірюємо час скелетизації для обох зображень
        start_time_skel = time.time()
        processed1 = iu.process_pcb_skeleton(img1_np, invert=True)
        processed2 = iu.process_pcb_skeleton(img2_np, invert=True)
        elapsed_time_skel = time.time() - start_time_skel

        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.image(iu.mask_to_vis(processed1['binary']), caption="Binary Image 1", channels="GRAY")
        m_col1.image(processed1['skeleton'].astype(np.uint8) * 255, caption="Skeleton Image 1", channels="GRAY")
        m_col1.image(processed1['result_rgb'], caption="Result Image 1", channels="RGB")

        m_col2.image(iu.mask_to_vis(processed2['binary']), caption="Binary Image 2", channels="GRAY")
        m_col2.image(processed2['skeleton'].astype(np.uint8) * 255, caption="Skeleton Image 2", channels="GRAY")
        m_col2.image(processed2['result_rgb'], caption="Result Image 2", channels="RGB")

        # Вивід часу скелетизації
        st.info(f"Скелетизація виконана за {elapsed_time_skel:.3f} сек.")

    # MARK: Tab 2
    with tab2:
        col_con_1, col_con_2, col_con_3 = st.columns(3)
        # Add numeric inputs for thickness and min_area
        thickness = col_con_1.number_input("Thickness", min_value=1, max_value=20, value=3, step=1, key="thickness_tab2")
        min_area = col_con_2.number_input("Min Area", min_value=1, max_value=500, value=100, step=1, key="min_area_tab2")

        m_col1, m_col2, m_col3 = st.columns(3)

        m_col1.image(img1_np, caption="Image 1", channels="RGB")
        m_col2.image(img2_np, caption="Image 2", channels="RGB")

        if col_con_3.button("Compare Changes"):

            # Вимірюємо час порівняння змін
            start_time_cmp = time.time()
            pos, neg = iu.compare_binary_images(img1_np, img2_np)
            pos_vis = (pos * 255).astype(np.uint8)
            neg_vis = (neg * 255).astype(np.uint8)

            pos_vis = iu.filter_thin_ignore_large(pos_vis, thickness=int(thickness), min_area=int(min_area))
            # neg_vis = iu.filter_thin(neg_vis, thickness=3).astype(np.uint8) * 255
            neg_vis = iu.filter_thin_ignore_large(neg_vis, thickness=int(thickness), min_area=int(min_area))

            pos_vis = iu.mask_to_vis(pos_vis)
            neg_vis = iu.mask_to_vis(neg_vis)

            # m_col3.image(pos_vis, caption="pos_vis", channels="RGB")
            # m_col3.image(neg_vis, caption="neg_vis", channels="RGB")
            
            combined_mask = iu.combine_masks_color(pos_vis, neg_vis)
            elapsed_time_cmp = time.time() - start_time_cmp
            m_col3.image(combined_mask, caption="Changes (color)", channels="RGB")

            # Вивід часу порівняння змін
            st.info(f"Change Comparison виконано за {elapsed_time_cmp:.3f} сек.")


    # MARK: Tab 3
    with tab3:

        cols_per_row = 4

        main_col_in1, main_col_in2 = st.columns(2)

        with main_col_in1:
            col_in1, col_in2= st.columns(2)
            col_in1.image(img1_np, caption="Input 1 (Test)")
            col_in2.image(img2_np, caption="Input 2 (Ref)")
        

        # Measure execution time
        start_time = time.time()
        multichannel_data = prepare_multichannel_input(img1_np, img2_np, size=cfg.IMAGE_SIZE)
        elapsed_time = time.time() - start_time
        main_col_in2.write(f"prepare_multichannel_input - `{elapsed_time:.3f} sec`")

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
        
        main_col_in2.write(f"Output Shape: `{channels_data.shape}` (Channels, Height, Width)")
        
        num_channels = channels_data.shape[0]
        
        
        # with st.expander(f"Input Channels Visualization `prepare_multichannel_input - {elapsed_time:.3f} sec`"):
        with st.expander(f"Input Channels Visualization"):
            # Dynamically create rows
            for i in range(0, num_channels, cols_per_row):
                cols = st.columns(cols_per_row)
                for j in range(cols_per_row):
                    idx = i + j
                    if idx < num_channels:
                        # Channel data (0..1) -> (0..255)
                        # ch_img = (channels_data[idx] * 255).astype(np.uint8)
                        # ch_img = iu.mask_to_vis(channels_data[idx])
                        ch_img = channels_data[idx]
                        cols[j].image(ch_img, 
                                      caption=f"Channel {idx}", 
                                      clamp=True, 
                                      channels='GRAY', 
                                      width="stretch")

        col_model_1, col_model_2 = st.columns(2)

        # Model selection
        model_files = []
        
        # 1. Старі .pth файли в поточній папці
        if os.path.exists('.'):
            model_files.extend([f for f in os.listdir('.') if f.endswith('.pth')])
            
        # 2. Нові .ckpt файли в папці checkpoints
        if os.path.exists(CHECKPOINTS_DIR):
            ckpt_files = [os.path.join(CHECKPOINTS_DIR, f) for f in os.listdir(CHECKPOINTS_DIR) if f.endswith('.ckpt')]
            model_files.extend(ckpt_files)

        selected_model_file = col_model_1.selectbox("Select Model", ["None"] + model_files)

        if selected_model_file != "None":
            # st.subheader(f"Inference with {selected_model_file}")

            # 2. Inference
            image_tensor = torch.from_numpy(multichannel_data).float().permute(2, 0, 1)
            input_tensor = image_tensor.unsqueeze(0).to(DEVICE)

            load_start_time = time.time()
            model = load_model(selected_model_file)
            col_model_2.write(f"Model loaded in `{time.time() - load_start_time:.4f} s`")

            start_time = time.time()
            with torch.no_grad():
                output = model(input_tensor)
                # ЗМІНА: Отримуємо клас з найбільшою ймовірністю (Argmax)
                # output shape: (1, 7, H, W) -> (H, W)
                pred_mask = torch.argmax(output, dim=1).cpu().squeeze().numpy()

            col_model_2.write(f"Inference time: `{time.time() - start_time:.4f} s`")

            # 3. Visualization (Color map)
            # Створимо кольорову карту для відображення
            colors = cfg.get_color_palette()

            # Перетворюємо індекси класів у RGB картинку
            color_result = colors[pred_mask.astype(int)]

            col_res1, col_res2, col_res3, col_res4 = st.columns(4)
            col_res1.image(color_result, 
                           caption=f"Predicted Defects (Multi-class)", 
                           clamp=True,
                           channels='RGB'
                           )
            
            # Легенда
            col_res2.markdown(cfg.get_legend_markdown(), unsafe_allow_html=True)

        else:
            st.warning("Select a .pth model file in the sidebar to run inference.")

# MARK: Tab 4
with tab4:

    # Bulk Generation controls: always show in Dataset mode
    if input_source == "Dataset":
        output_dir = st.text_input("Output Directory", DEFAULT_MASKS_DIR)
        if 'dataset_pairs' in st.session_state and st.session_state['dataset_pairs']:
            pairs = st.session_state['dataset_pairs']
            valid_count = len(pairs)
            if st.button(f"💾 Generate & Save ALL {valid_count} Masks"):
                progress_bar = st.progress(0)
                status_text = st.empty()
                saved_count = 0
                total_files = valid_count
                for idx, pair in enumerate(pairs):
                    txt_path = pair['txt_path']
                    test_path = pair['test_path']
                    temp_path = pair['temp_path']
                    base_name = pair['id']

                    # --- Load images and annotation lines ---
                    test_img = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)
                    temp_img = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)
                    with open(txt_path, "r") as f:
                        annotation_lines = f.readlines()
                    mask, error = generate_mask_for_file(test_img, temp_img, annotation_lines)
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

    # Preview for selected samples (if any)
    if input_source == "Dataset" and 'selected_keys' in locals() and selected_keys:
        for selected_key in selected_keys:
            pair = pair_options[selected_key]
            st.write(f"Preview for selected sample: {selected_key}")
            # --- Load images and annotation lines ---
            test_path = pair['test_path']
            temp_path = pair['temp_path']
            txt_path = pair['txt_path']
            
            test_img_g = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)
            temp_img_g = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)
            with open(txt_path, "r") as f:
                annotation_lines = f.readlines()
            mask_g, error_g = generate_mask_for_file(test_img_g, temp_img_g, annotation_lines)
            if error_g:
                st.error(error_g)
            else:
                colors = cfg.get_color_palette()
                vis_mask = colors[mask_g.astype(int)]
                c1, c2, c3, c4 = st.columns(4)
                c1.image(test_img_g, caption=f"Test Image {test_path}", )
                c2.image(temp_img_g, caption=f"Template Image {temp_path}", )
                c3.image(vis_mask, caption="Generated Mask", )
                test_img_rgb = cv2.cvtColor(test_img_g, cv2.COLOR_GRAY2RGB)
                overlay = cv2.addWeighted(test_img_rgb, 0.2, vis_mask, 0.8, 0)
                c4.image(overlay, caption="Overlay", )
    elif input_source == "Dataset":
        st.info("Please select a sample to preview masks.")












