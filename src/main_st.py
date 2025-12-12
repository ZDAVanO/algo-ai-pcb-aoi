import streamlit as st
import torch
import segmentation_models_pytorch as smp
import os
import glob

import cv2
import numpy as np
from PIL import Image
import time

from ImageUtils import ImageUtils as iu
from input_prep import prepare_multichannel_input

from scipy.ndimage import label

import config as cfg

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


# MARK: Mask Gen Helpers
# Default paths
DEFAULT_ROOT_DIR = r"C:\Vault\GitHub\algo-ai-pcb-aoi\data\DeepPCB-master\PCBData"
DEFAULT_MASKS_DIR = r"C:\Vault\GitHub\algo-ai-pcb-aoi\data\DeepPCB-master\PCBData\masks"

def get_paths_from_txt(txt_path):
    """
    Reconstructs image paths based on the annotation file path.
    """
    folder_path = os.path.dirname(txt_path)
    filename = os.path.basename(txt_path)
    base_name = os.path.splitext(filename)[0].replace("_not", "") 
    
    group_path = os.path.dirname(folder_path)
    img_folder_name = folder_path.split(os.sep)[-1].replace('_not', '')
    img_folder = os.path.join(group_path, img_folder_name)

    test_path = os.path.join(img_folder, f"{base_name}_test.jpg")
    temp_path = os.path.join(img_folder, f"{base_name}_temp.jpg")
    
    return base_name, group_path, test_path, temp_path

def generate_mask_for_file(txt_path):
    """
    Generates a mask for a single annotation file.
    """
    base_name, group_path, test_path, temp_path = get_paths_from_txt(txt_path)

    if not os.path.exists(test_path) or not os.path.exists(temp_path):
        return None, None, None, f"Images not found: {test_path}"

    test_img = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)
    temp_img = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)

    if test_img is None or temp_img is None:
        return None, None, None, "Failed to load images via OpenCV"

    diff = cv2.absdiff(test_img, temp_img)
    _, diff_thresh = cv2.threshold(diff, 40, 255, cv2.THRESH_BINARY)

    final_mask = np.zeros_like(diff_thresh)
    
    try:
        with open(txt_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = list(map(int, line.strip().split())) 
                if len(parts) < 5: continue 
                
                x1, y1, x2, y2, defect_type = parts[:5]
                
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(test_img.shape[1], x2); y2 = min(test_img.shape[0], y2)

                roi_diff = diff_thresh[y1:y2, x1:x2]
                roi_mask = final_mask[y1:y2, x1:x2]
                
                roi_mask[roi_diff > 0] = defect_type
                final_mask[y1:y2, x1:x2] = roi_mask
                
    except Exception as e:
        return None, None, None, f"Error parsing txt: {e}"

    # # --- Додаємо фільтрацію маски через filter_thin ---
    # # Для кожного класу окремо (ігноруємо фон 0)
    # filtered_mask = np.zeros_like(final_mask)
    # for defect_type in np.unique(final_mask):
    #     if defect_type == 0:
    #         continue
    #     class_mask = (final_mask == defect_type).astype(np.uint8) * 255
    #     filtered = iu.filter_thin(class_mask, thickness=2)
    #     filtered_mask[filtered > 0] = defect_type

    # return test_img, temp_img, filtered_mask, None

    return test_img, temp_img, final_mask, None



# MARK: load_model
@st.cache_resource
def load_model(model_path):
    model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights=None,
        in_channels=6,
        classes=7, # ЗМІНА: 7 класів
        activation=None
    )
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


# MARK: filter_small_mask
def filter_small_mask(mask, min_area=25):
    labeled, num = label(mask)
    filtered = np.zeros_like(mask)
    for i in range(1, num + 1):
        if np.sum(labeled == i) >= min_area:
            filtered[labeled == i] = True
    return filtered




# MARK: highlight_changes
def highlight_changes(img1, img2, threshold=100, min_area=5, thickness=3):
    """
    Compares two images and highlights changes.
    :param img1: First image (np.ndarray or PIL.Image).
    :param img2: Second image (np.ndarray or PIL.Image).
    :param threshold: Sensitivity threshold (0-255). Lower = more noise, higher = only strong changes.
    :return: Result as np.ndarray (RGB).
    """
    # Перетворення в масиви NumPy, якщо це PIL.Image
    if isinstance(img1, Image.Image):
        img1 = np.array(img1.convert("RGB"))
    if isinstance(img2, Image.Image):
        img2 = np.array(img2.convert("RGB"))

    # Якщо зображення 2D (градації сірого), переводимо в RGB
    if img1.ndim == 2:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2RGB)
    if img2.ndim == 2:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2RGB)

    # Перевірка розмірів. Якщо різні — підганяємо друге під перше
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    arr1 = img1.astype(np.int16)
    arr2 = img2.astype(np.int16)

    diff = arr2 - arr1

    # mean_diff для RGB, інакше просто diff для grayscale
    if diff.ndim == 3:
        mean_diff = np.mean(diff, axis=2)
    else:
        mean_diff = diff

    result_base = cv2.cvtColor(img2.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    result_arr = cv2.cvtColor(result_base, cv2.COLOR_GRAY2RGB)

    blue_mask = mean_diff > threshold
    red_mask = mean_diff < -threshold

    # Видаляємо тонкі лінії
    # blue_mask = iu.filter_thin(blue_mask, thickness)
    # red_mask = iu.filter_thin(red_mask, thickness)

    blue_mask = filter_small_mask(blue_mask, min_area)
    red_mask = filter_small_mask(red_mask, min_area)

    result_arr[blue_mask] = [0, 255, 0]
    result_arr[red_mask] = [255, 0, 0]
    # other_mask = ~(blue_mask | red_mask)
    # result_arr[other_mask] = [128, 128, 128]
    return result_arr














with st.sidebar:

    col_sb_1, col_sb_2 = st.columns([1,1])
    reload_button = col_sb_1.button("Reload", 
                                    help="Reload the app",
                                    width="stretch",
                                    type="primary"
                                    )
    
    # Input Source Selection
    input_source = col_sb_2.radio("Input Source", ["Upload", "Dataset"], index=0)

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
                search_pattern = os.path.join(root_dir, "*", "*", "*.txt")
                files = glob.glob(search_pattern)
                # Фільтруємо лише ті, для яких існують обидва зображення
                valid_files = []
                for f in files:
                    _, _, test_path, temp_path = get_paths_from_txt(f)
                    if os.path.exists(test_path) and os.path.exists(temp_path):
                        valid_files.append(f)
                st.session_state['all_files'] = valid_files
                st.session_state['all_files_total'] = len(valid_files)
                st.success(f"Found {len(valid_files)} valid annotation files with both images.")
        
        if 'all_files' in st.session_state and st.session_state['all_files']:
            files = st.session_state['all_files']
            file_options = {f"{os.path.basename(os.path.dirname(os.path.dirname(f)))}/{os.path.basename(f)}": f for f in files}
            
            selected_keys = st.multiselect("Select Sample", options=list(file_options.keys()))
            if selected_keys:
                # Show preview for each selected sample
                for selected_key in selected_keys:
                    selected_txt_path = file_options[selected_key]
                    base_name, group_path, test_path, temp_path = get_paths_from_txt(selected_txt_path)
                    
                    # Перевірка тут вже не потрібна, бо всі файли валідні
                    with st.expander(f"Images for {base_name}"):
                        st.caption(f"Loaded: {base_name}")
                        img1 = Image.open(test_path)
                        img2 = Image.open(temp_path)
                        st.image([img1, img2], caption=[f"Test: {base_name}", f"Template: {base_name}"])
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
        binary_check_failed = False
        for ch_idx in range(multichannel_data.shape[2]):
            channel = multichannel_data[:, :, ch_idx]
            unique_vals = np.unique(channel)
            if not np.all(np.isin(unique_vals, [0, 1])):
                binary_check_failed = True
                main_col_in2.error(f"Channel {ch_idx} is not binary! Unique values: {unique_vals}")
        if not binary_check_failed:
            main_col_in2.success("All channels are binary masks (only 0 and 1 values).")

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
        model_files = [f for f in os.listdir('.') if f.endswith('.pth')]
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

with tab4:

    # Bulk Generation controls: always show in Dataset mode
    if input_source == "Dataset":
        output_dir = st.text_input("Output Directory", DEFAULT_MASKS_DIR)
        if 'all_files' in st.session_state and st.session_state['all_files']:
            files = st.session_state['all_files']
            valid_count = len(files)
            if st.button(f"💾 Generate & Save ALL {valid_count} Masks"):
                progress_bar = st.progress(0)
                status_text = st.empty()
                saved_count = 0
                total_files = valid_count
                for idx, txt_path in enumerate(files):
                    base_name, group_path, _, _ = get_paths_from_txt(txt_path)
                    _, _, mask, error = generate_mask_for_file(txt_path)
                    if mask is not None:
                        group_name = os.path.basename(group_path)
                        save_folder = os.path.join(output_dir, group_name)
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
            selected_txt_path = file_options[selected_key]
            st.write(f"Preview for selected sample: {selected_key}")
            test_img_g, temp_img_g, mask_g, error_g = generate_mask_for_file(selected_txt_path)
            if error_g:
                st.error(error_g)
            else:
                colors = cfg.get_color_palette()
                vis_mask = colors[mask_g.astype(int)]
                c1, c2, c3, c4 = st.columns(4)
                c1.image(test_img_g, caption="Test Image", )
                c2.image(temp_img_g, caption="Template Image", )
                c3.image(vis_mask, caption="Generated Mask", )
                test_img_rgb = cv2.cvtColor(test_img_g, cv2.COLOR_GRAY2RGB)
                overlay = cv2.addWeighted(test_img_rgb, 0.2, vis_mask, 0.8, 0)
                c4.image(overlay, caption="Overlay", )
    elif input_source == "Dataset":
        st.info("Please select a sample to preview masks.")












