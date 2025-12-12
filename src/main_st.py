import streamlit as st
import torch
import segmentation_models_pytorch as smp
import os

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
    reload_button = st.button("Reload", 
                                    help="Reload the app",
                                    width="stretch",
                                    # type="primary"
                                    )
    
    img1_file = st.file_uploader("Upload first image", type=["jpg", "jpeg", "png"])
    img2_file = st.file_uploader("Upload second image", type=["jpg", "jpeg", "png"])

    # Model selection
    model_files = [f for f in os.listdir('.') if f.endswith('.pth')]
    selected_model_file = st.selectbox("Select Model", ["None"] + model_files)

    # Show image sizes below upload fields
    if img1_file:
        img1_tmp = Image.open(img1_file)
        st.caption(f"Image 1 size: {img1_tmp.width} x {img1_tmp.height}")
    if img2_file:
        img2_tmp = Image.open(img2_file)
        st.caption(f"Image 2 size: {img2_tmp.width} x {img2_tmp.height}")

tab1, tab2, tab3 = st.tabs(["Skeletonization", "Change Comparison", "Multichannel Input"])

if img1_file and img2_file:

    img1 = Image.open(img1_file)
    img2 = Image.open(img2_file)
    img1_np = np.array(img1)
    img2_np = np.array(img2)

    binary1 = iu.binarize(img1_np)
    binary2 = iu.binarize(img2_np)
    # st.image(iu.mask_to_vis(binary1), caption="Binarized Image 1")


    with tab1:
        
        processed1 = iu.process_pcb_skeleton(img1_np, invert=True)
        processed2 = iu.process_pcb_skeleton(img2_np, invert=True)

        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.image(iu.mask_to_vis(processed1['binary']), caption="Binary Image 1", channels="GRAY")
        m_col1.image(processed1['skeleton'].astype(np.uint8) * 255, caption="Skeleton Image 1", channels="GRAY")
        m_col1.image(processed1['result_rgb'], caption="Result Image 1", channels="RGB")

        m_col2.image(iu.mask_to_vis(processed2['binary']), caption="Binary Image 2", channels="GRAY")
        m_col2.image(processed2['skeleton'].astype(np.uint8) * 255, caption="Skeleton Image 2", channels="GRAY")
        m_col2.image(processed2['result_rgb'], caption="Result Image 2", channels="RGB")








    with tab2:

        # Add numeric inputs for thickness and min_area
        thickness = st.number_input("Thickness", min_value=1, max_value=20, value=3, step=1, key="thickness_tab2")
        min_area = st.number_input("Min Area", min_value=1, max_value=500, value=100, step=1, key="min_area_tab2")

        m_col1, m_col2, m_col3 = st.columns(3)

        m_col1.image(img1_np, caption="Image 1", channels="RGB")
        m_col2.image(img2_np, caption="Image 2", channels="RGB")

        # Comparison and visualization of changes
        pos, neg = iu.compare_binary_images(img1_np, img2_np)
        pos_vis = (pos * 255).astype(np.uint8)
        neg_vis = (neg * 255).astype(np.uint8)

        pos_vis = iu.filter_thin_ignore_large(pos_vis, thickness=int(thickness), min_area=int(1000))
        # neg_vis = iu.filter_thin(neg_vis, thickness=3).astype(np.uint8) * 255
        neg_vis = iu.filter_thin_ignore_large(neg_vis, thickness=int(thickness), min_area=int(1000))

        pos_vis = iu.mask_to_vis(pos_vis)
        neg_vis = iu.mask_to_vis(neg_vis)

        # m_col3.image(pos_vis, caption="pos_vis", channels="RGB")
        # m_col3.image(neg_vis, caption="neg_vis", channels="RGB")
        
        combined_mask = iu.combine_masks_color(pos_vis, neg_vis)
        m_col3.image(combined_mask, caption="Changes (color)", channels="RGB")





    with tab3:

        cols_per_row = 4

        col_in1, col_in2, col_in3, col_in4 = st.columns(4)
        col_in1.image(img1_np, caption="Input 1 (Test)")
        col_in2.image(img2_np, caption="Input 2 (Ref)")
        

        # Measure execution time
        start_time = time.time()
        multichannel_data = prepare_multichannel_input(img1_np, img2_np, size=cfg.IMAGE_SIZE)
        elapsed_time = time.time() - start_time
        col_in3.write(f"prepare_multichannel_input - `{elapsed_time:.3f} sec`")

        # Check if channels are binary
        binary_check_failed = False
        for ch_idx in range(multichannel_data.shape[2]):
            channel = multichannel_data[:, :, ch_idx]
            unique_vals = np.unique(channel)
            if not np.all(np.isin(unique_vals, [0, 1])):
                binary_check_failed = True
                st.error(f"Channel {ch_idx} is not binary! Unique values: {unique_vals}")
        if not binary_check_failed:
            st.success("All channels are binary masks (only 0 and 1 values).")

        # Move channels to first dimension for easier iteration: (Channels, H, W)
        channels_data = np.transpose(multichannel_data, (2, 0, 1))
        
        col_in3.write(f"Output Shape: `{channels_data.shape}` (Channels, Height, Width)")
        
        num_channels = channels_data.shape[0]
        
        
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



        if selected_model_file != "None":
            st.subheader(f"Inference with {selected_model_file}")

            # 2. Inference
            image_tensor = torch.from_numpy(multichannel_data).float().permute(2, 0, 1)
            input_tensor = image_tensor.unsqueeze(0).to(DEVICE)

            load_start_time = time.time()
            model = load_model(selected_model_file)
            st.write(f"Model loaded in `{time.time() - load_start_time:.4f} s`")

            start_time = time.time()
            with torch.no_grad():
                output = model(input_tensor)
                # ЗМІНА: Отримуємо клас з найбільшою ймовірністю (Argmax)
                # output shape: (1, 7, H, W) -> (H, W)
                pred_mask = torch.argmax(output, dim=1).cpu().squeeze().numpy()

            st.write(f"Inference time: `{time.time() - start_time:.4f} s`")

            # 3. Visualization (Color map)
            # Створимо кольорову карту для відображення
            # 0: Black, 1: Red, 2: Green, 3: Blue, 4: Yellow, 5: Cyan, 6: Magenta
            colors = np.array([
                [0, 0, 0],       # 0: Background
                [255, 0, 0],     # 1: Open
                [0, 255, 0],     # 2: Short
                [0, 0, 255],     # 3: Mouse bite
                [255, 255, 0],   # 4: Spur
                [0, 255, 255],   # 5: Copper
                [255, 0, 255]    # 6: Pin-hole
            ], dtype=np.uint8)

            # Перетворюємо індекси класів у RGB картинку
            color_result = colors[pred_mask.astype(int)]

            col_res1, col_res2, col_res3, col_res4 = st.columns(4)
            col_res1.image(color_result, 
                           caption=f"Predicted Defects (Multi-class)", 
                           clamp=True,
                           channels='RGB'
                           )
            
            # Легенда
            st.markdown("""
            **Legend:**
            - <span style='color:red'>■</span> Type 1 (Open)
            - <span style='color:green'>■</span> Type 2 (Short)
            - <span style='color:blue'>■</span> Type 3 (Mouse bite)
            - <span style='color:yellow'>■</span> Type 4 (Spur)
            - <span style='color:cyan'>■</span> Type 5 (Copper)
            - <span style='color:magenta'>■</span> Type 6 (Pin-hole)
            """, unsafe_allow_html=True)

        else:
            st.warning("Select a .pth model file in the sidebar to run inference.")












