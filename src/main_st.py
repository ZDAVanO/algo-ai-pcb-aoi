import streamlit as st

import cv2
import numpy as np
from PIL import Image

from ImageUtils import ImageUtils as iu

from scipy.ndimage import label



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
    Порівнює два зображення і підсвічує зміни.
    :param img1: Перше зображення (np.ndarray або PIL.Image).
    :param img2: Друге зображення (np.ndarray або PIL.Image).
    :param threshold: Поріг чутливості (0-255). Менше число = більше шуму, більше = тільки сильні зміни.
    :return: Результат як np.ndarray (RGB).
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

tab1, tab2 = st.tabs(["Скелетизація", "Порівняння змін"])

if img1_file and img2_file:

    img1 = Image.open(img1_file)
    img2 = Image.open(img2_file)
    img1_np = np.array(img1)
    img2_np = np.array(img2)

    binary1 = iu.binarize(img1_np)
    binary2 = iu.binarize(img2_np)
    st.image(binary1, caption="Binarized Image 1")


    with tab1:
        
        processed1 = iu.process_pcb_skeleton(img1_np, invert=True)
        processed2 = iu.process_pcb_skeleton(img2_np, invert=True)

        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.image(processed1['binary'], caption="Binary Image 1", channels="GRAY")
        m_col1.image(processed1['skeleton'].astype(np.uint8) * 255, caption="Skeleton Image 1", channels="GRAY")
        m_col1.image(processed1['result_rgb'], caption="Result Image 1", channels="RGB")

        m_col2.image(processed2['binary'], caption="Binary Image 2", channels="GRAY")
        m_col2.image(processed2['skeleton'].astype(np.uint8) * 255, caption="Skeleton Image 2", channels="GRAY")
        m_col2.image(processed2['result_rgb'], caption="Result Image 2", channels="RGB")


    with tab2:

        # Додаємо числові інпути для thickness і min_area
        thickness = st.number_input("Thickness", min_value=1, max_value=20, value=3, step=1, key="thickness_tab2")
        min_area = st.number_input("Min Area", min_value=1, max_value=500, value=100, step=1, key="min_area_tab2")

        m_col1, m_col2, m_col3 = st.columns(3)

        m_col1.image(img1_np, caption="Image 1", channels="RGB")
        m_col2.image(img2_np, caption="Image 2", channels="RGB")

        
        # Порівняння та візуалізація змін
        pos, neg = iu.compare_binary_images(img1_np, img2_np)
        pos_vis = (pos * 255).astype(np.uint8)
        neg_vis = (neg * 255).astype(np.uint8)

        pos_vis = iu.filter_thin_ignore_large(pos_vis, thickness=int(thickness), min_area=int(min_area))
        # neg_vis = iu.filter_thin(neg_vis, thickness=3).astype(np.uint8) * 255
        neg_vis = iu.filter_thin_ignore_large(neg_vis, thickness=int(thickness), min_area=int(min_area))

        # m_col3.image(pos_vis, caption="Зміни", channels="RGB")
        # m_col3.image(neg_vis, caption="Зміни", channels="RGB")
        
        combined_mask = iu.combine_masks_color(neg_vis, pos_vis)
        m_col3.image(combined_mask, caption="Зміни (кольорові)", channels="RGB")










