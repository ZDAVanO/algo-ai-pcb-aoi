import os
import time

import cv2
import numpy as np
from PIL import Image
import torch
import streamlit as st

import config as cfg
from image_processing.ImageUtils import ImageUtils as iu
from image_processing.input_builder import prepare_multichannel_input
from image_processing.mask_generator import generate_mask
from model_setup import create_unet_model, get_train_augmentations
from datasets import DeepPCBDataset

# from skimage.color import label2rgb

import math
from skimage.metrics import structural_similarity as ssim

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




# MARK: get_patches
def get_patches(img, patch_size=256, overlap=64):
    step = patch_size - overlap
    patches = []

    for y in range(0, img.shape[0] - patch_size + 1, step):
        for x in range(0, img.shape[1] - patch_size + 1, step):
            patches.append(img[y:y+patch_size, x:x+patch_size])

    return np.array(patches)




# MARK: load_model
@st.cache_resource
def load_model(model_path):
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
                              # type="primary"
                              )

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
                # Використовуємо наш клас. stage='inference' дозволяє бачити файли без масок
                ds = DeepPCBDataset(root_dir=root_dir, stage='inference')
                
                # Зберігаємо список словників (samples) у session_state
                st.session_state['dataset_pairs'] = ds.samples

                st.success(f"Found {len(ds)} valid pairs.")
        
        if 'dataset_pairs' in st.session_state and st.session_state['dataset_pairs']:
            pairs = st.session_state['dataset_pairs']
            
            # Helper for display name
            def get_pair_label(p):
                # parent = os.path.basename(os.path.dirname(p['test_path']))
                # return f"{parent}/{p['id']}"
                return f"{p['id']}"


            # pair_options = {get_pair_label(p): p for p in pairs}
            # pair_options = {str(i + 1): p for i, p in enumerate(pairs)}
            pair_options = {f"{i + 1}: {get_pair_label(p)}": p for i, p in enumerate(pairs)}
            

            selected_keys = st.multiselect(f"Select Sample ({len(pair_options)})", options=list(pair_options.keys()))
            if selected_keys:
                last_key = selected_keys[-1]
                pair = pair_options[last_key]
                base_name = pair['id']
                test_path = pair['test_path']
                temp_path = pair['temp_path']

                img1 = Image.open(test_path)
                img2 = Image.open(temp_path)


    with st.expander("Legend", expanded=True):
        st.markdown(cfg.get_legend_markdown(), unsafe_allow_html=True)


    

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Skeletonization", 
                                            "Difference", 
                                            "Multichannel Input", 
                                            "Mask Generator", 
                                            "Augmentation Preview",
                                            "Patch Viewer",
                                            # "Tab 7",
                                            ])

# if not (img1 and img2):
#     st.info("upload/select two images to proceed.")
#     st.stop()  # Зупиняє виконання Streamlit-коду далі



if (img1 and img2):
    img1_np = np.array(img1.convert("RGB"))
    img2_np = np.array(img2.convert("RGB"))




# MARK: Tab 1
with tab1:
    # if (img1 and img2):
    if (img2):
        # Вимірюємо час скелетизації для обох зображень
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

        # Вивід часу скелетизації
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
                    st.success(f"remove_noise_opening took {elapsed_time_open:.3f} s")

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
                    cols[j].image(ch_img, 
                                caption=f"Channel {idx}", 
                                width="stretch",
                                )

        st.write(f"Output Shape: `{channels_data.shape}` (Channels, Height, Width)")

        col_model_1, col_model_2 = st.columns(2)

        # Model selection
        model_files = []
        
        # 1. Старі .pth файли в поточній папці
        if os.path.exists('.'):
            model_files.extend([f for f in os.listdir('.') if f.endswith('.pth')])
            
        # 2. Нові .ckpt файли в папці checkpoints
        if os.path.exists(cfg.CHECKPOINTS_DIR):
            ckpt_files = [os.path.join(cfg.CHECKPOINTS_DIR, f) for f in os.listdir(cfg.CHECKPOINTS_DIR) if f.endswith('.ckpt')]
            model_files.extend(ckpt_files)

        selected_model_file = st.selectbox("Select Model", ["None"] + model_files)

        if selected_model_file != "None":
            # st.subheader(f"Inference with {selected_model_file}")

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
            colors = cfg.get_color_palette()

            # Перетворюємо індекси класів у RGB картинку
            color_result = colors[pred_mask.astype(int)]

            col_res1, col_res2, col_res3, col_res4 = st.columns(4)
            col_res1.image(color_result, 
                            caption=f"Predicted Defects (Multi-class)", 
                            clamp=True,
                            channels='RGB'
                            )
            # col_res2.image(img1_np, caption=f"Input 1 (Test) ({img1_np.shape[1]}x{img1_np.shape[0]})")
            
            # # Легенда
            # col_res2.markdown(cfg.get_legend_markdown(), unsafe_allow_html=True)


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
                        color = (0, 255, 0)  # Можна зробити різні кольори для різних класів
                        cv2.rectangle(test_img_g_bgr, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(test_img_g_bgr, str(cls), (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


                if error_g:
                    st.error(error_g)
                else:
                    colors = cfg.get_color_palette()
                    vis_mask = colors[mask_g.astype(int)]

                    c1, c2, c3, c4 = st.columns(4)

                    # c1.image(test_img_g, caption=f"Test Image {test_filename}", )
                    c1.image(temp_img_g, caption=f"Ref Image {temp_filename}", )
                    c2.image(test_img_g_bgr, caption=f"Test Image {test_filename}")
                    c3.image(vis_mask, caption="Generated Mask", )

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

        # --- Додаємо повну маску дефектів під перші два зображення ---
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

        # --- Додаємо патчі маски під повною маскою ---
        if vis_mask is not None:
            mask_patches = get_patches(vis_mask, patch_size=256, overlap=64)
            show_patches_grid(mask_patches, t6_col3)


# # MARK: Tab 7
# with tab7:
#     if (img1 and img2):
#         pass






