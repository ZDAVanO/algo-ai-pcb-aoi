import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os
import glob

# Налаштування сторінки
st.set_page_config(page_title="Mask Viewer", page_icon="🎨", layout="wide")

st.title("🎨 PCB Mask Viewer (Multi-class)")
st.markdown("Цей інструмент дозволяє переглядати маски, де значення пікселів відповідають класам (0-6), а не яскравості.")

# Шлях до папки з масками (за замовчуванням)
DEFAULT_MASK_DIR = r"C:\Vault\GitHub\algo-ai-pcb-aoi\data\DeepPCB-master\PCBData\masks_2"

# --- ФУНКЦІЇ ---

def colorize_mask(mask_np):
    """
    Перетворює маску з індексами класів (0-6) у кольорове RGB зображення.
    """
    # Палітра кольорів (R, G, B)
    colors = np.array([
        [0, 0, 0],       # 0: Background (Black)
        [255, 0, 0],     # 1: Open (Red)
        [0, 255, 0],     # 2: Short (Green)
        [0, 0, 255],     # 3: Mouse bite (Blue)
        [255, 255, 0],   # 4: Spur (Yellow)
        [0, 255, 255],   # 5: Copper (Cyan)
        [255, 0, 255]    # 6: Pin-hole (Magenta)
    ], dtype=np.uint8)

    # Якщо в масці є значення > 6, це помилка або сміття, обрізаємо
    mask_safe = np.clip(mask_np, 0, 6)
    
    # Магія NumPy: використовуємо значення пікселя як індекс у масиві кольорів
    color_img = colors[mask_safe]
    return color_img

def get_class_stats(mask_np):
    """Рахує кількість пікселів кожного класу."""
    unique, counts = np.unique(mask_np, return_counts=True)
    stats = dict(zip(unique, counts))
    return stats

# --- ІНТЕРФЕЙС ---

# Вибір джерела
source_option = st.radio("Джерело зображення:", ["Завантажити файл", "Вибрати з папки"])

mask_image = None
filename = ""

if source_option == "Завантажити файл":
    uploaded_file = st.file_uploader("Завантажте PNG маску", type=["png", "jpg", "bmp"])
    if uploaded_file is not None:
        # Читаємо файл у байти, потім декодуємо OpenCV
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        mask_image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
        filename = uploaded_file.name

elif source_option == "Вибрати з папки":
    if os.path.exists(DEFAULT_MASK_DIR):
        # Шукаємо всі png файли рекурсивно або в корені
        files = glob.glob(os.path.join(DEFAULT_MASK_DIR, "**", "*.png"), recursive=True)
        if not files:
            st.warning(f"У папці {DEFAULT_MASK_DIR} не знайдено .png файлів.")
        else:
            # Скорочуємо шляхи для зручності вибору
            short_names = [os.path.relpath(p, DEFAULT_MASK_DIR) for p in files]
            selected_short = st.selectbox("Оберіть файл:", short_names)
            
            if selected_short:
                full_path = os.path.join(DEFAULT_MASK_DIR, selected_short)
                mask_image = cv2.imread(full_path, cv2.IMREAD_GRAYSCALE)
                filename = selected_short
    else:
        st.error(f"Папка {DEFAULT_MASK_DIR} не існує. Перевірте шлях у коді.")

# --- ВІДОБРАЖЕННЯ ---

if mask_image is not None:
    col1, col2 = st.columns([3, 1])

    with col1:
        st.subheader(f"Перегляд: {filename}")
        
        # 1. Оригінальна маска (як бачить комп'ютер - майже чорна)
        # st.image(mask_image, caption="Raw Mask (Gray)", width=300) 
        
        # 2. Розфарбована маска
        colored_mask = colorize_mask(mask_image)
        # Збільшуємо зображення для кращого перегляду пікселів
        st.image(colored_mask, caption="Colorized Mask (Class Visualization)", use_container_width=True, clamp=True, channels="RGB")

    with col2:
        st.subheader("Статистика класів")
        stats = get_class_stats(mask_image)
        
        # Легенда
        legend_html = """
        <style>
        .legend-item { display: flex; align_items: center; margin-bottom: 5px; }
        .box { width: 20px; height: 20px; margin-right: 10px; border: 1px solid #ccc; }
        </style>
        <div>
        """
        
        class_names = {
            0: ("Background", "black"),
            1: ("Open", "red"),
            2: ("Short", "green"),
            3: ("Mouse bite", "blue"),
            4: ("Spur", "yellow"),
            5: ("Copper", "cyan"),
            6: ("Pin-hole", "magenta")
        }

        found_defects = False
        for cls_idx, (name, color) in class_names.items():
            count = stats.get(cls_idx, 0)
            if count > 0:
                legend_html += f"""
                <div class="legend-item">
                    <div class="box" style="background-color: {color};"></div>
                    <b>{name} ({cls_idx}):</b> &nbsp; {count} px
                </div>
                """
                if cls_idx > 0: found_defects = True
        
        legend_html += "</div>"
        st.markdown(legend_html, unsafe_allow_html=True)

        if not found_defects:
            st.info("На цьому зображенні знайдено лише фон (клас 0).")
        else:
            st.success("Знайдено дефекти!")

        st.divider()
        st.write("Raw values present:", list(stats.keys()))

else:
    st.info("Завантажте зображення або оберіть файл для перегляду.")