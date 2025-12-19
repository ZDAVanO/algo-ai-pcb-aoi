import cv2
import numpy as np
from scipy.ndimage import label
from scipy.signal import convolve2d
from skimage.morphology import skeletonize as sk_skeletonize


# MARK: ImageUtils
class ImageUtils:


    # MARK: binarize
    @staticmethod
    def binarize(img: np.ndarray) -> np.ndarray:

        # Якщо вже бінарна маска
        unique = np.unique(img)
        if np.array_equal(unique, [0, 1]):
            # print("Image is already binary (0/1).")
            return img.astype(np.uint8)
        
        # Якщо бінарна маска 0/255 то повертаємо 0/1
        if np.array_equal(unique, [0, 255]):
            # print("Image is binary (0/255). Converting to 0/1.")
            return (img == 255).astype(np.uint8)
        
        # Якщо кольорове або не-бінарне
        if len(img.shape) == 3:
            # print("Converting color image to grayscale for binarization.")
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
        return (binary > 0).astype(np.uint8)


    # MARK: invert_binary
    @staticmethod
    def invert_binary(binary_img: np.ndarray) -> np.ndarray:
        """
        Інвертує бінарну маску 0-1.
        """
        return 1 - binary_img
    

    # MARK: mask_to_vis
    @staticmethod
    def mask_to_vis(mask: np.ndarray) -> np.ndarray:
        """
        Перетворює бінарну маску (0/1 або bool) у зображення для візуалізації (0/255, uint8).
        """
        mask_uint8 = (mask.astype(np.uint8)) * 255
        return mask_uint8
    

    # MARK: combine_masks_color
    @staticmethod
    def combine_masks_color(pos_mask: np.ndarray, neg_mask: np.ndarray) -> np.ndarray:
        """
        Створює кольорову маску для двох бінарних масок:
        зелений — позитивні зміни, червоний — негативні.
        """
        h, w = pos_mask.shape
        color_mask = np.zeros((h, w, 3), dtype=np.uint8)
        color_mask[pos_mask.astype(bool)] = [0, 255, 0]   # зелений
        color_mask[neg_mask.astype(bool)] = [255, 0, 0]   # червоний
        return color_mask


    # MARK: filter_thin
    @staticmethod
    def filter_thin(mask, thickness=3):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (thickness, thickness))
        opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        return opened.astype(bool)


    # MARK: compare_binary_images
    @staticmethod
    def compare_binary_images(img1: np.ndarray, img2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

        # Перетворення у бінарний формат (0/1)
        bin1 = ImageUtils.binarize(img1).astype(np.uint8)
        bin2 = ImageUtils.binarize(img2).astype(np.uint8)

        # Визначаємо зміни
        positive = (bin2 == 1) & (bin1 == 0)  # з'явилось
        negative = (bin2 == 0) & (bin1 == 1)  # зникло

        return positive.astype(np.uint8), negative.astype(np.uint8)
    

    # MARK: filter_thin_ignore_large
    @staticmethod
    def filter_thin_ignore_large(mask, thickness=3, min_area=100):
        """
        Видаляє тонкі елементи лише у малих зв'язаних компонентах.
        Великі компоненти залишаються без змін.
        """
        labeled, num = label(mask > 0)
        result = np.zeros_like(mask)
        for i in range(1, num + 1):
            component = (labeled == i)
            area = np.sum(component)
            if area < min_area:
                filtered = ImageUtils.filter_thin(component.astype(np.uint8) * 255, thickness)
                result[filtered > 0] = 255
            else:
                result[component] = 255

        return (result > 0).astype(np.uint8)
    

    # MARK: remove_noise_opening
    @staticmethod
    def remove_noise_opening(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        """
        Видаляє шум за допомогою морфологічного розмикання (Opening).

        Що робить:
            - Застосовує морфологічну операцію Opening (ерозія + дилатація) до маски.
            - Видаляє дрібні об'єкти та шум, зберігаючи більші структури.
            - Працює як з бінарними (0/255), так і з мультикласовими масками.

        Вхідні параметри:
            mask (np.ndarray): Вхідна маска (бінарна або мультикласова).
            kernel_size (int): Розмір квадратного ядра для морфологічної операції.
                - Менше значення — менше пригнічення шуму, більше — сильніше пригнічення (може впливати на тонкі структури).

        Повертає:
            np.ndarray: Маска з видаленим шумом.
        """
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        
        # Створюємо бінарну маску для морфології
        binary_mask = (mask > 0).astype(np.uint8) * 255
        
        # Застосовуємо розмикання (Opening)
        clean_binary = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        
        # Повертаємо класи назад (фільтруємо оригінальну маску)
        # Нормалізуємо clean_binary до 0/1 перед множенням
        return mask * (clean_binary > 0).astype(mask.dtype)


    # MARK: remove_noise_reconstruction
    @staticmethod
    def remove_noise_reconstruction(mask: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
        """
        Видаляє шум за допомогою ерозії з реконструкцією.

        Що робить:
            - Виконує ерозію для видалення дрібних об'єктів (шуму).
            - Відновлює лише ті об'єкти, які "вижили" після ерозії, зберігаючи їхню оригінальну форму.
            - На відміну від звичайного Opening, не спотворює великі об'єкти.

        Вхідні параметри:
            mask (np.ndarray): Вхідна маска (бінарна або мультикласова).
            kernel_size (int): Розмір квадратного ядра для ерозії.
                - Більше значення — сильніше пригнічення шуму, але може видалити тонкі структури.
            iterations (int): Кількість ітерацій ерозії.
                - Більше значення — сильніше пригнічення шуму.

        Повертає:
            np.ndarray: Маска з видаленим шумом, збереженням форми великих об'єктів.
        """
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        binary_mask = (mask > 0).astype(np.uint8) * 255
        
        # 1. Ерозія (створення маркерів)
        eroded = cv2.erode(binary_mask, kernel, iterations=iterations)
        
        # 2. Реконструкція через Connected Components
        # Знаходимо компоненти на ОРИГІНАЛЬНІЙ масці
        num_labels, labels = cv2.connectedComponents(binary_mask, connectivity=8)
        
        # Знаходимо, які лейбли залишилися на еродованій масці
        # labels[eroded > 0] дає нам список лейблів пікселів, що є білими на еродованій масці
        surviving_labels = np.unique(labels[eroded > 0])
        
        # Відфільтровуємо 0 (фон)
        surviving_labels = surviving_labels[surviving_labels != 0]
        
        # Створюємо маску лише з "виживших" компонентів
        reconstructed_mask = np.isin(labels, surviving_labels).astype(np.uint8) * 255
        
        return mask * (reconstructed_mask > 0).astype(mask.dtype)


    # MARK: remove_noise_geometry
    @staticmethod
    def remove_noise_geometry(mask: np.ndarray, min_area: int = 10, min_width: int = 2) -> np.ndarray:
        """
        Фільтрація за геометричними властивостями компонентів.

        Що робить:
            - Видаляє малі об'єкти (за площею) та дуже тонкі лінії (за шириною/висотою bounding box).
            - Залишає лише компоненти, що відповідають мінімальним геометричним вимогам.

        Вхідні параметри:
            mask (np.ndarray): Вхідна маска (бінарна або мультикласова).
            min_area (int): Мінімальна площа компоненти для збереження.
                - Менше значення — більше дрібних об'єктів залишиться.
            min_width (int): Мінімальна ширина або висота bounding box компоненти для збереження.
                - Менше значення — більше тонких ліній залишиться.

        Повертає:
            np.ndarray: Маска з видаленими малими та тонкими об'єктами.
        """
        binary_mask = (mask > 0).astype(np.uint8) * 255
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        
        # Створюємо маску для валідних об'єктів
        valid_mask = np.zeros_like(binary_mask)
        
        for i in range(1, num_labels): # 0 - фон
            area = stats[i, cv2.CC_STAT_AREA]
            width = stats[i, cv2.CC_STAT_WIDTH]
            height = stats[i, cv2.CC_STAT_HEIGHT]
            
            # 1. Перевірка площі
            if area < min_area:
                continue
                
            # 2. Перевірка товщини (мінімальний вимір bounding box)
            # Це груба оцінка, але працює для горизонтальних/вертикальних ліній зсуву
            if min(width, height) < min_width:
                continue
                
            valid_mask[labels == i] = 255
            
        return mask * (valid_mask > 0).astype(mask.dtype)


    # MARK: process_pcb_skeleton
    @staticmethod
    def process_pcb_skeleton(img: np.ndarray, invert=False) -> dict:

        # Бінаризація (об'єкти чорні, фон білий)
        binary = ImageUtils.binarize(img)
        if invert:
            binary = ImageUtils.invert_binary(binary)

        # Перетворення у формат Boolean для скелетизації
        binary_bool = binary > 0

        # Скелетизація (scikit-image style)
        skeleton = sk_skeletonize(binary_bool)

        # Перетворюємо назад у uint8 (0 та 255)
        skeleton_img = (skeleton * 255).astype(np.uint8)

        # Переконайтесь, що skeleton_img 2D
        if skeleton_img.ndim == 3:
            skeleton_img = skeleton_img[:, :, 0]

        # Детекція точок (endpoints, branchpoints)
        kernel = np.array([[1, 1, 1],
                           [1, 0, 1],
                           [1, 1, 1]])
        neighbors = convolve2d(skeleton_img // 255, kernel, mode='same')
        neighbors = neighbors * (skeleton_img // 255)

        endpoints = (neighbors == 1)
        branches = (neighbors > 2)

        # Кольорове зображення для візуалізації
        result_rgb = cv2.cvtColor(skeleton_img, cv2.COLOR_GRAY2RGB)
        y_end, x_end = np.where(endpoints)
        for y, x in zip(y_end, x_end):
            cv2.circle(result_rgb, (x, y), 3, (255, 0, 0), -1) # Red for endpoints
        y_br, x_br = np.where(branches)
        for y, x in zip(y_br, x_br):
            cv2.circle(result_rgb, (x, y), 3, (0, 0, 255), -1) # Blue for branches

        return {
            'binary': binary,
            'skeleton': skeleton,
            'endpoints': endpoints,
            'branches': branches,
            'result_rgb': result_rgb
        }


    # MARK: safe_zone_diff
    @staticmethod
    def safe_zone_diff(ref_img: np.ndarray, test_img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        """
        Обчислює різницю між зображеннями, ігноруючи зміни на краях (safe zone).
        - ref_img, test_img: uint8, 0/255, однакового розміру.
        - kernel_size: товщина зони краю (за замовчуванням 3).
        Повертає: float32 маску різниці [0,1], де зміни на краях ігноруються.
        """
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        # Градієнт — контури товщиною kernel_size пікселів
        edges_mask = cv2.morphologyEx(ref_img, cv2.MORPH_GRADIENT, kernel)
        # Абсолютна різниця
        diff_abs = cv2.absdiff(ref_img, test_img)
        # Вимикаємо різницю на краях
        diff_clean = cv2.subtract(diff_abs, edges_mask)
        # Масштабуємо до [0,1]
        c_diff_clean = diff_clean.astype(np.float32) / 255.0
        return c_diff_clean





