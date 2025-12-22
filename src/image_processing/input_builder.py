import cv2
import numpy as np

from .ImageUtils import ImageUtils as iu

from skimage.metrics import structural_similarity as ssim
from skimage.feature import local_binary_pattern

# MARK: prepare_multichannel_input
def prepare_multichannel_input(test_img, 
                               ref_img, 
                               size,
                               ):
    


    if test_img.ndim == 3:
        test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
    if ref_img.ndim == 3:
        ref_img = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)


    # Ресайз
    test_img = cv2.resize(test_img, size)
    ref_img = cv2.resize(ref_img, size)


    # 1. Тестове зображення (нормалізація 0..1)
    img_test = test_img.astype(np.float32) / 255.0
    # 2. Референсне зображення (нормалізація 0..1)
    img_ref = ref_img.astype(np.float32) / 255.0



    



    # # 1. Оригінал (бінарний)
    bin_test = iu.binarize(test_img)
    bin_test = iu.invert_binary(bin_test)
    c1_test = bin_test.astype(np.float32)
    
    # 2. Референс (бінарний)
    bin_ref = iu.binarize(ref_img)
    bin_ref = iu.invert_binary(bin_ref)
    c2_ref = bin_ref.astype(np.float32)
    
    # 3. Скелет тесту
    # skel_res = iu.process_pcb_skeleton(test_img, invert=True)
    # c3_skel = skel_res['skeleton'].astype(np.float32)

    # # 4. Скелет референсу
    skel_ref_res = iu.process_pcb_skeleton(ref_img, invert=True)
    c4_skel_ref = skel_ref_res['skeleton'].astype(np.float32)
    


    # 5 & 6. Різниця
    pos_diff, neg_diff = iu.compare_binary_images(ref_img, test_img)
    # c5_diff_pos = pos_diff.astype(np.float32)
    # c6_diff_neg = neg_diff.astype(np.float32)
    c5_diff_pos = pos_diff.astype(np.float32)
    c6_diff_neg = neg_diff.astype(np.float32)

    # c_diff_combined = (c5_diff_pos * 0.5) + (c6_diff_neg * 1.0)

    # pos_diff = iu.remove_noise_reconstruction(pos_diff, kernel_size=3, iterations=1)
    # neg_diff = iu.remove_noise_reconstruction(neg_diff, kernel_size=3, iterations=1)

    c5_diff_pos = pos_diff.astype(np.float32)
    c6_diff_neg = neg_diff.astype(np.float32)




    # 3. SSIM Map (Це "розумна" різниця)
    # win_size має бути непарним, data_range=1.0 бо ми нормалізували
    score, diff_map = ssim(img_ref, img_test, full=True, data_range=1.0, win_size=11)

    # diff_map в SSIM: 1 - ідентично, 0 - зовсім різне. 
    # Інвертуємо, щоб дефекти світилися (були ближче до 1)
    ssim_defect_map = 1.0 - diff_map

    # Обмежуємо значення до [0, 1]
    ssim_defect_map = np.clip(ssim_defect_map, 0.0, 1.0)




    # # --- КАНАЛ 4: Edge Difference (Геометрична увага) ---
    # # Використовуємо Лапласіан для виділення країв
    # edge_test = cv2.Laplacian(test_img, cv2.CV_32F)
    # edge_ref = cv2.Laplacian(ref_img, cv2.CV_32F)
    # # Абсолютна різниця країв
    # diff_edges = np.abs(edge_test - edge_ref)
    # # Нормалізуємо в 0..1
    # c4_edges = diff_edges / (diff_edges.max() + 1e-6)



    # # --- КАНАЛ 5: Texture Difference (Текстурна увага) ---
    # # LBP (Local Binary Patterns) - класика для текстур
    # radius = 1
    # n_points = 8 * radius
    # lbp_test = local_binary_pattern(test_img, n_points, radius, method='uniform')
    # lbp_ref = local_binary_pattern(ref_img, n_points, radius, method='uniform')
    
    # diff_lbp = np.abs(lbp_test - lbp_ref)
    # # Нормалізуємо LBP (значення можуть бути великими)
    # c5_texture = diff_lbp / (diff_lbp.max() + 1e-6)


    # ref_img_inv = cv2.bitwise_not(ref_img)
    
    # Рахуємо для РЕФЕРЕНСУ
    # dist_ref показує структуру та товщину доріжок
    dist_ref = cv2.distanceTransform((bin_ref * 255), cv2.DIST_L2, 5)
    # Нормалізація в 0..1
    c_dist = cv2.normalize(dist_ref, None, 0, 1.0, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    # c_dist = np.zeros_like(dist_ref, dtype=np.float32)



    # Створюємо маску "безпечної зони" на краях
    kernel = np.ones((3,3), np.uint8)
    # Градієнт - це власне контури товщиною 3 пікселі
    edges_mask = cv2.morphologyEx(ref_img, cv2.MORPH_GRADIENT, kernel)

    # Рахуємо звичайну різницю
    diff_abs = cv2.absdiff(ref_img, test_img)

    # "Вимикаємо" різницю там, де вона потрапляє на краї (прибираємо ghosting)
    # Тобто, якщо різниця лежить на краю доріжки - ми її ігноруємо
    diff_clean = cv2.subtract(diff_abs, edges_mask) 

    # diff_clean = iu.remove_noise_reconstruction(diff_clean, kernel_size=3, iterations=2)

    c_diff_clean = diff_clean.astype(np.float32) / 255.0

    # c_diff_clean = iu.binarize(c_diff_clean).astype(np.float32)



    diff_lost = cv2.subtract(ref_img, test_img)
    diff_lost_clean = cv2.subtract(diff_lost, edges_mask)
    c_diff_lost = diff_lost_clean.astype(np.float32) / 255.0
    # c_diff_lost = cv2.normalize(c_diff_lost, None, 0, 1.0, cv2.NORM_MINMAX)

    diff_added = cv2.subtract(test_img, ref_img)
    diff_added_clean = cv2.subtract(diff_added, edges_mask)
    c_diff_added = diff_added_clean.astype(np.float32) / 255.0
    # c_diff_added = cv2.normalize(c_diff_added, None, 0, 1.0, cv2.NORM_MINMAX)
    # c_diff_sum = c_diff_lost + c_diff_added



    # Перевірка, що всі канали нормалізовані (максимум не більше 1.0)
    channels = [
        c1_test,
        c2_ref,
        
        # c3_skel,

        # 1.0 - img_test,
        # 1.0 - img_ref,

        # c5_diff_pos,
        # c6_diff_neg,
        
        # c_diff_clean,
        
        # c_diff_sum,
        c_diff_lost,
        c_diff_added,
        
        c4_skel_ref,

        # ssim_defect_map,
        # c4_edges,
        # c5_texture,

        c_dist,
        # edges_mask / 255.0,

        
        
    ]

    for idx, channel in enumerate(channels):
        assert channel.max() <= 1.0, f"Channel {idx} max value {channel.max()} exceeds 1.0"

    # Збираємо в купу (H, W, C)
    combined = np.stack(channels, axis=-1)

    return combined









