import cv2
import numpy as np
from ImageUtils import ImageUtils as iu

from skimage.metrics import structural_similarity as ssim
from skimage.feature import local_binary_pattern

def prepare_multichannel_input(test_img, 
                               ref_img, 
                               size=(640, 640)):
    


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



    



    # 1. Оригінал (бінарний)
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
    # skel_ref_res = iu.process_pcb_skeleton(ref_img, invert=True)
    # c4_skel_ref = skel_ref_res['skeleton'].astype(np.float32)
    
    # 5 & 6. Різниця
    pos_diff, neg_diff = iu.compare_binary_images(ref_img, test_img)
    # c5_diff_pos = pos_diff.astype(np.float32)
    # c6_diff_neg = neg_diff.astype(np.float32)
    c5_diff_pos = pos_diff.astype(np.float32)
    c6_diff_neg = neg_diff.astype(np.float32)





    pos_vis = iu.remove_noise_reconstruction(pos_diff, kernel_size=3, iterations=1)
    neg_vis = iu.remove_noise_reconstruction(neg_diff, kernel_size=3, iterations=1)

    c5_diff_pos = pos_vis.astype(np.float32)
    c6_diff_neg = neg_vis.astype(np.float32)




    

    # 3. SSIM Map (Це "розумна" різниця)
    # win_size має бути непарним, data_range=1.0 бо ми нормалізували
    score, diff_map = ssim(img_ref, img_test, full=True, data_range=1.0, win_size=11)

    # diff_map в SSIM: 1 - ідентично, 0 - зовсім різне. 
    # Інвертуємо, щоб дефекти світилися (були ближче до 1)
    ssim_defect_map = 1.0 - diff_map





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










    # # Збираємо в купу (H, W, C)
    # combined = np.stack([c1_test, 
    #                      c2_ref, 
    #                     #  c3_skel, 
    #                      c4_skel_ref, 
    #                      c5_diff_pos, 
    #                      c6_diff_neg
    #                      ], 
    #                      axis=-1)
    
    # Збираємо в купу (H, W, C)
    combined = np.stack([
                        # c1_test, 
                        #  c2_ref, 
                        #  c3_skel, 

                        1.0 - img_test,
                        1.0 - img_ref,

                         c5_diff_pos, 
                         c6_diff_neg,
                        #  c4_skel_ref, 

                        ssim_defect_map,
                        # c4_edges,
                        # c5_texture,



                        

                         ], 
                         axis=-1)

    return combined









