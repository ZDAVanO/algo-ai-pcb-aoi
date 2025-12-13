import cv2
import numpy as np
from ImageUtils import ImageUtils as iu

def prepare_multichannel_input(test_img, 
                               ref_img, 
                               size=(640, 640)):
    
    """
    Генерує багатоканальний масив із тестового та референсного зображень.
    Вхід: зображення (numpy array, grayscale/RGB)
    Вихід: numpy.ndarray (H, W, 6)
    
    Канали:
    1. Test Binary
    2. Ref Binary
    3. Test Skeleton
    4. Ref Skeleton
    5. Diff Positive
    6. Diff Negative
    """

    # Ресайз
    test_img = cv2.resize(test_img, size)
    ref_img = cv2.resize(ref_img, size)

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

    # 4. Скелет референсу
    skel_ref_res = iu.process_pcb_skeleton(ref_img, invert=True)
    c4_skel_ref = skel_ref_res['skeleton'].astype(np.float32)
    
    # 5 & 6. Різниця
    pos_diff, neg_diff = iu.compare_binary_images(ref_img, test_img)
    # c5_diff_pos = pos_diff.astype(np.float32)
    # c6_diff_neg = neg_diff.astype(np.float32)
    c5_diff_pos = neg_diff.astype(np.float32)
    c6_diff_neg = pos_diff.astype(np.float32)



    # thickness = 2
    # min_area = 105

    # pos_diff, neg_diff = iu.compare_binary_images(bin_ref, bin_test)
    
    # # pos_vis = iu.filter_thin_ignore_large(pos_diff, thickness=int(thickness), min_area=int(min_area))
    # # neg_vis = iu.filter_thin_ignore_large(neg_diff, thickness=int(thickness), min_area=int(min_area))

    # # pos_vis = iu.filter_thin(pos_diff, thickness=int(thickness))
    # # neg_vis = iu.filter_thin(neg_diff, thickness=int(thickness))

    # pos_vis = iu.remove_noise_reconstruction(pos_diff, kernel_size=3, iterations=1)
    # neg_vis = iu.remove_noise_reconstruction(neg_diff, kernel_size=3, iterations=1)

    # c5_diff_pos = pos_vis.astype(np.float32)
    # c6_diff_neg = neg_vis.astype(np.float32)


    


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
    combined = np.stack([c1_test, 
                         c2_ref, 
                        #  c3_skel, 
                         c5_diff_pos, 
                         c6_diff_neg,
                         c4_skel_ref, 
                         ], 
                         axis=-1)

    return combined









