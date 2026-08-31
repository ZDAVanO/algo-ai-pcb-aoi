import cv2
import numpy as np

from .ImageUtils import ImageUtils as iu

# from skimage.metrics import structural_similarity as ssim
# from skimage.feature import local_binary_pattern
# from skimage.morphology import medial_axis


# MARK: prepare_multichannel_input
def prepare_multichannel_input(test_img, 
                               ref_img, 
                               size,
                               ):
    


    if test_img.ndim == 3:
        test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
    if ref_img.ndim == 3:
        ref_img = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)


    # Resize
    test_img = cv2.resize(test_img, size)
    ref_img = cv2.resize(ref_img, size)


    # 1. Test image (normalization 0..1)
    img_test = test_img.astype(np.float32) / 255.0
    # 2. Reference image (normalization 0..1)
    img_ref = ref_img.astype(np.float32) / 255.0



    



    # # 1. Original (binary)
    bin_test = iu.binarize(test_img)
    bin_test = iu.invert_binary(bin_test)
    c1_test = bin_test.astype(np.float32)
    
    # 2. Reference (binary)
    bin_ref = iu.binarize(ref_img)
    bin_ref = iu.invert_binary(bin_ref)
    c2_ref = bin_ref.astype(np.float32)
    






    # # 3. Skeleton of the test image
    # skel_res = iu.process_pcb_skeleton(test_img, invert=True)
    # c3_skel = skel_res['skeleton'].astype(np.float32)

    # # # 4. Skeleton of the reference image
    # skel_ref_res = iu.process_pcb_skeleton(ref_img, invert=True)
    # c4_skel_ref = skel_ref_res['skeleton'].astype(np.float32)
    


    # 5 & 6. Difference
    # pos_diff, neg_diff = iu.compare_binary_images(ref_img, test_img)
    # # c5_diff_pos = pos_diff.astype(np.float32)
    # # c6_diff_neg = neg_diff.astype(np.float32)
    # c5_diff_pos = pos_diff.astype(np.float32)
    # c6_diff_neg = neg_diff.astype(np.float32)

    # # c_diff_combined = (c5_diff_pos * 0.5) + (c6_diff_neg * 1.0)

    # # pos_diff = iu.remove_noise_reconstruction(pos_diff, kernel_size=3, iterations=1)
    # # neg_diff = iu.remove_noise_reconstruction(neg_diff, kernel_size=3, iterations=1)

    # c5_diff_pos = pos_diff.astype(np.float32)
    # c6_diff_neg = neg_diff.astype(np.float32)




    # 3. SSIM Map (This is a "smart" difference)
    # win_size must be odd, data_range=1.0 because we normalized
    # score, diff_map = ssim(img_ref, img_test, full=True, data_range=1.0, win_size=11)

    # diff_map in SSIM: 1 - identical, 0 - completely different. 
    # Invert so that defects are highlighted (closer to 1)
    # ssim_defect_map = 1.0 - diff_map

    # Limit values to [0, 1]
    # ssim_defect_map = np.clip(ssim_defect_map, 0.0, 1.0)



    # ref_img_inv = cv2.bitwise_not(ref_img)
    
    # Calculate for the REFERENCE
    # dist_ref shows the structure and thickness of the tracks
    # dist_ref = cv2.distanceTransform((bin_ref * 255), cv2.DIST_L2, 5)
    # dist_test = cv2.distanceTransform((bin_test * 255), cv2.DIST_L2, 5)
    
    # Normalize to 0..1
    # c_dist = cv2.normalize(dist_ref, None, 0, 1.0, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    # c_dist = np.zeros_like(dist_ref, dtype=np.float32)
    # c_dist_test = cv2.normalize(dist_test, None, 0, 1.0, cv2.NORM_MINMAX, dtype=cv2.CV_32F)



    # # Create a "safe zone" mask at the edges
    kernel = np.ones((3,3), np.uint8)
    # # Gradient - contours with a thickness of 3 pixels
    edges_mask = cv2.morphologyEx(ref_img, cv2.MORPH_GRADIENT, kernel)

    # # # Calculate the absolute difference
    # # diff_abs = cv2.absdiff(ref_img, test_img)

    # # # "Disable" the difference where it falls on the edges (remove ghosting)
    # # # That is, if the difference lies on the edge of the track - we ignore it
    # # diff_clean = cv2.subtract(diff_abs, edges_mask) 

    # # # diff_clean = iu.remove_noise_reconstruction(diff_clean, kernel_size=3, iterations=2)

    # # c_diff_clean = diff_clean.astype(np.float32) / 255.0

    # # # c_diff_clean = iu.binarize(c_diff_clean).astype(np.float32)



    diff_lost = cv2.subtract(ref_img, test_img)
    diff_lost_clean = cv2.subtract(diff_lost, edges_mask)
    c_diff_lost = diff_lost_clean.astype(np.float32) / 255.0
    # c_diff_lost = cv2.normalize(c_diff_lost, None, 0, 1.0, cv2.NORM_MINMAX)

    diff_added = cv2.subtract(test_img, ref_img)
    diff_added_clean = cv2.subtract(diff_added, edges_mask)
    c_diff_added = diff_added_clean.astype(np.float32) / 255.0
    # c_diff_added = cv2.normalize(c_diff_added, None, 0, 1.0, cv2.NORM_MINMAX)
    # # c_diff_sum = c_diff_lost + c_diff_added


    # # 7. Local Correlation Analysis (Template Matching)
    # # Robust to small shifts and distortion.
    # # win_size=7 and search_range=2 (±2 pixels search neighborhood)
    c_lca_raw = iu.local_correlation_analysis(img_test, img_ref, win_size=7, search_range=2)
    
    # Noise cleaning for LCA:
    # 1. Power transform (suppresses low-intensity noise, highlights strong defects)
    c_lca = np.power(c_lca_raw, 3)
    
    # 2. Small blur to smooth things out
    c_lca = cv2.GaussianBlur(c_lca, (3, 3), 0)
    
    # 3. Final polish: Hard thresholding (cuts off faint leakage)
    c_lca[c_lca < 0.15] = 0
    
    # # 4. Remove small spatial dots using morphological opening
    # c_lca = iu.remove_noise_opening(c_lca, kernel_size=3)


    # --- New Cleaning logic for Diff channels using LCA mask ---
    # We take LCA as a guide for WHERE the defect is likely to be.
    # We dilate it to have a "safety margin" (radius).
    lca_mask = (c_lca > 0).astype(np.uint8)
    kernel_dilation = np.ones((5, 5), np.uint8) 
    lca_mask_dilated = cv2.dilate(lca_mask, kernel_dilation, iterations=1).astype(np.float32)

    # Apply the mask: only keep differences where LCA also found something (within radius)
    c_diff_lost_lca = c_diff_lost * lca_mask_dilated
    c_diff_added_lca = c_diff_added * lca_mask_dilated



    c_diff_lost_lca = iu.remove_noise_opening(c_diff_lost_lca, kernel_size=3)
    c_diff_added_lca = iu.remove_noise_opening(c_diff_added_lca, kernel_size=3)






    # Check that all channels are normalized (maximum does not exceed 1.0)
    channels = [
        c1_test,
        c2_ref,
        
        # c_diff_lost,
        # c_diff_added,
        
        # c4_skel_ref,

        # # # 7. Local Correlation Analysis (Heatmap)
        # c_lca_raw,
        # c_lca,

        # 8. Cleaned Diffs using LCA
        c_diff_lost_lca,
        c_diff_added_lca,


        # ----------------------------------------

        # c3_skel,

        # 1.0 - img_test,
        # 1.0 - img_ref,

        # c5_diff_pos,
        # c6_diff_neg,
        
        # c_diff_clean,
        
        # c_diff_sum,


        # ssim_defect_map,
        # c4_edges,
        # c5_texture,

        # c_dist,
        # c_dist_test
        # edges_mask / 255.0,
        
    ]

    for idx, channel in enumerate(channels):
        assert channel.max() <= 1.0, f"Channel {idx} max value {channel.max()} exceeds 1.0"

    # Combine into (H, W, C)
    combined = np.stack(channels, axis=-1)

    return combined









