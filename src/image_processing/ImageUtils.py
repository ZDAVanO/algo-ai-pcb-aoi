import cv2
import numpy as np
from scipy.ndimage import label
from scipy.signal import convolve2d
from skimage.morphology import skeletonize as sk_skeletonize, medial_axis
import sknw
import networkx as nx


# MARK: ImageUtils
class ImageUtils:


    # MARK: binarize
    @staticmethod
    def binarize(img: np.ndarray) -> np.ndarray:

        # If already a binary mask
        unique = np.unique(img)
        if np.array_equal(unique, [0, 1]):
            # print("Image is already binary (0/1).")
            return img.astype(np.uint8)
        
        # If binary mask 0/255, convert to 0/1
        if np.array_equal(unique, [0, 255]):
            # print("Image is binary (0/255). Converting to 0/1.")
            return (img == 255).astype(np.uint8)
        
        # If color or non-binary
        if len(img.shape) == 3:
            # print("Converting color image to grayscale for binarization.")
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
        return (binary > 0).astype(np.uint8)


    # MARK: invert_binary
    @staticmethod
    def invert_binary(binary_img: np.ndarray) -> np.ndarray:
        """
        Inverts a binary mask 0-1.
        """
        return 1 - binary_img
    

    # MARK: mask_to_vis
    @staticmethod
    def mask_to_vis(mask: np.ndarray) -> np.ndarray:
        """
        Converts a binary mask (0/1 or bool) to an image for visualization (0/255, uint8).
        """
        mask_uint8 = (mask.astype(np.uint8)) * 255
        return mask_uint8
    

    # MARK: combine_masks_color
    @staticmethod
    def combine_masks_color(pos_mask: np.ndarray, neg_mask: np.ndarray) -> np.ndarray:
        """
        Creates a color mask for two binary masks:
        green — positive changes, red — negative.
        """
        h, w = pos_mask.shape
        color_mask = np.zeros((h, w, 3), dtype=np.uint8)
        color_mask[pos_mask.astype(bool)] = [0, 255, 0]   # green
        color_mask[neg_mask.astype(bool)] = [255, 0, 0]   # red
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

        # Convert to binary format (0/1)
        bin1 = ImageUtils.binarize(img1).astype(np.uint8)
        bin2 = ImageUtils.binarize(img2).astype(np.uint8)

        # Determine changes
        positive = (bin2 == 1) & (bin1 == 0)  # appeared
        negative = (bin2 == 0) & (bin1 == 1)  # disappeared

        return positive.astype(np.uint8), negative.astype(np.uint8)
    

    # MARK: filter_thin_ignore_large
    @staticmethod
    def filter_thin_ignore_large(mask, thickness=3, min_area=100):
        """
        Removes thin elements only in small connected components.
        Large components remain unchanged.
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
        Removes noise using morphological opening.

        What it does:
            - Applies morphological Opening (erosion + dilation) to the mask.
            - Removes small objects and noise, preserving larger structures.
            - Works with both binary (0/255) and multiclass masks.

        Parameters:
            mask (np.ndarray): Input mask (binary or multiclass).
            kernel_size (int): Size of the square kernel for the morphological operation.
                - Smaller value — less noise suppression, larger — stronger suppression (may affect thin structures).

        Returns:
            np.ndarray: Mask with noise removed.
        """
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        
        # Create binary mask for morphology
        binary_mask = (mask > 0).astype(np.uint8) * 255
        
        # Apply opening
        clean_binary = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        
        # Restore classes (filter original mask)
        # Normalize clean_binary to 0/1 before multiplying
        return mask * (clean_binary > 0).astype(mask.dtype)


    # MARK: remove_noise_reconstruction
    @staticmethod
    def remove_noise_reconstruction(mask: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
        """
        Removes noise using erosion with reconstruction.

        What it does:
            - Performs erosion to remove small objects (noise).
            - Restores only those objects that "survived" erosion, preserving their original shape.
            - Unlike standard Opening, does not distort large objects.

        Parameters:
            mask (np.ndarray): Input mask (binary or multiclass).
            kernel_size (int): Size of the square kernel for erosion.
                - Larger value — stronger noise suppression, but may remove thin structures.
            iterations (int): Number of erosion iterations.
                - Larger value — stronger noise suppression.

        Returns:
            np.ndarray: Mask with noise removed, preserving the shape of large objects.
        """
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        binary_mask = (mask > 0).astype(np.uint8) * 255
        
        # 1. Erosion (marker creation)
        eroded = cv2.erode(binary_mask, kernel, iterations=iterations)
        
        # 2. Reconstruction via Connected Components
        # Find components on the ORIGINAL mask
        num_labels, labels = cv2.connectedComponents(binary_mask, connectivity=8)
        
        # Find which labels survived on the eroded mask
        # labels[eroded > 0] gives us the list of labels of pixels that are white on the eroded mask
        surviving_labels = np.unique(labels[eroded > 0])
        
        # Filter out 0 (background)
        surviving_labels = surviving_labels[surviving_labels != 0]
        
        # Create mask only from "surviving" components
        reconstructed_mask = np.isin(labels, surviving_labels).astype(np.uint8) * 255
        
        return mask * (reconstructed_mask > 0).astype(mask.dtype)


    # MARK: remove_noise_geometry
    @staticmethod
    def remove_noise_geometry(mask: np.ndarray, min_area: int = 10, min_width: int = 2) -> np.ndarray:
        """
        Filtering by geometric properties of components.

        What it does:
            - Removes small objects (by area) and very thin lines (by width/height of bounding box).
            - Keeps only components that meet minimum geometric requirements.

        Parameters:
            mask (np.ndarray): Input mask (binary or multiclass).
            min_area (int): Minimum component area to keep.
                - Smaller value — more small objects will remain.
            min_width (int): Minimum width or height of bounding box to keep.
                - Smaller value — more thin lines will remain.

        Returns:
            np.ndarray: Mask with small and thin objects removed.
        """
        binary_mask = (mask > 0).astype(np.uint8) * 255
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        
        # Create mask for valid objects
        valid_mask = np.zeros_like(binary_mask)
        
        for i in range(1, num_labels): # 0 - background
            area = stats[i, cv2.CC_STAT_AREA]
            width = stats[i, cv2.CC_STAT_WIDTH]
            height = stats[i, cv2.CC_STAT_HEIGHT]
            
            # 1. Area check
            if area < min_area:
                continue
                
            # 2. Thickness check (minimum bounding box dimension)
            # This is a rough estimate, but works for horizontal/vertical shift lines
            if min(width, height) < min_width:
                continue
                
            valid_mask[labels == i] = 255
            
        return mask * (valid_mask > 0).astype(mask.dtype)


    # MARK: process_pcb_skeleton
    @staticmethod
    def process_pcb_skeleton(img: np.ndarray, invert=False) -> dict:

        # Binarization (objects black, background white)
        binary = ImageUtils.binarize(img)
        if invert:
            binary = ImageUtils.invert_binary(binary)

        # Convert to Boolean format for skeletonization
        binary_bool = binary > 0

        # Skeletonization (scikit-image style)
        skeleton = sk_skeletonize(binary_bool)

        # Convert back to uint8 (0 and 255)
        skeleton_img = (skeleton * 255).astype(np.uint8)

        # Ensure skeleton_img is 2D
        if skeleton_img.ndim == 3:
            skeleton_img = skeleton_img[:, :, 0]

        # Detect points (endpoints, branchpoints)
        kernel = np.array([[1, 1, 1],
                           [1, 0, 1],
                           [1, 1, 1]])
        neighbors = convolve2d(skeleton_img // 255, kernel, mode='same')
        neighbors = neighbors * (skeleton_img // 255)

        endpoints = (neighbors == 1)
        branches = (neighbors > 2)

        # Color image for visualization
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
        Computes the difference between images, ignoring changes at the edges (safe zone).
        - ref_img, test_img: uint8, 0/255, same size.
        - kernel_size: thickness of the edge zone (default 3).
        Returns: float32 difference mask [0,1], where changes at the edges are ignored.
        """
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        # Gradient — contours with thickness kernel_size pixels
        edges_mask = cv2.morphologyEx(ref_img, cv2.MORPH_GRADIENT, kernel)
        # Absolute difference
        diff_abs = cv2.absdiff(ref_img, test_img)
        # Disable difference at the edges
        diff_clean = cv2.subtract(diff_abs, edges_mask)
        # Scale to [0,1]
        c_diff_clean = diff_clean.astype(np.float32) / 255.0
        return c_diff_clean


    # MARK: local_correlation_analysis
    @staticmethod
    def local_correlation_analysis(img1: np.ndarray, img2: np.ndarray, win_size: int = 9, search_range: int = 2) -> np.ndarray:
        """
        Computes a local correlation map between two images, robust to small shifts.
        Uses a stabilized local NCC formula to avoid noise in flat areas.
        """
        # Ensure float32 and [0, 1] range
        f1 = img1.astype(np.float32) / 255.0 if img1.max() > 1.0 else img1.astype(np.float32)
        f2 = img2.astype(np.float32) / 255.0 if img2.max() > 1.0 else img2.astype(np.float32)
        
        # Stability constants (prevent division by zero and noisy results in flat areas)
        C = 1e-3 
        
        # Precompute stats for img1
        mu1 = cv2.blur(f1, (win_size, win_size))
        mu11 = cv2.blur(f1*f1, (win_size, win_size))
        sig1 = np.sqrt(np.maximum(0, mu11 - mu1*mu1))
        
        # Precompute stats for img2 (base)
        mu2_all = cv2.blur(f2, (win_size, win_size))
        mu22_all = cv2.blur(f2*f2, (win_size, win_size))
        
        h, w = f1.shape
        best_corr = np.zeros((h, w), dtype=np.float32)
        
        for dy in range(-search_range, search_range + 1):
            for dx in range(-search_range, search_range + 1):
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                
                # Instead of re-blurring shifted image, we shift the blurred image
                # mu2 and mu22 are invariant to shift then blur vs blur then shift (mostly, except edges)
                mu2 = cv2.warpAffine(mu2_all, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
                mu22 = cv2.warpAffine(mu22_all, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
                
                # f2_s is still needed for the joint stat mu12
                f2_s = cv2.warpAffine(f2, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
                mu12 = cv2.blur(f1*f2_s, (win_size, win_size))
                
                sig2 = np.sqrt(np.maximum(0, mu22 - mu2*mu2))
                
                # Robust Normalized Cross-Correlation
                cov = mu12 - mu1*mu2
                corr = (cov + C) / (sig1 * sig2 + C)
                
                # Mean similarity factor
                mean_sim = (2 * mu1 * mu2 + C) / (mu1**2 + mu2**2 + C)
                
                combined_sim = np.clip(corr * mean_sim, 0, 1.0)
                best_corr = np.maximum(best_corr, combined_sim)
                
        return 1.0 - best_corr


