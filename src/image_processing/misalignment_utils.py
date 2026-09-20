import cv2
import numpy as np


def get_affine_matrix(
    center: tuple[float, float],
    dx: float = 0.0,
    dy: float = 0.0,
    angle_deg: float = 0.0,
    scale: float = 1.0,
) -> np.ndarray:
    """
    Computes a 2x3 affine transformation matrix for combined rotation, scaling, and translation.
    Rotation is performed around the provided center coordinates.
    """
    # Get rotation + scale matrix around center
    m_rot = cv2.getRotationMatrix2D(center, angle_deg, scale)
    # Add translation component
    m_rot[0, 2] += dx
    m_rot[1, 2] += dy
    return m_rot


def apply_misalignment(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    dx: float = 0.0,
    dy: float = 0.0,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    img_interpolation: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_REPLICATE,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Applies controlled geometric misalignment (shift, rotation, scale) to an image
    and optionally to its corresponding ground-truth segmentation mask.

    Parameters:
        image: np.ndarray (H, W) or (H, W, C)
        mask: np.ndarray (H, W) or None (interpolated with INTER_NEAREST to preserve class labels)
        dx: Translation along X-axis in pixels (+ is right, - is left)
        dy: Translation along Y-axis in pixels (+ is down, - is up)
        angle_deg: Rotation angle in degrees (+ is counter-clockwise)
        scale: Scaling factor (default 1.0)
        img_interpolation: Interpolation flag for image (e.g. cv2.INTER_LINEAR or cv2.INTER_NEAREST)
        border_mode: OpenCV border mode (cv2.BORDER_REPLICATE, cv2.BORDER_CONSTANT, etc.)

    Returns:
        transformed_image, transformed_mask
    """
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = get_affine_matrix(center, dx=dx, dy=dy, angle_deg=angle_deg, scale=scale)

    transformed_image = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=img_interpolation,
        borderMode=border_mode,
    )

    transformed_mask = None
    if mask is not None:
        # Mask must ALWAYS use INTER_NEAREST to avoid creating interpolated intermediate class IDs
        transformed_mask = cv2.warpAffine(
            mask,
            matrix,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    return transformed_image, transformed_mask


def estimate_phase_correlation(
    ref_img: np.ndarray,
    test_img: np.ndarray,
    window_hann: bool = True,
) -> tuple[float, float, float]:
    """
    Estimates global subpixel translation between ref_img and test_img using Fourier Phase Correlation.

    Returns:
        (dx, dy, response):
            dx, dy: Estimated displacement of test_img relative to ref_img in pixels.
                    Positive dx means test is shifted to the right relative to ref.
                    To compensate (align test back to ref), shift test by (-dx, -dy).
            response: Peak correlation confidence [0..1].
    """
    # Ensure float32 grayscale
    if ref_img.ndim == 3:
        ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    else:
        ref_gray = ref_img

    if test_img.ndim == 3:
        test_gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
    else:
        test_gray = test_img

    f_ref = ref_gray.astype(np.float32)
    f_test = test_gray.astype(np.float32)

    # Optional Hanning window to reduce spectral leakage at borders
    if window_hann:
        h, w = f_ref.shape
        hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
        shift, response = cv2.phaseCorrelate(f_ref, f_test, hann)
    else:
        shift, response = cv2.phaseCorrelate(f_ref, f_test)

    dx, dy = shift
    return float(dx), float(dy), float(response)


def compensate_translation(
    image: np.ndarray,
    dx: float,
    dy: float,
    interpolation: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_REPLICATE,
) -> np.ndarray:
    """
    Compensates a translation shift (dx, dy) on an image by shifting it back by (-dx, -dy).
    """
    h, w = image.shape[:2]
    matrix = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(image, matrix, (w, h), flags=interpolation, borderMode=border_mode)

