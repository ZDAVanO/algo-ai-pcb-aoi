import cv2
import numpy as np
import config as cfg
from .ImageUtils import ImageUtils as iu

# Dynamic channel registry (populated automatically from PCBFeatureBuilder properties)


# MARK: PCBFeatureBuilder
class PCBFeatureBuilder:
    """
    Lazy Feature Builder for PCB pairs.
    Each feature/channel is computed only when requested and cached for the image pair.
    This eliminates wasted CPU time on unused complex operations (like LCA or skeletonization).
    """

    def __init__(
        self,
        test_img: np.ndarray,
        ref_img: np.ndarray,
        size: tuple[int, int] = None,
        lca_win_size: int = 7,
        lca_search_range: int = 2,
    ):
        if size is None:
            size = cfg.IMAGE_SIZE

        if test_img.ndim == 3:
            test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
        if ref_img.ndim == 3:
            ref_img = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)

        self.size = size
        self.lca_win_size = lca_win_size
        self.lca_search_range = lca_search_range
        self.test_img = cv2.resize(test_img, size)
        self.ref_img = cv2.resize(ref_img, size)
        self._cache = {}

    @property
    def img_test_norm(self) -> np.ndarray:
        if "img_test_norm" not in self._cache:
            self._cache["img_test_norm"] = self.test_img.astype(np.float32) / 255.0
        return self._cache["img_test_norm"]

    @property
    def img_ref_norm(self) -> np.ndarray:
        if "img_ref_norm" not in self._cache:
            self._cache["img_ref_norm"] = self.ref_img.astype(np.float32) / 255.0
        return self._cache["img_ref_norm"]

    # 1. Test image (binary inverted: background=0, tracks=1)
    @property
    def test(self) -> np.ndarray:
        if "test" not in self._cache:
            bin_test = iu.binarize(self.test_img)
            self._cache["test"] = iu.invert_binary(bin_test).astype(np.float32)
        return self._cache["test"]

    # 2. Reference image (binary inverted: background=0, tracks=1)
    @property
    def ref(self) -> np.ndarray:
        if "ref" not in self._cache:
            bin_ref = iu.binarize(self.ref_img)
            self._cache["ref"] = iu.invert_binary(bin_ref).astype(np.float32)
        return self._cache["ref"]

    # 3. Contour / edges mask on reference (uint8 for OpenCV morphology)
    @property
    def edges_mask_uint8(self) -> np.ndarray:
        if "edges_mask_uint8" not in self._cache:
            kernel = np.ones((3, 3), np.uint8)
            self._cache["edges_mask_uint8"] = cv2.morphologyEx(self.ref_img, cv2.MORPH_GRADIENT, kernel)
        return self._cache["edges_mask_uint8"]

    # 3b. Edges mask normalized [0..1] float32
    @property
    def edges_mask(self) -> np.ndarray:
        if "edges_mask" not in self._cache:
            self._cache["edges_mask"] = self.edges_mask_uint8.astype(np.float32) / 255.0
        return self._cache["edges_mask"]

    # 4. Clean absolute difference (ignoring edge jitter)
    @property
    def diff_clean(self) -> np.ndarray:
        if "diff_clean" not in self._cache:
            diff_abs = cv2.absdiff(self.ref_img, self.test_img)
            diff_clean = cv2.subtract(diff_abs, self.edges_mask_uint8)
            self._cache["diff_clean"] = diff_clean.astype(np.float32) / 255.0
        return self._cache["diff_clean"]

    # 5. Raw missing elements difference (ref - test, edge-masked)
    @property
    def diff_lost(self) -> np.ndarray:
        if "diff_lost" not in self._cache:
            d_lost = cv2.subtract(self.ref_img, self.test_img)
            d_lost_clean = cv2.subtract(d_lost, self.edges_mask_uint8)
            self._cache["diff_lost"] = d_lost_clean.astype(np.float32) / 255.0
        return self._cache["diff_lost"]

    # 6. Raw added elements difference (test - ref, edge-masked)
    @property
    def diff_added(self) -> np.ndarray:
        if "diff_added" not in self._cache:
            d_add = cv2.subtract(self.test_img, self.ref_img)
            d_add_clean = cv2.subtract(d_add, self.edges_mask_uint8)
            self._cache["diff_added"] = d_add_clean.astype(np.float32) / 255.0
        return self._cache["diff_added"]

    # 6b. Binary positive difference (appeared in test)
    @property
    def diff_pos(self) -> np.ndarray:
        if "diff_pos" not in self._cache:
            pos, _ = iu.compare_binary_images(self.ref_img, self.test_img)
            self._cache["diff_pos"] = pos.astype(np.float32)
        return self._cache["diff_pos"]

    # 6c. Binary negative difference (disappeared in test)
    @property
    def diff_neg(self) -> np.ndarray:
        if "diff_neg" not in self._cache:
            _, neg = iu.compare_binary_images(self.ref_img, self.test_img)
            self._cache["diff_neg"] = neg.astype(np.float32)
        return self._cache["diff_neg"]

    # Distance transform for reference tracks
    @property
    def dist_ref(self) -> np.ndarray:
        if "dist_ref" not in self._cache:
            dist = cv2.distanceTransform((self.ref * 255).astype(np.uint8), cv2.DIST_L2, 5)
            self._cache["dist_ref"] = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
        return self._cache["dist_ref"]

    # Distance transform for test tracks
    @property
    def dist_test(self) -> np.ndarray:
        if "dist_test" not in self._cache:
            dist = cv2.distanceTransform((self.test * 255).astype(np.uint8), cv2.DIST_L2, 5)
            self._cache["dist_test"] = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
        return self._cache["dist_test"]

    # 7. Raw Local Correlation Analysis (LCA)
    @property
    def lca_raw(self) -> np.ndarray:
        if "lca_raw" not in self._cache:
            self._cache["lca_raw"] = iu.local_correlation_analysis(
                self.img_test_norm,
                self.img_ref_norm,
                win_size=self.lca_win_size,
                search_range=self.lca_search_range,
            )
        return self._cache["lca_raw"]

    # 8. Post-processed LCA (cubic power, Gaussian blur, thresholding < 0.15)
    @property
    def lca(self) -> np.ndarray:
        if "lca" not in self._cache:
            c_lca = np.power(self.lca_raw, 3)
            c_lca = cv2.GaussianBlur(c_lca, (3, 3), 0)
            c_lca[c_lca < 0.15] = 0.0
            self._cache["lca"] = np.clip(c_lca, 0.0, 1.0).astype(np.float32)
        return self._cache["lca"]

    # Dilated LCA mask for spatial gating
    @property
    def lca_mask_dilated(self) -> np.ndarray:
        if "lca_mask_dilated" not in self._cache:
            lca_mask = (self.lca > 0).astype(np.uint8)
            kernel_dilation = np.ones((5, 5), np.uint8)
            self._cache["lca_mask_dilated"] = cv2.dilate(lca_mask, kernel_dilation, iterations=1).astype(np.float32)
        return self._cache["lca_mask_dilated"]

    # 9. Cleaned Missing elements filtered with LCA and morphological opening
    @property
    def diff_lost_lca(self) -> np.ndarray:
        if "diff_lost_lca" not in self._cache:
            gated = self.diff_lost * self.lca_mask_dilated
            self._cache["diff_lost_lca"] = iu.remove_noise_opening(gated, kernel_size=3).astype(np.float32)
        return self._cache["diff_lost_lca"]

    # 10. Cleaned Added elements filtered with LCA and morphological opening
    @property
    def diff_added_lca(self) -> np.ndarray:
        if "diff_added_lca" not in self._cache:
            gated = self.diff_added * self.lca_mask_dilated
            self._cache["diff_added_lca"] = iu.remove_noise_opening(gated, kernel_size=3).astype(np.float32)
        return self._cache["diff_added_lca"]

    # 10b. Combined LCA difference (both lost and added copper fused into a single clean anomaly channel)
    @property
    def diff_lca(self) -> np.ndarray:
        if "diff_lca" not in self._cache:
            combined = np.clip(self.diff_lost_lca + self.diff_added_lca, 0.0, 1.0)
            self._cache["diff_lca"] = combined.astype(np.float32)
        return self._cache["diff_lca"]

    # 11. Skeleton of test image
    @property
    def skel_test(self) -> np.ndarray:
        if "skel_test" not in self._cache:
            skel_dict = iu.process_pcb_skeleton(self.test_img, invert=True)
            self._cache["skel_test"] = skel_dict["skeleton"].astype(np.float32)
        return self._cache["skel_test"]

    # 12. Skeleton of reference image
    @property
    def skel_ref(self) -> np.ndarray:
        if "skel_ref" not in self._cache:
            skel_dict = iu.process_pcb_skeleton(self.ref_img, invert=True)
            self._cache["skel_ref"] = skel_dict["skeleton"].astype(np.float32)
        return self._cache["skel_ref"]

    @classmethod
    def get_available_channels(cls) -> list[str]:
        """Dynamically discovers all public channel properties defined on PCBFeatureBuilder."""
        excluded = {"img_test_norm", "img_ref_norm", "edges_mask_uint8", "lca_mask_dilated", "available_channels"}
        return [
            name for name, val in cls.__dict__.items()
            if isinstance(val, property) and not name.startswith("_") and name not in excluded
        ]

    @property
    def available_channels(self) -> list[str]:
        """Convenience property returning all available channel names."""
        return self.get_available_channels()

    def get_channel(self, name: str) -> np.ndarray:
        name = name.lower().strip()
        if hasattr(self, name):
            channel = getattr(self, name)
            assert channel.max() <= 1.0, f"Channel '{name}' max value {channel.max()} exceeds 1.0"
            return channel
        raise ValueError(
            f"Unknown channel name: '{name}'. Available channels: {self.available_channels}"
        )

    def build(self, channel_names: list[str]) -> np.ndarray:
        channels = [self.get_channel(ch) for ch in channel_names]
        return np.stack(channels, axis=-1)


# Dynamic module-level registry of available channels
# MARK: AVAILABLE_CHANNELS
AVAILABLE_CHANNELS = PCBFeatureBuilder.get_available_channels()


# MARK: prepare_multichannel_input
def prepare_multichannel_input(
    test_img: np.ndarray,
    ref_img: np.ndarray,
    size: tuple[int, int] = None,
    channel_names: list[str] = None,
    lca_win_size: int = 7,
    lca_search_range: int = 2,
) -> np.ndarray:
    """
    Builds multichannel input array (H, W, C) from test and reference images.
    If channel_names is None, defaults to cfg.ACTIVE_CHANNELS.
    """
    if size is None:
        size = cfg.IMAGE_SIZE
    if channel_names is None:
        channel_names = cfg.ACTIVE_CHANNELS

    builder = PCBFeatureBuilder(
        test_img,
        ref_img,
        size=size,
        lca_win_size=lca_win_size,
        lca_search_range=lca_search_range,
    )
    return builder.build(channel_names)










