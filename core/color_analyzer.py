"""
Color feature extraction module.
Computes HSV color histograms, ripening indices, CIE L*a*b* browning indices,
and color uniformity across the fruit surface.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple
import cv2
import numpy as np

from ..config import ColorimetryConfig


@dataclass
class ColorFeatures:
    """Quantitative colorimetry metrics extracted from fruit surface."""
    hue_hist: np.ndarray             # Normalized 1D Hue histogram
    sat_hist: np.ndarray             # Normalized 1D Saturation histogram
    val_hist: np.ndarray             # Normalized 1D Value histogram
    mean_hsv: Tuple[float, float, float]
    std_hsv: Tuple[float, float, float]
    ripening_index: float            # 0.0 (Unripe/Green) to 1.0 (Fully Ripe)
    browning_index_lab: float        # CIE L*a*b* Browning Index (BI)
    browning_area_pct: float         # Surface percentage exhibiting browning/decay discoloration
    color_uniformity: float          # 0.0 (Heterogeneous/Mottled) to 1.0 (Uniform)


class ColorAnalyzer:
    """
    Extracts spectral and colorimetric descriptors for post-harvest freshness
    assessment and USDA defect classification.
    """

    def __init__(self, config: Optional[ColorimetryConfig] = None):
     self.config = config or ColorimetryConfig()

    def analyze(self, bgr_image: np.ndarray, fruit_mask: np.ndarray) -> ColorFeatures:
        """
        Extracts color histograms and physiological indices from fruit region.

        Args:
            bgr_image: Input BGR image
            fruit_mask: Binary mask of the segmented fruit (255 for fruit, 0 otherwise)

        Returns:
            ColorFeatures dataclass
        """
        valid_pixels = cv2.countNonZero(fruit_mask)
        if valid_pixels == 0:
            return self._empty_features()

        hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)

        # 1. HSV Histograms (normalized to sum to 1.0)
        hue_hist = cv2.calcHist([hsv], [0], fruit_mask, [self.config.hue_bins], [0, 180])
        sat_hist = cv2.calcHist([hsv], [1], fruit_mask, [self.config.sat_bins], [0, 256])
        val_hist = cv2.calcHist([hsv], [2], fruit_mask, [self.config.val_bins], [0, 256])

        cv2.normalize(hue_hist, hue_hist, alpha=1.0, norm_type=cv2.NORM_L1)
        cv2.normalize(sat_hist, sat_hist, alpha=1.0, norm_type=cv2.NORM_L1)
        cv2.normalize(val_hist, val_hist, alpha=1.0, norm_type=cv2.NORM_L1)

        # 2. Mean and Standard Deviation in masked fruit region
          # 2. Mean and Standard Deviation in masked fruit region
        mean_arr, std_arr = cv2.meanStdDev(hsv, mask=fruit_mask)
        mean_hsv: Tuple[float, float, float] = (
            float(mean_arr[0, 0]),
            float(mean_arr[1, 0]),
            float(mean_arr[2, 0]),
        )
        std_hsv: Tuple[float, float, float] = (
            float(std_arr[0, 0]),
            float(std_arr[1, 0]),
            float(std_arr[2, 0]),
        )


        # 3. Ripening Index (Horticultural chlorophyll degradation to carotenoid/anthocyanin)
        # Green Hue in OpenCV is ~ 35 to 85.
        # Yellow/Orange/Red Hue is ~ 0 to 35 and 160 to 180.
        h_channel = hsv[:, :, 0]
        green_mask = (h_channel >= 35) & (h_channel <= 85) & (fruit_mask > 0)
        ripe_mask = ((h_channel < 35) | (h_channel >= 160)) & (fruit_mask > 0)

        green_count = np.count_nonzero(green_mask)
        ripe_count = np.count_nonzero(ripe_mask)
        total_chroma = green_count + ripe_count

        if total_chroma > 0:
            ripening_index = float(np.clip(ripe_count / total_chroma, 0.0, 1.0))
        else:
            ripening_index = 0.5  # Neutral default

        # 4. Browning Analysis via HSV Mask
        h_min, h_max = self.config.browning_hue_range
        v_min, v_max = self.config.browning_val_range
        s_min = self.config.browning_sat_min

        browning_mask = (
            (h_channel >= h_min) & (h_channel <= h_max) &
            (hsv[:, :, 1] >= s_min) &
            (hsv[:, :, 2] >= v_min) & (hsv[:, :, 2] <= v_max) &
            (fruit_mask > 0)
        )
        browning_px = np.count_nonzero(browning_mask)
        browning_area_pct = float((browning_px / valid_pixels) * 100.0)

        # 5. Browning Index (BI) in CIE L*a*b* space (Standard food colorimetry formula)
        # Extract L*, a*, b* values of fruit pixels
        # OpenCV maps L -> [0, 255] (scaled from 0-100), a -> [0, 255] (a* + 128), b -> [0, 255] (b* + 128)
        lab_pixels = lab[fruit_mask > 0].astype(np.float32)
        L_star = lab_pixels[:, 0] * (100.0 / 255.0)
        a_star = lab_pixels[:, 1] - 128.0
        b_star = lab_pixels[:, 2] - 128.0

        mean_L = float(np.mean(L_star))
        mean_a = float(np.mean(a_star))
        mean_b = float(np.mean(b_star))

        # Maskan (2001) Browning Index equation:
        denom = 5.645 * mean_L + mean_a - 3.012 * mean_b
        if abs(denom) > 1e-4:
            x_factor = (mean_a + 1.75 * mean_L) / denom
            browning_index_lab = float(np.clip((100.0 * (x_factor - 0.31)) / 0.17, 0.0, 200.0))
        else:
            browning_index_lab = 0.0

        # 6. Color Uniformity (1.0 = completely smooth, 0.0 = highly mottled/blotched)
        # Higher standard deviation in Hue and Saturation indicates mottling or spoilage lesions
        total_std = (std_hsv[0] / 90.0 + std_hsv[1] / 128.0 + std_hsv[2] / 128.0) / 3.0
        color_uniformity = float(np.clip(1.0 - total_std, 0.0, 1.0))

        return ColorFeatures(
            hue_hist=hue_hist.flatten(),
            sat_hist=sat_hist.flatten(),
            val_hist=val_hist.flatten(),
            mean_hsv=mean_hsv,
            std_hsv=std_hsv,
            ripening_index=ripening_index,
            browning_index_lab=browning_index_lab,
            browning_area_pct=browning_area_pct,
            color_uniformity=color_uniformity
        )

    def _empty_features(self) -> ColorFeatures:
        return ColorFeatures(
            hue_hist=np.zeros(self.config.hue_bins, dtype=np.float32),
            sat_hist=np.zeros(self.config.sat_bins, dtype=np.float32),
            val_hist=np.zeros(self.config.val_bins, dtype=np.float32),
            mean_hsv=(0.0, 0.0, 0.0),
            std_hsv=(0.0, 0.0, 0.0),
            ripening_index=0.0,
            browning_index_lab=0.0,
            browning_area_pct=0.0,
            color_uniformity=1.0
        )
