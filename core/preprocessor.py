"""
Fruit segmentation and preprocessing module.
Isolates fruit foreground from warehouse/conveyor backgrounds using adaptive
color-space thresholding and mathematical morphology.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np

from ..config import MorphologyConfig


@dataclass
class SegmentationResult:
    """Contains segmented fruit representations and geometric markers."""
    success: bool
    mask: np.ndarray                 # Binary mask (0 or 255)
    contour: Optional[np.ndarray]    # Largest outer fruit contour
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    roi_bgr: np.ndarray              # Cropped bounding box region
    segmented_bgr: np.ndarray        # Full image with background zeroed out
    fruit_area_px: int               # Surface area in pixels


class FruitSegmenter:
    """
    Industrial-grade segmenter that separates fruits from conveyors,
    sorting tables, or retail shelves using multi-channel Otsu and morphology.
    """

    def __init__(self, config: Optional[MorphologyConfig] = None):
        self.config = config or MorphologyConfig()
        self.open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.config.morph_open_ksize, self.config.morph_open_ksize)
        )
        self.close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.config.morph_close_ksize, self.config.morph_close_ksize)
        )

    def segment(self, bgr_image: np.ndarray) -> SegmentationResult:
        """
        Segments the primary fruit in the image.

        Args:
            bgr_image: Input BGR image (H, W, 3)

        Returns:
            SegmentationResult object
        """
        if bgr_image is None or bgr_image.size == 0:
            return self._empty_result(bgr_image)

        h, w = bgr_image.shape[:2]

        # 1. Denoise with bilateral or Gaussian blur to preserve edge gradients
        blurred = cv2.GaussianBlur(bgr_image, self.config.gaussian_blur_ksize, 0)

        # 2. Multi-space color representation
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

        # 3. Compute Chroma Saliency (fruit stands out from neutral background)
        # In Lab space, a* and b* represent chromaticity; neutral backgrounds hover around 128
        a_channel = lab[:, :, 1].astype(np.float32) - 128.0
        b_channel = lab[:, :, 2].astype(np.float32) - 128.0
        chroma = np.sqrt(a_channel ** 2 + b_channel ** 2)
        chroma_norm = cv2.normalize(chroma, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # 4. Otsu thresholding on both Grayscale and Chroma Saliency
        _, thresh_gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, thresh_chroma = cv2.threshold(chroma_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Check background polarity (light background vs dark background)
        # Sample border pixels to detect if background is white/light
        border_pixels = np.concatenate([
            gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]
        ])
        if np.median(border_pixels) > 127:
            # Light/white background -> invert gray threshold
            thresh_gray = cv2.bitwise_not(thresh_gray)

        # 4b. Fuse masks with chroma priority:
        # Fruits have distinct chromatic saturation compared to neutral/textured conveyor or straw bedding.
        # If chroma saliency cleanly isolates a foreground object (4% to 85% of canvas), prioritize chroma.
        chroma_area_ratio = np.count_nonzero(thresh_chroma) / float(h * w)
        if 0.04 <= chroma_area_ratio <= 0.85:
            combined_mask = thresh_chroma
        else:
            combined_mask = cv2.bitwise_or(thresh_chroma, thresh_gray)

        # 5. Morphological cleanup
        # Close to connect small gaps / overcome specular reflections
        closed = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, self.close_kernel)
        # Open to eliminate conveyor belt dust, noise, small particles
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, self.open_kernel)

        # 6. Find external contours and locate the fruit candidate
        contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return self._fallback_threshold(bgr_image)

        # Select largest contour by area, filtering out edge banners/watermark strips
        valid_contours = []
        for c in contours:
            bx, by, bw, bh = cv2.boundingRect(c)
            if (bw >= 0.90 * w or bh >= 0.90 * h) and (bw / max(1, bh) > 4.5 or bh / max(1, bw) > 4.5):
                continue
            valid_contours.append(c)

        if not valid_contours:
            valid_contours = contours

        fruit_contour = max(valid_contours, key=cv2.contourArea)
        fruit_area = cv2.contourArea(fruit_contour)

        if fruit_area < self.config.min_fruit_area_px:
            return self._fallback_threshold(bgr_image)

        # 7. Create solid filled fruit mask (prevents hollow fruit centers)
        final_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(final_mask, [fruit_contour], -1, 255, thickness=cv2.FILLED)

        # Smooth edges with slight morphological closing
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, self.open_kernel)

        # 8. Bounding box & Aspect-Preserved Square ROI extraction
        x, y, bw, bh = cv2.boundingRect(fruit_contour)
        
        # Expand bounding box symmetrically to square to prevent aspect ratio distortion
        cx = x + bw // 2
        cy = y + bh // 2
        side = int(max(bw, bh) * 1.1)
        
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = min(w, cx + side // 2)
        y2 = min(h, cy + side // 2)

        roi_bgr = bgr_image[y1:y2, x1:x2].copy()
        segmented_bgr = cv2.bitwise_and(bgr_image, bgr_image, mask=final_mask)

        return SegmentationResult(
            success=True,
            mask=final_mask,
            contour=fruit_contour,
            bbox=(x, y, bw, bh),
            roi_bgr=roi_bgr,
            segmented_bgr=segmented_bgr,
            fruit_area_px=int(fruit_area)
        )

    def _fallback_threshold(self, bgr_image: np.ndarray) -> SegmentationResult:
        """Fallback segmentation using Otsu on Value and Inverted Saturation channels."""
        h, w = bgr_image.shape[:2]
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        
        # Simple adaptive threshold
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 5
        )
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            if area >= (self.config.min_fruit_area_px * 0.5):
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(mask, [largest], -1, 255, cv2.FILLED)
                x, y, bw, bh = cv2.boundingRect(largest)
                roi = bgr_image[y:y+bh, x:x+bw].copy()
                seg = cv2.bitwise_and(bgr_image, bgr_image, mask=mask)
                return SegmentationResult(
                    success=True,
                    mask=mask,
                    contour=largest,
                    bbox=(x, y, bw, bh),
                    roi_bgr=roi,
                    segmented_bgr=seg,
                    fruit_area_px=int(area)
                )

        return self._empty_result(bgr_image)

    def _empty_result(self, bgr_image: np.ndarray) -> SegmentationResult:
        h, w = (bgr_image.shape[:2]) if bgr_image is not None and bgr_image.size > 0 else (480, 640)
        zeros = np.zeros((h, w), dtype=np.uint8)
        blank_bgr = np.zeros((h, w, 3), dtype=np.uint8)
        return SegmentationResult(
            success=False,
            mask=zeros,
            contour=None,
            bbox=(0, 0, w, h),
            roi_bgr=blank_bgr,
            segmented_bgr=blank_bgr,
            fruit_area_px=0
        )
