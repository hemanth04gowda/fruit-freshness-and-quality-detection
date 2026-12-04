"""
Morphological contour and defect analysis module.
Extracts geometric form factors, shrinkage/wrinkling indices, and detects
bruising/blemish regions following USDA grading specifications.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional
import cv2
import numpy as np

from ..config import MorphologyConfig


@dataclass
class ContourFeatures:
    """Quantitative morphological and defect metrics."""
    area: float
    perimeter: float
    solidity: float                  # Contour Area / Convex Hull Area
    circularity: float               # 4 * pi * Area / Perimeter^2
    aspect_ratio: float              # Width / Height
    shrinkage_index: float           # 0.0 (Turgid/Smooth) to 1.0 (Severely Wrinkled/Desiccated)
    blemish_area_pct: float          # Aggregate surface defect percentage
    num_blemishes: int               # Count of distinct defect/bruise lesions
    defect_mask: np.ndarray          # Binary mask of detected defects (255 = blemish)
    convex_hull: np.ndarray          # Convex hull points


class ContourAnalyzer:
    """
    Analyzes fruit geometry, surface deformation, wrinkling, and localized
    bruise/lesion formations using active contour and adaptive morphological filtering.
    """

    def __init__(self, config: Optional[MorphologyConfig] = None):
        self.config = config or MorphologyConfig()
        self.clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=self.config.clahe_grid_size
        )

    def analyze(
        self,
        bgr_image: np.ndarray,
        fruit_contour: np.ndarray,
        fruit_mask: np.ndarray
    ) -> ContourFeatures:
        """
        Extracts morphological features and isolates surface blemishes.

        Args:
            bgr_image: Full BGR image
            fruit_contour: Largest outer contour of the fruit
            fruit_mask: Binary mask of the fruit (255 inside fruit)

        Returns:
            ContourFeatures dataclass
        """
        if fruit_contour is None or len(fruit_contour) < 5 or fruit_mask is None:
            return self._empty_features((int(bgr_image.shape[0]), int(bgr_image.shape[1])))


        h, w = bgr_image.shape[:2]

        # 1. Basic geometric measurements
        area = float(cv2.contourArea(fruit_contour))
        perimeter = float(cv2.arcLength(fruit_contour, closed=True))

        if area <= 0 or perimeter <= 0:
            return self._empty_features((h, w))

        # 2. Convex Hull & Solidity
        hull = cv2.convexHull(fruit_contour)
        hull_area = float(cv2.contourArea(hull))
        hull_perimeter = float(cv2.arcLength(hull, closed=True))

        solidity = float(np.clip(area / hull_area, 0.0, 1.0)) if hull_area > 0 else 1.0

        # 3. Circularity / Form Factor: 4 * pi * Area / (Perimeter^2)
        # Perfect circle has circularity = 1.0; deformed/elongated/irregular has lower value
        circularity = float(np.clip((4.0 * np.pi * area) / (perimeter ** 2), 0.0, 1.0))

        # 4. Aspect Ratio of bounding box
        bx, by, bw, bh = cv2.boundingRect(fruit_contour)
        aspect_ratio = float(bw) / float(bh) if bh > 0 else 1.0

        # 5. Shrinkage & Wrinkling Index
        # Dual-metric:
        # a) Perimeter perturbation: ratio of actual perimeter to smooth convex hull perimeter
        perimeter_perturbation = max(0.0, (perimeter / hull_perimeter) - 1.0) if hull_perimeter > 0 else 0.0
        
        # b) Surface texture roughness via Laplacian variance inside the fruit interior
        # Erode mask slightly (15px) to exclude high-gradient boundary silhouette edges
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        interior_mask = cv2.erode(fruit_mask, erode_kernel)
        
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        
        if cv2.countNonZero(interior_mask) > 100:
            interior_laplacian = laplacian[interior_mask > 0]
            texture_variance = float(np.var(interior_laplacian))
        else:
            texture_variance = 0.0

        # Normalize into a 0.0 - 1.0 index (smooth waxy skin ~ 10-80 var, wrinkled skin > 350 var)
        roughness_norm = float(np.clip(texture_variance / 400.0, 0.0, 1.0))
        perimeter_norm = float(np.clip(perimeter_perturbation * 2.5, 0.0, 1.0))
        shrinkage_index = float(np.clip(0.6 * roughness_norm + 0.4 * perimeter_norm, 0.0, 1.0))

        # 6. Bruise & Defect Segmentation
        defect_mask, blemish_area_pct, num_blemishes = self._segment_defects(
            bgr_image, fruit_mask, interior_mask, area
        )

        return ContourFeatures(
            area=area,
            perimeter=perimeter,
            solidity=solidity,
            circularity=circularity,
            aspect_ratio=aspect_ratio,
            shrinkage_index=shrinkage_index,
            blemish_area_pct=blemish_area_pct,
            num_blemishes=num_blemishes,
            defect_mask=defect_mask,
            convex_hull=hull
        )

    def _segment_defects(
        self,
        bgr_image: np.ndarray,
        fruit_mask: np.ndarray,
        interior_mask: np.ndarray,
        fruit_area: float
    ) -> Tuple[np.ndarray, float, int]:
        """
        Segments localized blemish, soft rot, bruise, and fungal lesions
        using normalized local curvature subtraction (robust against 3D spherical shading).
        """
        h, w = bgr_image.shape[:2]
        defect_mask = np.zeros((h, w), dtype=np.uint8)

        if fruit_area <= 0 or fruit_mask is None or cv2.countNonZero(fruit_mask) == 0:
            return defect_mask, 0.0, 0

        fruit_px = fruit_mask > 0

        # Convert to LAB space: L* channel isolates localized bruising depressions
        lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]

        # Prevent boundary color bleed by padding the non-fruit background with median fruit L*
        med_l = int(np.median(l_channel[fruit_px]))
        l_normalized = np.where(fruit_px, l_channel, med_l).astype(np.uint8)

        # Smooth out 3D spherical Lambertian curvature with dynamically scaled kernel
        cnts_f, _ = cv2.findContours(fruit_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts_f:
            _, _, bw_f, bh_f = cv2.boundingRect(max(cnts_f, key=cv2.contourArea))
            k_size = int(min(bw_f, bh_f) * 0.14) | 1
            k_size = max(31, min(121, k_size))
        else:
            k_size = 31

        smooth_l = cv2.GaussianBlur(l_normalized, (k_size, k_size), 0)

        # Localized depression: dark spots drop below smoothed curvature
        diff = cv2.subtract(smooth_l, l_normalized)

        # Restrict strictly to interior fruit region (avoid boundary transition artifacts)
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        valid_interior = cv2.erode(fruit_mask, erode_k)
        diff_interior = cv2.bitwise_and(diff, diff, mask=valid_interior)

        # Threshold localized depression
        _, thresh = cv2.threshold(diff_interior, 16, 255, cv2.THRESH_BINARY)

        # Morphological opening to filter isolated single-pixel sensor noise
        open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        clean_defects = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, open_k)

        # Find individual defect contours
        contours, _ = cv2.findContours(clean_defects, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        total_defect_area = 0.0
        num_valid_blemishes = 0
        min_defect_area = max(self.config.min_defect_area_px, int(fruit_area * 0.0001))

        for  cnt in contours:
            cnt_area = cv2.contourArea(cnt)
            if cnt_area >= min_defect_area:
                cv2.drawContours(defect_mask, [cnt], -1, (255,), thickness=cv2.FILLED)
                total_defect_area += cnt_area
                num_valid_blemishes += 1


        blemish_pct = float(np.clip((total_defect_area / fruit_area) * 100.0, 0.0, 100.0))

        return defect_mask, blemish_pct, num_valid_blemishes

    def _empty_features(self, shape: Tuple[int, int]) -> ContourFeatures:
        h, w = shape
        return ContourFeatures(
            area=0.0,
            perimeter=0.0,
            solidity=1.0,
            circularity=1.0,
            aspect_ratio=1.0,
            shrinkage_index=0.0,
            blemish_area_pct=0.0,
            num_blemishes=0,
            defect_mask=np.zeros((h, w), dtype=np.uint8),
            convex_hull=np.array([], dtype=np.int32)
        )
