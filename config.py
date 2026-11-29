"""
Configuration module for the Fruit Freshness Detection & Quality Grading System.
Defines AGMARK & FSSAI Standards (Govt. of India) and regulatory thresholds,
colorimetry parameters, edge processing settings, and model hyper-parameters.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Tuple, Dict, Any


class AGMARKGrade(Enum):
    """
    AGMARK Fresh Fruit and Vegetable Standards based on the
    Agricultural Produce (Grading and Marking) Act, 1937
    (Directorate of Marketing & Inspection, Ministry of Agriculture & Farmers Welfare, Govt. of India)
    and Food Safety and Standards Authority of India (FSSAI) quality regulations.
    """
    EXTRA_CLASS = "AGMARK Extra Class"   # Export / Grade A (Blemish <= 3%)
    GRADE_I = "AGMARK Grade I"           # Domestic Supermarket Premium (Blemish <= 7%)
    GRADE_II = "AGMARK Grade II"         # Standard Commercial Mandi Grade (Blemish <= 15%)
    GRADE_III = "AGMARK Grade III"       # Utility / Pulp & Processing Grade (Blemish <= 25%)
    REJECTION = "Substandard / Rejection"# Spoilage / Unfit for Consumption

    # Backward compatibility aliases for USDAGrade
    EXTRA_FANCY = "AGMARK Extra Class"
    FANCY = "AGMARK Grade I"
    NO_1 = "AGMARK Grade II"
    UTILITY = "AGMARK Grade III"
    CULL = "Substandard / Rejection"


# Alias for backward compatibility
USDAGrade = AGMARKGrade


@dataclass
class AGMARKGradingCriteria:
    """
    Tolerance thresholds for blemish area, soft rot/decay,
    morphological solidity, and minimum circularity under AGMARK / FSSAI rules.
    """
    # Maximum allowed surface defect/blemish percentage (aggregate area / total area * 100)
    max_blemish_pct: float
    # Maximum allowed decay/soft rot percentage
    max_decay_pct: float
    # Minimum required solidity (Area / Convex Hull Area) to detect shriveling/indentations
    min_solidity: float
    # Minimum circularity/form-factor (4 * pi * Area / Perimeter^2)
    min_circularity: float
    # Description for inspector reporting
    description: str


USDAGradingCriteria = AGMARKGradingCriteria


# Official AGMARK Fresh Fruit Grading Profiles (Govt. of India & FSSAI composite standard)
AGMARK_PROFILES: Dict[AGMARKGrade, AGMARKGradingCriteria] = {
    AGMARKGrade.EXTRA_CLASS: AGMARKGradingCriteria(
        max_blemish_pct=3.0,
        max_decay_pct=0.0,
        min_solidity=0.95,
        min_circularity=0.82,
        description="AGMARK Extra Class (Grade A / Export Quality): Superior quality. Free from decay, internal browning, or bruises. Max aggregate blemish <= 3%."
    ),
    AGMARKGrade.GRADE_I: AGMARKGradingCriteria(
        max_blemish_pct=7.0,
        max_decay_pct=0.5,
        min_solidity=0.91,
        min_circularity=0.75,
        description="AGMARK Grade I (Domestic Premium): High commercial quality. Clean, mature, free from serious damage. Max aggregate blemish <= 7%."
    ),
    AGMARKGrade.GRADE_II: AGMARKGradingCriteria(
        max_blemish_pct=15.0,
        max_decay_pct=1.0,
        min_solidity=0.86,
        min_circularity=0.68,
        description="AGMARK Grade II (Standard Commercial / Mandi Grade): Standard market quality. Free from decay and serious damage. Max aggregate blemish <= 15%."
    ),
    AGMARKGrade.GRADE_III: AGMARKGradingCriteria(
        max_blemish_pct=25.0,
        max_decay_pct=2.0,
        min_solidity=0.76,
        min_circularity=0.55,
        description="AGMARK Grade III (Utility / Processing / Juice Grade): Processing / discount grade. Sound flesh. Max aggregate blemish <= 25%."
    ),
    AGMARKGrade.REJECTION: AGMARKGradingCriteria(
        max_blemish_pct=100.0,
        max_decay_pct=100.0,
        min_solidity=0.0,
        min_circularity=0.0,
        description="Substandard / Rejection: Unfit for consumption under FSSAI regulations due to fungal rot, microbial spoilage, or extensive blemishes."
    )
}

USDA_PROFILES = AGMARK_PROFILES


@dataclass
class ColorimetryConfig:
    """HSV and CIE Lab parameters for ripening and browning evaluation."""
    # HSV bins for histogram extraction
    hue_bins: int = 36          # 180 / 36 = 5 degrees per bin
    sat_bins: int = 32          # 256 / 32 = 8 values per bin
    val_bins: int = 32

    # Browning hue range in OpenCV HSV (H: 0-179, S: 0-255, V: 0-255)
    # True post-harvest decay/necrosis falls between Hue 8-30 with low value (dark rot)
    browning_hue_range: Tuple[int, int] = (8, 30)
    browning_sat_min: int = 30
    browning_val_range: Tuple[int, int] = (20, 80)

    # CIE L*a*b* Browning Index weights (Maskan, 2001 & Buera et al.)
    # x = (a* + 1.75 * L*) / (5.645 * L* + a* - 3.012 * b*)
    # BI = 100 * (x - 0.31) / 0.17
    lab_clip_min: float = 0.0
    lab_clip_max: float = 100.0


@dataclass
class MorphologyConfig:
    """Contour and texture analysis settings."""
    min_fruit_area_px: int = 3000      # Discard small background blobs
    gaussian_blur_ksize: Tuple[int, int] = (5, 5)
    morph_open_ksize: int = 5
    morph_close_ksize: int = 7
    # Adaptive thresholding block size and C for defect/bruise segmentation
    defect_adapt_block: int = 25
    defect_adapt_c: int = 7
    min_defect_area_px: int = 25       # Minimum pixel area for a blemish
    clahe_clip_limit: float = 2.5
    clahe_grid_size: Tuple[int, int] = (8, 8)


@dataclass
class EdgeConfig:
    """Real-time camera and edge deployment settings."""
    input_resolution: Tuple[int, int] = (640, 480)
    target_fps: int = 30
    camera_id: int = 0
    buffer_size: int = 2
    inference_img_size: int = 224
    enable_half_precision: bool = False
    device: str = "cpu"  # 'cpu', 'cuda', or 'directml'
