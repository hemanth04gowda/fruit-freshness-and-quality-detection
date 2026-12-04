
"""
Computer vision metrics extraction for fruit freshness analysis.
"""

import numpy as np


def extract_visual_metrics(active_bgr):
    if active_bgr is None:
        raise ValueError("Input image is empty.")

    from core.preprocessor import FruitSegmenter
    from core.color_analyzer import ColorAnalyzer
    from core.contour_analyzer import ContourAnalyzer

    # Initialize analysis modules
    segmenter = FruitSegmenter()
    color_analyzer = ColorAnalyzer()
    contour_analyzer = ContourAnalyzer()

    # Segment fruit
    seg_res = segmenter.segment(active_bgr)

    if seg_res.success and seg_res.contour is not None:
        mask = seg_res.mask
        contour = seg_res.contour
        seg_success = True

    else:
        # Fallback when segmentation fails
        seg_success = False

        mask = np.full(
            active_bgr.shape[:2],
            255,
            dtype=np.uint8
        )

        height, width = active_bgr.shape[:2]

        contour = np.array(
            [
                [[0, 0]],
                [[width, 0]],
                [[width, height]],
                [[0, height]]
            ],
            dtype=np.int32
        )

    # Colour analysis
    color_feats = color_analyzer.analyze(
        active_bgr,
        mask
    )

    # Contour and defect analysis
    contour_feats = contour_analyzer.analyze(
        active_bgr,
        contour,
        mask
    )

    # Return metrics to Streamlit dashboard
    return {
        "seg_res": seg_res,
        "seg_success": seg_success,
        "browning_area_pct": float(color_feats.browning_area_pct),
        "solidity": float(contour_feats.solidity),
        "blemish_pct": float(contour_feats.blemish_area_pct),
        "color_features": color_feats,
        "contour_features": contour_feats
    }
