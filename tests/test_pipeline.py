"""
Unit and integration tests for Fruit Freshness & USDA Grading System.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT.parent))

# Allow tests to run from a clone whose directory is not literally named
# "fruit_grading_system".
import importlib.util

PACKAGE_NAME = "fruit_grading_system"
if PACKAGE_NAME not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME,
        PROJECT_ROOT / "__init__.py",
        submodule_search_locations=[str(PROJECT_ROOT)],
    )
    if spec is None or spec.loader is None:
        raise ImportError("Could not load the fruit_grading_system package")
    package = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE_NAME] = package
    spec.loader.exec_module(package)

import unittest
import numpy as np
import cv2

from fruit_grading_system.config import USDAGrade, USDA_PROFILES
from fruit_grading_system.core.preprocessor import FruitSegmenter
from fruit_grading_system.core.color_analyzer import ColorAnalyzer, ColorFeatures
from fruit_grading_system.core.contour_analyzer import ContourAnalyzer, ContourFeatures
from fruit_grading_system.core.usda_grader import USDAGrader
from fruit_grading_system.data.augmentor import PackhouseAugmentor


class TestFruitGradingSystem(unittest.TestCase):
    """Test suite covering core computer vision, colorimetry, and grading logic."""

    def setUp(self):
        # Create a synthetic fruit image (red sphere with bright background)
        self.img_h, self.img_w = 400, 400
        self.synthetic_img = np.full((self.img_h, self.img_w, 3), 240, dtype=np.uint8)  # White background
        # Draw red apple-like circle in center
        cv2.circle(self.synthetic_img, (200, 200), 120, (30, 30, 200), -1)  # Red BGR

        self.segmenter = FruitSegmenter()
        self.color_analyzer = ColorAnalyzer()
        self.contour_analyzer = ContourAnalyzer()
        self.grader = USDAGrader()
        self.augmentor = PackhouseAugmentor()

    def test_segmentation_success(self):
        """Test foreground extraction on synthetic fruit."""
        res = self.segmenter.segment(self.synthetic_img)
        self.assertTrue(res.success)
        self.assertGreater(res.fruit_area_px, 10000)
        self.assertEqual(res.mask.shape, (self.img_h, self.img_w))
        self.assertEqual(res.mask.dtype, np.uint8)

    def test_color_analysis_metrics(self):
        """Test HSV histogram extraction and browning index bounds."""
        res = self.segmenter.segment(self.synthetic_img)
        color_feats = self.color_analyzer.analyze(self.synthetic_img, res.mask)

        # Histograms must sum to 1.0 (normalized)
        self.assertAlmostEqual(float(np.sum(color_feats.hue_hist)), 1.0, places=3)
        self.assertAlmostEqual(float(np.sum(color_feats.sat_hist)), 1.0, places=3)

        # Ripening index bounded [0, 1]
        self.assertGreaterEqual(color_feats.ripening_index, 0.0)
        self.assertLessEqual(color_feats.ripening_index, 1.0)

        # Browning percentage should be minimal for clean red fruit
        self.assertLess(color_feats.browning_area_pct, 10.0)

    def test_contour_morphology_metrics(self):
        """Test circularity and solidity on near-perfect synthetic circle."""
        res = self.segmenter.segment(self.synthetic_img)
        assert res.contour is not None
        contour_feats = self.contour_analyzer.analyze(self.synthetic_img, res.contour, res.mask)

        # A circle has circularity ~ 1.0 and solidity ~ 1.0
        self.assertGreater(contour_feats.solidity, 0.95)
        self.assertGreater(contour_feats.circularity, 0.85)
        self.assertLess(contour_feats.shrinkage_index, 0.20)
        self.assertLess(contour_feats.blemish_area_pct, 2.0)

    def test_usda_grader_extra_fancy(self):
        """Test that pristine fruit meets U.S. Extra Fancy criteria."""
        res = self.segmenter.segment(self.synthetic_img)
        assert res.contour is not None
        color_feats = self.color_analyzer.analyze(self.synthetic_img, res.mask)
        contour_feats = self.contour_analyzer.analyze(self.synthetic_img, res.contour, res.mask)

        report = self.grader.evaluate(
            color_features=color_feats,
            contour_features=contour_feats,
            dl_spoilage_prob=0.01,
            fruit_name="Apple"
        )

        self.assertEqual(report.grade, USDAGrade.EXTRA_FANCY)
        self.assertTrue(report.is_marketable)
        self.assertGreater(report.quality_score, 85.0)

    def test_usda_grader_decay_cull(self):
        """Test that active rot or decay triggers immediate Cull."""
        res = self.segmenter.segment(self.synthetic_img)
        color_feats = self.color_analyzer.analyze(self.synthetic_img, res.mask)
        assert res.contour is not None
        contour_feats = self.contour_analyzer.analyze(self.synthetic_img, res.contour, res.mask)

        # Simulate 85% DL decay probability
        report = self.grader.evaluate(
            color_features=color_feats,
            contour_features=contour_feats,
            dl_spoilage_prob=0.85,
            fruit_name="Apple"
        )

        self.assertEqual(report.grade, USDAGrade.CULL)
        self.assertFalse(report.is_marketable)
        assert report.primary_demotion_reason is not None
        self.assertIn("decay", report.primary_demotion_reason.lower())

    def test_usda_grader_blemish_tolerances(self):
        """Test hierarchical blemish demotions."""
        color_feats = ColorFeatures(
            hue_hist=np.zeros(36), sat_hist=np.zeros(32), val_hist=np.zeros(32),
            mean_hsv=(20, 150, 150), std_hsv=(5, 10, 10), ripening_index=0.8,
            browning_index_lab=15.0, browning_area_pct=2.0, color_uniformity=0.9
        )

        # Case 1: 5.5% blemish -> Meets Fancy (<= 7%), fails Extra Fancy (<= 3%)
        cf_fancy = ContourFeatures(
            area=50000, perimeter=800, solidity=0.93, circularity=0.80, aspect_ratio=1.0,
            shrinkage_index=0.1, blemish_area_pct=5.5, num_blemishes=2,
            defect_mask=np.zeros((100, 100), dtype=np.uint8), convex_hull=np.array([])
        )
        rep_fancy = self.grader.evaluate(color_feats, cf_fancy, dl_spoilage_prob=0.05)
        self.assertEqual(rep_fancy.grade, USDAGrade.FANCY)

        # Case 2: 12.0% blemish -> Meets No. 1 (<= 15%), fails Fancy (<= 7%)
        cf_no1 = ContourFeatures(
            area=50000, perimeter=800, solidity=0.89, circularity=0.72, aspect_ratio=1.0,
            shrinkage_index=0.2, blemish_area_pct=12.0, num_blemishes=4,
            defect_mask=np.zeros((100, 100), dtype=np.uint8), convex_hull=np.array([])
        )
        rep_no1 = self.grader.evaluate(color_feats, cf_no1, dl_spoilage_prob=0.10)
        self.assertEqual(rep_no1.grade, USDAGrade.NO_1)

        # Case 3: 22.0% blemish -> Demoted to Utility (<= 25%)
        cf_utility = ContourFeatures(
            area=50000, perimeter=800, solidity=0.80, circularity=0.60, aspect_ratio=1.0,
            shrinkage_index=0.35, blemish_area_pct=22.0, num_blemishes=6,
            defect_mask=np.zeros((100, 100), dtype=np.uint8), convex_hull=np.array([])
        )
        rep_utility = self.grader.evaluate(color_feats, cf_utility, dl_spoilage_prob=0.20)
        self.assertEqual(rep_utility.grade, USDAGrade.UTILITY)

        # Case 4: 32.0% blemish -> Cull (> 25%)
        cf_cull = ContourFeatures(
            area=50000, perimeter=800, solidity=0.70, circularity=0.50, aspect_ratio=1.0,
            shrinkage_index=0.55, blemish_area_pct=32.0, num_blemishes=8,
            defect_mask=np.zeros((100, 100), dtype=np.uint8), convex_hull=np.array([])
        )
        rep_cull = self.grader.evaluate(color_feats, cf_cull, dl_spoilage_prob=0.30)
        self.assertEqual(rep_cull.grade, USDAGrade.CULL)

    def test_packhouse_augmentations(self):
        """Test that data augmentations preserve valid image properties without NaN/overflow."""
        res = self.segmenter.segment(self.synthetic_img)
        aug_img, _ = self.augmentor.augment(self.synthetic_img, res.mask)

        self.assertEqual(aug_img.shape, self.synthetic_img.shape)
        self.assertEqual(aug_img.dtype, np.uint8)
        self.assertFalse(np.isnan(aug_img).any())
        self.assertTrue((aug_img >= 0).all() and (aug_img <= 255).all())


if __name__ == "__main__":
    unittest.main()
