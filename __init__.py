"""
Fruit Freshness Detection and Quality Grading System.
An industrial computer vision and deep learning solution adhering to
AGMARK Standards (Agricultural Produce Act, 1937, Govt. of India) and FSSAI guidelines.
"""

from .config import (
    AGMARKGrade,
    AGMARKGradingCriteria,
    AGMARK_PROFILES,
    USDAGrade,
    USDAGradingCriteria,
    USDA_PROFILES,
    ColorimetryConfig,
    MorphologyConfig,
    EdgeConfig
)
from .core.preprocessor import FruitSegmenter, SegmentationResult
from .core.color_analyzer import ColorAnalyzer, ColorFeatures
from .core.contour_analyzer import ContourAnalyzer, ContourFeatures
from .core.usda_grader import AGMARKGrader, USDAGrader, GradingReport
from .core.classifier import SpoilageClassifier, DLInferenceResult
from .data.augmentor import PackhouseAugmentor, AugmentationConfig
from .edge.stream_processor import RealTimeEdgePipeline, ThreadedCapture
from .edge.export_edge import EdgeModelExporter

__version__ = "1.1.0"
__author__ = "Hemanth B"
__project__ = "SmartFruit AI Grading System"

__all__ = [
    "AGMARKGrade",
    "AGMARKGradingCriteria",
    "AGMARK_PROFILES",
    "USDAGrade",
    "USDAGradingCriteria",
    "USDA_PROFILES",
    "ColorimetryConfig",
    "MorphologyConfig",
    "EdgeConfig",
    "FruitSegmenter",
    "SegmentationResult",
    "ColorAnalyzer",
    "ColorFeatures",
    "ContourAnalyzer",
    "ContourFeatures",
    "AGMARKGrader",
    "USDAGrader",
    "GradingReport",
    "SpoilageClassifier",
    "DLInferenceResult",
    "PackhouseAugmentor",
    "AugmentationConfig",
    "RealTimeEdgePipeline",
    "ThreadedCapture",
    "EdgeModelExporter"
]
