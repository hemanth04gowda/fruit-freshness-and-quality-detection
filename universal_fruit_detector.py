"""Bridge import for universal_fruit_detector."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from universal_fruit_detector import FruitAnalysis, analyze_fruit, FRUIT_INSPECTION_PROMPT

__all__ = ["FruitAnalysis", "analyze_fruit", "FRUIT_INSPECTION_PROMPT"]
