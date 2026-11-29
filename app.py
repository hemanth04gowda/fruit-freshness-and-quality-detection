"""
AgriVision Pro | Fruit Grading System Package Entrypoint.
"""
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Attach dedicated virtual environment containing TensorFlow & trained models
VENV_SITE = PROJECT_ROOT / "Fruit-Freshness-Detection-Using-Machine-Learning-main" / ".venv" / "Lib" / "site-packages"
if VENV_SITE.exists() and str(VENV_SITE) not in sys.path:
    sys.path.insert(0, str(VENV_SITE))

target_script = CURRENT_DIR / "web_app.py"

with open(target_script, "r", encoding="utf-8") as f:
    code = compile(f.read(), str(target_script), "exec")
    exec(code, globals())
