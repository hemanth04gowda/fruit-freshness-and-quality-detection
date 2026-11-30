"""Streamlit entry point for the Fruit Freshness and Quality Detection app."""
import importlib.util
import runpy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
PACKAGE_NAME = "fruit_grading_system"

# The GitHub repository directory may have a different name. Register this
# source tree as the package expected by the project's relative imports.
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

# Execute the actual Streamlit page with its own __file__ and package context.
runpy.run_path(str(PROJECT_ROOT / "web_app.py"), run_name="__main__")
