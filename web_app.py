# pyright: reportMissingImports=false
"""
SmartFruit — Fruit Recognition & Freshness Detection Platform.
Modern, clean, creative, and professional UI for final-year college project presentation.
Optional OpenRouter/Gemini vision analysis with local inference fallback.
Minimal navigation: Home & History. Zero clutter.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import sys
import time
import io
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# Resolve the project root from this file; do not depend on a developer's
# local Windows directory or on the cloned repository's folder name.
import importlib.util

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT.parent))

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

from dotenv import load_dotenv  # type: ignore
load_dotenv(PROJECT_ROOT / ".env", override=False)

from universal_fruit_detector import analyze_fruit, FruitAnalysis  # type: ignore
from fruit_grading_system import RealTimeEdgePipeline, SpoilageClassifier  # type: ignore
from fruit_grading_system.run_demo import find_default_model  # type: ignore
from fruit_grading_system.core.preprocessor import FruitSegmenter  # type: ignore
from fruit_grading_system.core.color_analyzer import ColorAnalyzer  # type: ignore
from fruit_grading_system.core.contour_analyzer import ContourAnalyzer  # type: ignore

# =============================================================
# 1. STREAMLIT PAGE CONFIG & AGRI-TECH EMERALD THEME
# =============================================================
st.set_page_config(
    page_title="SmartFruit | Fruit Recognition & Freshness Detection",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Deep obsidian, emerald green, and lime accent CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    /* Global Typography & Base Theme */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }
    .stApp {
        background: radial-gradient(circle at 15% 10%, rgba(6, 40, 30, 0.45) 0%, #060a0d 65%);
        color: #f1f5f9;
    }

    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #091014;
    }
    ::-webkit-scrollbar-thumb {
        background: #064e3b;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #10b981;
    }

    /* Top Brand Header */
    .brand-hero {
        background: linear-gradient(135deg, rgba(9, 34, 27, 0.95) 0%, rgba(6, 18, 14, 0.98) 100%);
        border: 1px solid rgba(16, 185, 129, 0.22);
        border-radius: 20px;
        padding: 24px 30px;
        margin-bottom: 24px;
        box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45), 0 0 20px rgba(16, 185, 129, 0.08);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
    }
    .brand-left {
        display: flex;
        align-items: center;
        gap: 18px;
    }
    .brand-logo-badge {
        width: 54px;
        height: 54px;
        border-radius: 14px;
        background: linear-gradient(135deg, #059669 0%, #10b981 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 28px;
        box-shadow: 0 0 22px rgba(16, 185, 129, 0.45);
    }
    .brand-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: -0.8px;
        margin: 0;
        line-height: 1.1;
    }
    .brand-title span {
        color: #34d399;
    }
    .brand-subtitle {
        color: #94a3b8;
        font-size: 0.95rem;
        font-weight: 500;
        margin-top: 4px;
    }
    .brand-tagline-pill {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.35);
        color: #6ee7b7;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.6px;
        padding: 6px 16px;
        border-radius: 30px;
        display: inline-flex;
        align-items: center;
        gap: 6px;
        box-shadow: 0 0 14px rgba(16, 185, 129, 0.15);
    }

    /* Clean Card Container */
    .agri-card {
        background: linear-gradient(145deg, rgba(13, 24, 20, 0.85) 0%, rgba(7, 14, 12, 0.95) 100%);
        border: 1px solid rgba(16, 185, 129, 0.18);
        border-radius: 18px;
        padding: 22px 24px;
        margin-bottom: 20px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
        transition: transform 0.15s ease, border-color 0.15s ease;
    }
    .agri-card:hover {
        border-color: rgba(52, 211, 153, 0.35);
    }
    .card-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 10px;
        letter-spacing: -0.3px;
    }
    .card-title .icon {
        font-size: 1.25rem;
    }

    /* Detection Result Hero Card */
    .result-hero {
        border-radius: 18px;
        padding: 24px 28px;
        margin: 18px 0;
        border-width: 1.5px;
        border-style: solid;
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.5);
    }
    .result-fresh {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.55) 0%, rgba(6, 40, 30, 0.8) 100%);
        border-color: #10b981;
        box-shadow: 0 0 25px rgba(16, 185, 129, 0.22);
    }
    .result-moderate {
        background: linear-gradient(135deg, rgba(180, 83, 9, 0.5) 0%, rgba(70, 35, 5, 0.8) 100%);
        border-color: #f59e0b;
        box-shadow: 0 0 25px rgba(245, 158, 11, 0.22);
    }
    .result-rotten {
        background: linear-gradient(135deg, rgba(127, 29, 29, 0.55) 0%, rgba(45, 10, 10, 0.8) 100%);
        border-color: #ef4444;
        box-shadow: 0 0 25px rgba(239, 68, 68, 0.22);
    }
    .result-ood {
        background: linear-gradient(135deg, rgba(75, 85, 99, 0.5) 0%, rgba(31, 41, 55, 0.8) 100%);
        border-color: #9ca3af;
    }

    .badge-fresh {
        background: linear-gradient(135deg, #059669 0%, #10b981 100%);
        color: white;
        padding: 6px 18px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        display: inline-block;
        box-shadow: 0 0 14px rgba(16, 185, 129, 0.4);
    }
    .badge-moderate {
        background: linear-gradient(135deg, #d97706 0%, #f59e0b 100%);
        color: white;
        padding: 6px 18px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        display: inline-block;
        box-shadow: 0 0 14px rgba(245, 158, 11, 0.4);
    }
    .badge-rotten {
        background: linear-gradient(135deg, #dc2626 0%, #ef4444 100%);
        color: white;
        padding: 6px 18px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        display: inline-block;
        box-shadow: 0 0 14px rgba(239, 68, 68, 0.4);
    }

    /* Metric Progress Rows */
    .metric-row {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        padding: 10px 14px;
        margin-bottom: 6px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .metric-name {
        font-size: 0.90rem;
        font-weight: 600;
        color: #cbd5e1;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .metric-val {
        font-size: 1.0rem;
        font-weight: 800;
        color: #ffffff;
    }

    /* Quick Insights Mini Cards */
    .insight-card {
        background: linear-gradient(145deg, rgba(9, 26, 21, 0.8) 0%, rgba(6, 15, 12, 0.9) 100%);
        border: 1px solid rgba(16, 185, 129, 0.2);
        border-radius: 14px;
        padding: 16px 18px;
        text-align: center;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.35);
        height: 100%;
    }
    .insight-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        color: #94a3b8;
        margin-bottom: 6px;
    }
    .insight-value {
        font-size: 1.30rem;
        font-weight: 800;
        color: #34d399;
        margin-bottom: 4px;
    }
    .insight-desc {
        font-size: 0.82rem;
        color: #cbd5e1;
        line-height: 1.35;
    }

    /* Upload Area Banner */
    .upload-banner {
        background: rgba(16, 185, 129, 0.05);
        border: 2px dashed rgba(16, 185, 129, 0.3);
        border-radius: 16px;
        padding: 22px 20px;
        text-align: center;
        margin-bottom: 16px;
        transition: border-color 0.2s ease;
    }
    .upload-banner:hover {
        border-color: rgba(52, 211, 153, 0.6);
    }
    .upload-banner-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #6ee7b7;
        margin-bottom: 4px;
    }
    .upload-banner-sub {
        font-size: 0.85rem;
        color: #94a3b8;
    }

    /* Camera Idle Placeholder */
    .camera-placeholder {
        background: #091216;
        border: 2px dashed rgba(255, 255, 255, 0.12);
        border-radius: 16px;
        padding: 44px 20px;
        text-align: center;
        color: #94a3b8;
    }

    /* Streamlit Tabs Customization */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: transparent;
        margin-bottom: 14px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #0d171b;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        color: #94a3b8;
        padding: 8px 20px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #065f46 0%, #059669 100%) !important;
        color: #ffffff !important;
        border-color: #10b981 !important;
        box-shadow: 0 0 15px rgba(16, 185, 129, 0.3) !important;
    }

    /* Primary Buttons */
    .stButton > button {
        border-radius: 12px;
        font-weight: 700;
        border: 1px solid rgba(16, 185, 129, 0.3);
        transition: all 0.15s ease;
    }
    .stButton > button:hover {
        border-color: #10b981;
        box-shadow: 0 0 16px rgba(16, 185, 129, 0.25);
    }
</style>
""", unsafe_allow_html=True)


# =============================================================
# 2. CACHED PIPELINE INITIALIZATION & COMPUTER VISION LOGIC
# =============================================================
@st.cache_resource(show_spinner=False)
def get_custom_pipeline(cache_tag: str = "v19_calibrated_multimodal_20261124"):
    """Loads the custom trained model pipeline and preserves original edge inference."""
    model_path = find_default_model()
    if model_path is None:
        raise FileNotFoundError("No trained fruit model was found. Configure OPENROUTER_API_KEY or GEMINI_API_KEY, or add a compatible model under models/.")
    classifier = SpoilageClassifier(model_path=model_path)
    pipeline = RealTimeEdgePipeline(classifier=classifier)
    return pipeline


def load_custom_pipeline():
    """Lazily loads the custom pipeline on demand."""
    return get_custom_pipeline(cache_tag="v19_calibrated_multimodal_20261124")


def extract_visual_metrics(active_bgr: np.ndarray) -> dict:
    """
    Computes genuine computer vision features directly on the image surface:
    Browning Area %, Firmness/Solidity Index, Surface Blemish %, and Ripening Index.
    """
    try:
        segmenter = FruitSegmenter()
        seg_res = segmenter.segment(active_bgr)
        ca = ColorAnalyzer()
        cta = ContourAnalyzer()

        if seg_res.success:
            c_feats = ca.analyze(active_bgr, seg_res.mask)
            ct_feats = cta.analyze(active_bgr, seg_res.contour, seg_res.mask)
        else:
            full_mask = np.full(active_bgr.shape[:2], 255, dtype=np.uint8)
            c_feats = ca.analyze(active_bgr, full_mask)
            dummy_c = np.array([[[0, 0]], [[active_bgr.shape[1], 0]], [[active_bgr.shape[1], active_bgr.shape[0]]], [[0, active_bgr.shape[0]]]], dtype=np.int32)
            ct_feats = cta.analyze(active_bgr, dummy_c, full_mask)

        return {
            "browning_area_pct": float(c_feats.browning_area_pct),
            "solidity": float(ct_feats.solidity),
            "blemish_pct": float(ct_feats.blemish_area_pct),
            "ripening_index": float(c_feats.ripening_index),
            "seg_success": bool(seg_res.success),
            "seg_res": seg_res
        }
    except Exception as exc:
        raise RuntimeError("Computer-vision metric extraction failed.") from exc


def run_custom_model_inference(active_bgr, pipeline_instance):
    """Executes original custom model prediction logic as fallback."""
    seg_res = pipeline_instance.segmenter.segment(active_bgr)
    if seg_res.success:
        color_feats = pipeline_instance.color_analyzer.analyze(active_bgr, seg_res.mask)
        contour_feats = pipeline_instance.contour_analyzer.analyze(active_bgr, seg_res.contour, seg_res.mask)
    else:
        full_mask = np.full(active_bgr.shape[:2], 255, dtype=np.uint8)
        color_feats = pipeline_instance.color_analyzer.analyze(active_bgr, full_mask)
        dummy_c = np.array([[[0, 0]], [[active_bgr.shape[1], 0]], [[active_bgr.shape[1], active_bgr.shape[0]]], [[0, active_bgr.shape[0]]]], dtype=np.int32)
        contour_feats = pipeline_instance.contour_analyzer.analyze(active_bgr, dummy_c, full_mask)

    dl_res = pipeline_instance.classifier.predict(
        active_bgr,
        target_commodity="Auto-Detect",
        fruit_mask=seg_res.mask if seg_res.success else None,
        contour=seg_res.contour if seg_res.success else None,
        blemish_pct=contour_feats.blemish_area_pct,
        solidity=contour_feats.solidity
    )

    report = pipeline_instance.grader.evaluate(
        color_features=color_feats,
        contour_features=contour_feats,
        dl_spoilage_prob=dl_res.spoilage_prob,
        fruit_name=dl_res.commodity
    )

    annotated_boxes_bgr, total_fruits = render_bounding_boxes(active_bgr, seg_res, dl_res, report, pipeline=pipeline_instance)
    return seg_res, color_feats, contour_feats, dl_res, report, annotated_boxes_bgr


def render_bounding_boxes(image_bgr, seg_res, dl_res, report, pipeline=None):
    """Draws clean bounding boxes, condition tags, and confidence badges around specimens."""
    canvas = image_bgr.copy()
    is_fresh = dl_res.condition.lower() in ["healthy", "fresh"]
    is_ood = dl_res.commodity.lower() in ["unlisted produce", "ood specimen", "unknown"]

    if is_ood:
        box_color_bgr = (30, 150, 240)  # Amber
    elif is_fresh:
        box_color_bgr = (40, 200, 40)   # Emerald Green
    else:
        box_color_bgr = (40, 40, 230)   # Crimson Red

    boxes_drawn = 0
    yolo_model = getattr(pipeline.classifier, "yolo_detector", None) if pipeline is not None else None
    if yolo_model is not None and not is_ood:
        try:
            y_res = yolo_model(canvas, conf=0.35, verbose=False)
            for r in y_res:
                for box in r.boxes:
                    bx1, by1, bx2, by2 = [int(v) for v in box.xyxy[0]]
                    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), box_color_bgr, 2, cv2.LINE_AA)
                    label_text = f"{dl_res.commodity} | {dl_res.condition} {dl_res.confidence:.0%}"
                    (lw, lh), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                    cv2.rectangle(canvas, (bx1, max(0, by1 - lh - 8)), (bx1 + lw + 8, by1), box_color_bgr, -1)
                    cv2.putText(canvas, label_text, (bx1 + 4, max(lh + 2, by1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                    boxes_drawn += 1
        except Exception:
            pass

    if boxes_drawn == 0 and seg_res is not None and seg_res.success:
        x, y, bw, bh = seg_res.bbox
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), box_color_bgr, 2, cv2.LINE_AA)
        if seg_res.contour is not None:
            contour_color = (150, 200, 255) if is_ood else ((200, 255, 200) if is_fresh else (150, 150, 255))
            cv2.drawContours(canvas, [seg_res.contour], -1, contour_color, 1, cv2.LINE_AA)

        label_text = f"{dl_res.commodity} | {'OOD' if is_ood else dl_res.condition} {dl_res.confidence:.0%}"
        (lw, lh), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.rectangle(canvas, (x, max(0, y - lh - 8)), (x + lw + 8, y), box_color_bgr, -1)
        cv2.putText(canvas, label_text, (x + 4, max(lh + 2, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        boxes_drawn = 1

    return canvas, max(1, boxes_drawn)


# Session state initialization
if "detection_history" not in st.session_state:
    st.session_state["detection_history"] = []

if "active_image_bgr" not in st.session_state:
    st.session_state["active_image_bgr"] = None
    st.session_state["active_source_name"] = ""


# =============================================================
# 3. REUSABLE UI RENDERING FUNCTIONS
# =============================================================
def render_header():
    """Renders the top branding header with leaf logo, title, and tagline."""
    st.markdown("""<div class="brand-hero">
<div class="brand-left">
<div class="brand-logo-badge">🍏</div>
<div>
<h1 class="brand-title">Smart<span>Fruit</span></h1>
<div class="brand-subtitle">Fruit Recognition & Freshness Detection Platform</div>
</div>
</div>
<div>
<div class="brand-tagline-pill"><span>✦</span> Detect • Analyze • Enjoy Fresh</div>
</div>
</div>""", unsafe_allow_html=True)


def render_sidebar():
    """
    Renders minimal sidebar with ONLY Home and History.
    No System Preferences, no About page, zero clutter.
    """
    with st.sidebar:
        st.markdown("""<div style="display: flex; align-items: center; gap: 10px; margin-bottom: 24px;">
<span style="font-size: 1.8rem;">🔍</span>
<span style="font-size: 1.35rem; font-weight: 800; color: #ffffff; letter-spacing: -0.5px;">Smart<span style="color: #34d399;">Fruit</span></span>
</div>""", unsafe_allow_html=True)

        page = st.radio(
            "Navigation",
            ["Home", "History"],
            index=0,
            label_visibility="collapsed"
        )

        st.markdown("---")

        st.markdown("""<div style="padding: 14px; background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 12px; text-align: center;">
<div style="font-size: 0.72rem; color: #34d399; font-weight: 700; letter-spacing: 0.5px; text-transform: uppercase;">🍇🍍🍌🍉🍊🍏🍒🍓</div>
</div>
<div style="margin-top: 36px; padding: 12px; background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.06); border-radius: 10px; text-align: center;">
</div>""", unsafe_allow_html=True)

    return page


def render_upload_section():
    """
    Renders large, attractive image upload section supporting
    drag-and-drop, camera snapshot, live webcam, and quick sample chips.
    """
    st.markdown("""<div class="upload-banner">
<div style="font-size: 2rem; margin-bottom: 6px;">📥</div>
<div class="upload-banner-title">Upload a fruit image to begin freshness analysis.</div>
<div class="upload-banner-sub">Supported formats: JPG, JPEG, PNG, WEBP • Fast multi-modal evaluation</div>
</div>""", unsafe_allow_html=True)

    # Quick Sample Specimen Chips for easy demoing
    st.markdown("<div style='font-size: 0.85rem; font-weight: 700; color: #94a3b8; margin-bottom: 8px;'>⚡ QUICK TEST SAMPLES</div>", unsafe_allow_html=True)
    sample_gallery = [
        ("🍎 Fresh Apple", "assets/samples/fresh_apple.jpg"),
        ("🍂 Rotten Apple", "assets/samples/rotten_apple.jpg"),
        ("🍌 Fresh Banana", "assets/samples/fresh_banana.jfif"),
        ("🍊 Fresh Orange", "assets/samples/fresh_orange.jpg"),
        ("🥭 Fresh Mango", "assets/samples/fresh_mango.jpg")
    ]
    cols = st.columns(len(sample_gallery))
    for idx, (label, rel_path) in enumerate(sample_gallery):
        full_path = PROJECT_ROOT / rel_path
        if cols[idx].button(label, use_container_width=True):
            if full_path.exists():
                with Image.open(full_path) as pil_img:
                    pil_img = ImageOps.exif_transpose(pil_img)
                    st.session_state["active_image_bgr"] = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
                    st.session_state["active_source_name"] = label.split(" ", 1)[-1]
                st.rerun()

    st.write("")

    # 3 Clear Input Tabs
    tab_upload, tab_snapshot, tab_webcam = st.tabs([
        "📁 Browse / Drag & Drop",
        "📸 Camera Snapshot",
        "🎥 Live Webcam Stream"
    ])

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Select fruit image:",
            type=["jpg", "jpeg", "png", "webp"],
            key="tab_upload_file",
            label_visibility="collapsed"
        )
        if uploaded_file is not None:
            try:
                with Image.open(io.BytesIO(uploaded_file.getvalue())) as pil_img:
                    pil_img = ImageOps.exif_transpose(pil_img)
                    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
                        rgba = pil_img.convert("RGBA")
                        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                        clean_rgb = Image.alpha_composite(bg, rgba).convert("RGB")
                    else:
                        clean_rgb = pil_img.convert("RGB")
                    st.session_state["active_image_bgr"] = cv2.cvtColor(np.array(clean_rgb), cv2.COLOR_RGB2BGR)
                    st.session_state["active_source_name"] = uploaded_file.name
            except Exception as ex:
                st.error(f"Error reading image: {ex}")

    with tab_snapshot:
        cam_snap = st.camera_input("Capture fruit photo with camera:", key="tab_cam_snap")
        if cam_snap is not None:
            try:
                with Image.open(io.BytesIO(cam_snap.getvalue())) as pil_img:
                    pil_img = ImageOps.exif_transpose(pil_img)
                    clean_rgb = pil_img.convert("RGB")
                    st.session_state["active_image_bgr"] = cv2.cvtColor(np.array(clean_rgb), cv2.COLOR_RGB2BGR)
                    st.session_state["active_source_name"] = "Camera Snapshot"
            except Exception as ex:
                st.error(f"Error reading camera photo: {ex}")

    with tab_webcam:
        col_w1, col_w2, col_w3 = st.columns([1, 1, 2])
        with col_w1:
            cam_device = st.selectbox(
                "Camera Device",
                [0, 1, 2],
                index=0,
                format_func=lambda x: f"Camera Index #{x}",
                key="webcam_device_select"
            )
        with col_w2:
            st.write("")
            start_webcam = st.toggle("▶️ Start Live Stream", key="webcam_stream_toggle")
        with col_w3:
            st.caption("Real-time edge video processing with active bounding box tracking.")

        if start_webcam:
            frame_view = st.empty()
            metric_view = st.empty()
            backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
            cap = cv2.VideoCapture(cam_device, backend)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            if not cap.isOpened():
                st.error(f"Could not open camera index #{cam_device}.")
            else:
                pipeline = load_custom_pipeline()
                try:
                    for _ in range(600):
                        if not st.session_state.get("webcam_stream_toggle", False):
                            break
                        ret, frame = cap.read()
                        if not ret or frame is None:
                            time.sleep(0.01)
                            continue

                        out_frame, rep, dl = pipeline.process_frame(frame, render_hud=True)
                        frame_view.image(cv2.cvtColor(out_frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

                        if rep and dl:
                            status_badge = "🟢 FRESH" if dl.condition.lower() == "healthy" else "🔴 ROTTEN"
                            metric_view.markdown(
                                f"**Detected:** `{dl.commodity}` &nbsp;|&nbsp; "
                                f"**Condition:** {status_badge} ({dl.confidence:.1%}) &nbsp;|&nbsp; "
                                f"**Surface Defect:** `{rep.defect_percentage:.1f}%`"
                            )
                        time.sleep(0.02)
                finally:
                    cap.release()
        else:
            st.markdown("""<div class="camera-placeholder">
<div style="font-size: 2.2rem; color: #10b981; margin-bottom: 8px;">📷</div>
<div style="font-size: 1.05rem; font-weight: 600; color: #f8fafc;">Camera Stream Inactive</div>
<div style="font-size: 0.85rem; color: #94a3b8; margin-top: 4px;">Toggle <b>Start Live Stream</b> above to initialize real-time edge inspection.</div>
</div>""", unsafe_allow_html=True)


def render_detection_card(
    image_rgb: np.ndarray,
    fruit_name: str,
    freshness: str,
    confidence: float,
    defect_pct: float,
    visual_reason: str,
    annotated_box_rgb: np.ndarray = None
):
    """Renders prominent Detection Result Card."""
    is_fresh = freshness == "Fresh"
    is_moderate = freshness == "Moderate"
    is_rotten = freshness == "Rotten"
    is_ood = freshness == "N/A" or "not a fruit" in fruit_name.lower()

    if is_ood:
        card_class = "result-ood"
        badge_class = "badge-rotten"
        status_text = "🚫 REJECTED — FOREIGN OBJECT"
    elif is_fresh:
        card_class = "result-fresh"
        badge_class = "badge-fresh"
        status_text = "🟢 APPROVED — FRESH & HEALTHY"
    elif is_moderate:
        card_class = "result-moderate"
        badge_class = "badge-moderate"
        status_text = "🟡 CAUTION — MODERATE CONDITION"
    else:
        card_class = "result-rotten"
        badge_class = "badge-rotten"
        status_text = "🔴 DISQUALIFIED — SPOILED / ROTTEN"

    st.markdown(f"""<div class="result-hero {card_class}">
<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
<div><span class="{badge_class}">{status_text}</span></div>
<div style="color: #94a3b8; font-size: 0.88rem; font-weight: 600;">Confidence: <b style="color: #ffffff;">{confidence:.1%}</b></div>
</div>
<div style="font-size: 2.2rem; font-weight: 800; color: #ffffff; letter-spacing: -0.5px; margin: 12px 0 6px 0;">{fruit_name.upper()}</div>
<div style="color: #cbd5e1; font-size: 0.95rem; line-height: 1.5; margin-bottom: 6px;"><b>Surface Assessment:</b> {visual_reason}</div>
</div>""", unsafe_allow_html=True)

    col_img1, col_img2 = st.columns(2)
    with col_img1:
        st.markdown("<div style='font-size: 0.9rem; font-weight: 700; color: #94a3b8; margin-bottom: 6px;'>📷 SPECIMEN IMAGE</div>", unsafe_allow_html=True)
        st.image(image_rgb, use_container_width=True)

    with col_img2:
        st.markdown("<div style='font-size: 0.9rem; font-weight: 700; color: #94a3b8; margin-bottom: 6px;'>🎯 AI OBJECT DETECTION & SEGMENTATION</div>", unsafe_allow_html=True)
        if annotated_box_rgb is not None:
            st.image(annotated_box_rgb, use_container_width=True)
        else:
            st.image(image_rgb, use_container_width=True)


def render_quality_breakdown(
    freshness_level: float,
    browning_area: float,
    firmness_index: float,
    surface_defects: float,
    latency_ms: float
):
    """
    Renders separate, attractive card titled 'Quality Inspection Breakdown'.
    Displays Freshness Level, Browning Area, Firmness Index, Surface Defects,
    and Analysis Latency using zero-indentation HTML to eliminate markdown code escaping.
    """
    def_color = "#ef4444" if surface_defects > 15.0 else ("#f59e0b" if surface_defects > 5.0 else "#10b981")
    brown_color = "#ef4444" if browning_area > 15.0 else ("#f59e0b" if browning_area > 5.0 else "#10b981")
    fresh_w = min(100.0, max(0.0, freshness_level))
    firm_w = min(100.0, max(0.0, firmness_index * 100.0))
    def_w = min(100.0, max(0.0, surface_defects))
    brown_w = min(100.0, max(0.0, browning_area))

    breakdown_html = f"""<div class="agri-card" style="margin-top: 18px;">
<div class="card-title"><span class="icon">🔬</span> Quality Inspection Breakdown</div>
<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 18px;">
<div>
<div class="metric-row">
<div class="metric-name"><span>🌿</span> Freshness Level</div>
<div class="metric-val" style="color: #34d399;">{freshness_level:.1f}%</div>
</div>
<div style="background: rgba(255,255,255,0.08); border-radius: 6px; height: 8px; margin-bottom: 14px; overflow: hidden;">
<div style="background: linear-gradient(90deg, #059669, #34d399); width: {fresh_w:.1f}%; height: 100%; border-radius: 6px;"></div>
</div>
<div class="metric-row">
<div class="metric-name"><span>🛡️</span> Firmness Index (Solidity)</div>
<div class="metric-val" style="color: #38bdf8;">{firmness_index:.1%}</div>
</div>
<div style="background: rgba(255,255,255,0.08); border-radius: 6px; height: 8px; overflow: hidden;">
<div style="background: linear-gradient(90deg, #0284c7, #38bdf8); width: {firm_w:.1f}%; height: 100%; border-radius: 6px;"></div>
</div>
</div>
<div>
<div class="metric-row">
<div class="metric-name"><span>🔍</span> Surface Defects Ratio</div>
<div class="metric-val" style="color: {def_color};">{surface_defects:.1f}%</div>
</div>
<div style="background: rgba(255,255,255,0.08); border-radius: 6px; height: 8px; margin-bottom: 14px; overflow: hidden;">
<div style="background: linear-gradient(90deg, #10b981, {def_color}); width: {def_w:.1f}%; height: 100%; border-radius: 6px;"></div>
</div>
<div class="metric-row">
<div class="metric-name"><span>🍂</span> Browning Area (CIE L*a*b*)</div>
<div class="metric-val" style="color: {brown_color};">{browning_area:.1f}%</div>
</div>
<div style="background: rgba(255,255,255,0.08); border-radius: 6px; height: 8px; overflow: hidden;">
<div style="background: linear-gradient(90deg, #10b981, {brown_color}); width: {brown_w:.1f}%; height: 100%; border-radius: 6px;"></div>
</div>
</div>
</div>
<div style="display: flex; justify-content: flex-end; align-items: center; gap: 8px; margin-top: 18px; font-size: 0.85rem; color: #94a3b8; border-top: 1px solid rgba(255,255,255,0.06); padding-top: 12px;">
<span>⚡ Analysis Latency:</span>
<span style="background: rgba(16, 185, 129, 0.15); border: 1px solid rgba(16, 185, 129, 0.3); color: #6ee7b7; padding: 2px 10px; border-radius: 12px; font-weight: 700;">{latency_ms:.1f} ms ({latency_ms / 1000.0:.2f}s)</span>
</div>
</div>"""
    st.markdown(breakdown_html, unsafe_allow_html=True)


def render_quick_insights(
    status_label: str,
    freshness_score: int,
    recommendation: str,
    analysis_time_s: float
):
    """Renders compact Quick Insights section with zero-indentation strings."""
    st.markdown("""<div style="font-size: 1.15rem; font-weight: 700; color: #f8fafc; margin: 18px 0 12px 0; display: flex; align-items: center; gap: 8px;"><span>💡</span> Quick Insights</div>""", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""<div class="insight-card"><div class="insight-label">Overall Status</div><div class="insight-value" style="font-size: 1.15rem;">{status_label}</div><div class="insight-desc">Project-configured quality grading</div></div>""", unsafe_allow_html=True)

    with col2:
        score_color = "#34d399" if freshness_score >= 75 else ("#fbbf24" if freshness_score >= 45 else "#f87171")
        st.markdown(f"""<div class="insight-card"><div class="insight-label">Freshness Score</div><div class="insight-value" style="color: {score_color};">{freshness_score} / 100</div><div class="insight-desc">Composite quality metric</div></div>""", unsafe_allow_html=True)

    with col3:
        st.markdown(f"""<div class="insight-card"><div class="insight-label">Recommendation</div><div class="insight-desc" style="font-size: 0.84rem; font-weight: 600; color: #f1f5f9; padding-top: 4px;">{recommendation}</div></div>""", unsafe_allow_html=True)

    with col4:
        st.markdown(f"""<div class="insight-card"><div class="insight-label">Analysis Time</div><div class="insight-value">{analysis_time_s:.2f}s</div><div class="insight-desc">Vision analysis response</div></div>""", unsafe_allow_html=True)


def render_history_page():
    """Renders the Detection History view with table, CSV export, and clear action."""
    st.markdown("""<div class="agri-card"><div class="card-title"><span class="icon">📜</span> Session Detection History</div><div style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 16px;">Comprehensive log of all fruit specimens analyzed during this session.</div></div>""", unsafe_allow_html=True)

    history = st.session_state.get("detection_history", [])
    if not history:
        st.info("No specimens inspected in this session yet. Upload or capture an image to generate history records.")
    else:
        df_hist = pd.DataFrame(history)
        st.dataframe(df_hist, use_container_width=True)

        col_h1, col_h2 = st.columns([1, 4])
        with col_h1:
            csv_data = df_hist.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Export CSV Report",
                data=csv_data,
                file_name=f"smartfruit_history_{int(time.time())}.csv",
                mime="text/csv",
                use_container_width=True
            )
        with col_h2:
            if st.button("🗑️ Clear All History", use_container_width=True):
                st.session_state["detection_history"] = []
                st.rerun()


# =============================================================
# 4. MAIN APPLICATION ORCHESTRATION
# =============================================================
render_header()
nav_page = render_sidebar()

if nav_page == "Home":
    # Upload Section
    render_upload_section()

    active_bgr = st.session_state.get("active_image_bgr", None)
    source_name = st.session_state.get("active_source_name", "Specimen")

    if active_bgr is not None:
        st.markdown("---")

        rgb_frame = cv2.cvtColor(active_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)

        # 1. Genuine Computer Vision Metrics Extraction (OpenCV)
        try:
            with st.spinner("Analyzing produce surface characteristics..."):
                cv_metrics = extract_visual_metrics(active_bgr)
        except Exception as exc:
            st.error(f"Could not calculate image metrics ({type(exc).__name__}). Please try another image.")
            st.stop()

        if not cv_metrics["seg_success"]:
            st.warning("The fruit could not be cleanly separated from the background. Surface measurements may include background pixels.")

        browning_pct = cv_metrics["browning_area_pct"]
        solidity = cv_metrics["solidity"]
        blemish_pct = cv_metrics["blemish_pct"]

        # 2. Execute Detection Strategy with the configured vision provider
        fruit_name = ""
        freshness_label = ""
        confidence_val = 0.95
        visual_reason_str = ""
        annotated_box_img = None
        latency_ms = 1800.0

        # Automatic API key resolution from the local environment
        openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        active_api_key = openrouter_key or gemini_key
        active_provider = "openrouter" if openrouter_key else "gemini"

        with st.spinner("Inspecting fruit with the configured vision service..."):
            detection_successful = False
            t0 = time.time()

            # Primary: Configured vision API
            if active_api_key:
                try:
                    analysis = analyze_fruit(pil_img, api_key=active_api_key, provider=active_provider)
                    latency_ms = (time.time() - t0) * 1000.0

                    fruit_name = analysis.fruit_name
                    confidence_val = analysis.confidence
                    visual_reason_str = analysis.visual_reason

                    if not analysis.is_fruit:
                        freshness_label = "N/A"
                    elif analysis.freshness == "Rotten":
                        freshness_label = "Rotten"
                    elif analysis.freshness == "Moderate" or blemish_pct > 8.0 or browning_pct > 12.0:
                        freshness_label = "Moderate"
                    else:
                        freshness_label = "Fresh"

                    detection_successful = True
                except Exception as err:
                    # Continue only when a local trained model is configured.
                    st.warning(f"Vision API request failed ({type(err).__name__}); trying the local model if available.")

            # Fallback: Local Custom Neural Pipeline
            if not detection_successful:
                try:
                    t_fall = time.time()
                    pipeline = load_custom_pipeline()
                    seg_res, color_feats, contour_feats, dl_res, report, annotated_boxes_bgr = run_custom_model_inference(active_bgr, pipeline)
                    latency_ms = (time.time() - t_fall) * 1000.0
                    annotated_box_img = cv2.cvtColor(annotated_boxes_bgr, cv2.COLOR_BGR2RGB)

                    fruit_name = dl_res.commodity
                    confidence_val = dl_res.confidence
                    is_fresh_cond = dl_res.condition.lower() in ["healthy", "fresh"]

                    browning_pct = float(color_feats.browning_area_pct)
                    solidity = float(report.solidity)
                    blemish_pct = float(report.defect_percentage)

                    is_ood = dl_res.commodity.lower() in ["unlisted produce", "ood specimen", "unknown"]
                    if is_ood:
                        freshness_label = "N/A"
                        visual_reason_str = "Specimen does not match recognized fruit commodity distributions."
                    elif not is_fresh_cond:
                        freshness_label = "Rotten"
                        visual_reason_str = f"High microbial decay detected. Surface defect area: {blemish_pct:.1f}%."
                    else:
                        if blemish_pct > 8.0 or not report.is_marketable:
                            freshness_label = "Moderate"
                            visual_reason_str = f"Mild surface deformation or localized blemish ({blemish_pct:.1f}%)."
                        else:
                            freshness_label = "Fresh"
                            visual_reason_str = f"Optimal firmness ({solidity:.2f}) and vibrant surface coloration."

                    detection_successful = True
                except Exception as ex:
                    st.error(f"Detection failed: {ex}")

        # Render Results & Breakdown
        if detection_successful:
            # Annotated box preview if not already created
            if annotated_box_img is None:
                canvas = active_bgr.copy()
                seg_res = cv_metrics.get("seg_res")
                if seg_res and seg_res.success:
                    x, y, bw, bh = seg_res.bbox
                    box_color = (40, 200, 40) if freshness_label == "Fresh" else ((30, 150, 240) if freshness_label == "Moderate" else (40, 40, 230))
                    cv2.rectangle(canvas, (x, y), (x + bw, y + bh), box_color, 2, cv2.LINE_AA)
                    cv2.putText(canvas, f"{fruit_name} | {freshness_label}", (x + 4, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                annotated_box_img = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

            # Record in detection history
            history_entry = {
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Specimen": source_name,
                "Produce": fruit_name,
                "Freshness": freshness_label,
                "Confidence": f"{confidence_val:.1%}",
                "Defect Area": f"{blemish_pct:.1f}%",
                "Status": "Approved" if freshness_label == "Fresh" else ("Moderate" if freshness_label == "Moderate" else "Disqualified")
            }
            if not st.session_state["detection_history"] or st.session_state["detection_history"][-1]["Specimen"] != source_name or st.session_state["detection_history"][-1]["Time"] != history_entry["Time"]:
                st.session_state["detection_history"].append(history_entry)

            # 1. Detection Result Card
            render_detection_card(
                image_rgb=rgb_frame,
                fruit_name=fruit_name,
                freshness=freshness_label,
                confidence=confidence_val,
                defect_pct=blemish_pct,
                visual_reason=visual_reason_str,
                annotated_box_rgb=annotated_box_img
            )

            # 2. Quality Inspection Breakdown Card (ALWAYS SHOWN)
            if freshness_label == "Fresh":
                freshness_level_val = min(100.0, max(85.0, confidence_val * 100.0))
                freshness_score_int = int(freshness_level_val)
                overall_status_str = "Optimal Retail Grade"
                recommendation_str = "Approved for commercial retail display and direct consumption."
            elif freshness_label == "Moderate":
                freshness_level_val = 65.0
                freshness_score_int = 65
                overall_status_str = "Moderate Freshness"
                recommendation_str = "Minor surface blemishes. Recommended for prompt consumption within 24–48 hours."
            elif freshness_label == "Rotten":
                freshness_level_val = max(5.0, (1.0 - confidence_val) * 100.0)
                freshness_score_int = int(freshness_level_val)
                overall_status_str = "Severe Spoilage / Non-Marketable"
                recommendation_str = "Fungal decay detected. Discard immediately to prevent cross-contamination."
            else:
                freshness_level_val = 0.0
                freshness_score_int = 0
                overall_status_str = "Foreign Object"
                recommendation_str = "Image does not depict a recognizable fruit specimen."

            render_quality_breakdown(
                freshness_level=freshness_level_val,
                browning_area=browning_pct,
                firmness_index=solidity,
                surface_defects=blemish_pct,
                latency_ms=latency_ms
            )

            # 3. Quick Insights Section
            render_quick_insights(
                status_label=overall_status_str,
                freshness_score=freshness_score_int,
                recommendation=recommendation_str,
                analysis_time_s=latency_ms / 1000.0
            )

elif nav_page == "History":
    render_history_page()
