"""
Main CLI demonstration runner for the Fruit Freshness & AGMARK Grading System.
Supports single image inspection, real-time webcam edge processing, and
packhouse data augmentation demonstration and project-configured quality grading.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

# Register the repository root under the package name used by internal imports.
import importlib.util

PROJECT_ROOT = Path(__file__).resolve().parent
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

import cv2
import numpy as np

from fruit_grading_system import (
    RealTimeEdgePipeline,
    FruitSegmenter,
    ColorAnalyzer,
    ContourAnalyzer,
    AGMARKGrader,
    USDAGrader,
    SpoilageClassifier,
    PackhouseAugmentor,
    ThreadedCapture
)


def find_default_model() -> Optional[Path]:
    """Auto-detects pre-trained model in workspace if available."""
    candidates = [
        PROJECT_ROOT / "models/trained_v9_expanded/best_model_twostage_v9.keras",
        PROJECT_ROOT / "models/trained_v8_fruits/best_model_twostage_dualhead.keras",
        PROJECT_ROOT / "models/trained_v8_fruits/best_model_flat_18class.keras",
        PROJECT_ROOT / "models/trained_v8_fruits/best_model_twostage_dualhead.keras"
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def inspect_image(
    image_path: Path,
    model_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    show_window: bool = False
):

    """Processes a static fruit image and produces a project inspection report."""
    print(f"\n[+] Loading specimen: {image_path}")
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[!] Error: Could not read image from {image_path}")
        return

    # Initialize classifier
    resolved_model = model_path or find_default_model()
    if resolved_model is None:
        print("[!] No trained fruit model found. Supply --model or add a compatible model under models/.")
        return
    print(f"[+] Using trained Deep Learning model: {resolved_model}")

    classifier = SpoilageClassifier(model_path=resolved_model)
    pipeline = RealTimeEdgePipeline(classifier=classifier)

    # Execute processing pass
    annotated_frame, report, dl_res = pipeline.process_frame(image, render_hud=True)

    if report is None or dl_res is None:
        print("[!] No fruit detected in image. Please check lighting or background.")
        return

    # Print Inspection & Project Quality Report
    print("\n" + "=" * 65)
    print("      FRUIT INSPECTION REPORT (PROJECT GRADING PROFILE)")
    print("=" * 65)
    print(f"Specimen:              {image_path.name}")
    print(f"Identified Commodity:  {dl_res.commodity} ({dl_res.condition})")
    print(f"DL Spoilage Prob:      {dl_res.spoilage_prob:.1%} (Confidence: {dl_res.confidence:.1%})")
    print(f"Inference Latency:     {dl_res.latency_ms:.2f} ms")
    print("-" * 65)
    print("PHYSIOLOGICAL & MORPHOLOGICAL METRICS:")
    print(f"  Aggregate Blemish:   {report.defect_percentage:.2f}% (project-configured AGMARK-style threshold)")
    print(f"  Browning Index (BI): {report.browning_index:.2f}")
    print(f"  Solidity / Firmness: {report.solidity:.3f}")
    print(f"  Shrinkage Index:     {report.shrinkage_index:.3f}")
    print("-" * 65)
    print("PROJECT GRADE (AGMARK-INSPIRED PROFILES):")
    print(f"  ASSIGNED GRADE:      >>> {report.grade.value} <<<")
    print(f"  Composite Score:     {report.quality_score:.1f} / 100.0")
    print(f"  Marketable Status:   {'PASSED - FRESH RETAIL' if report.is_marketable else 'REJECTED / PROCESSING ONLY'}")
    if report.primary_demotion_reason:
        print(f"  Demotion Cause:      {report.primary_demotion_reason}")
    print("\nAudit Trail:")
    for note in report.audit_notes:
        print(f"  - {note}")
    print("=" * 65)

    # Save output if requested
    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), annotated_frame)
        print(f"[+] Saved annotated inspection image to: {out_p}")

    if show_window:
        cv2.imshow("AGMARK Fruit Freshness Inspection HUD", annotated_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_webcam(camera_id: int = 0, model_path: Optional[Path] = None):

    """Runs real-time inspection pipeline over a live camera stream."""
    resolved_model = model_path or find_default_model()
    if resolved_model is None:
        print("[!] No trained fruit model found. Supply --model or add a compatible model under models/.")
        return
    classifier = SpoilageClassifier(model_path=resolved_model)
    pipeline = RealTimeEdgePipeline(classifier=classifier)

    print(f"\n[+] Starting threaded edge camera stream on device index {camera_id}...")
    print("[*] Press 'q' or ESC in display window to exit.\n")

    cam = ThreadedCapture(src=camera_id, resolution=(640, 480)).start()

    try:
        while True:
            grabbed, frame = cam.read()
            if not grabbed or frame is None:
                continue

            out_frame, report, dl_res = pipeline.process_frame(frame, render_hud=True)

            cv2.imshow("Real-Time Fruit Freshness Grading (Edge Stream)", out_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
    finally:
        cam.stop()
        cv2.destroyAllWindows()
        print("[+] Edge stream stopped.")


def demo_augmentation(image_path: Path, output_dir: Path):
    """Demonstrates packhouse and grocery perturbations on an image."""
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"[!] Cannot open {image_path}")
        return

    segmenter = FruitSegmenter()
    seg_res = segmenter.segment(img)
    mask = seg_res.mask if seg_res.success else None

    augmentor = PackhouseAugmentor()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Warm sodium warehouse lighting (2400K)
    warm_img = augmentor.simulate_lighting_cct(img, 2400)
    cv2.imwrite(str(output_dir / "aug_1_warehouse_sodium_2400k.jpg"), warm_img)

    # 2. Cool industrial packhouse lighting (6500K)
    cool_img = augmentor.simulate_lighting_cct(img, 6500)
    cv2.imwrite(str(output_dir / "aug_2_packhouse_led_6500k.jpg"), cool_img)

    # 3. Directional sorting line shadow
    shadow_img = augmentor.add_directional_shadow(img)
    cv2.imwrite(str(output_dir / "aug_3_conveyor_shadow.jpg"), shadow_img)

    # 4. Specular misting glare
    glare_img = augmentor.add_specular_glare(img, mask)
    cv2.imwrite(str(output_dir / "aug_4_produce_misting_glare.jpg"), glare_img)

    # 5. Blue PVC conveyor belt clutter
    if mask is not None:
        conveyor_img = augmentor.inject_packhouse_background(img, mask, "blue_conveyor")
        cv2.imwrite(str(output_dir / "aug_5_blue_conveyor_belt.jpg"), conveyor_img)

        rubber_img = augmentor.inject_packhouse_background(img, mask, "black_rubber")
        cv2.imwrite(str(output_dir / "aug_6_rubber_sorting_belt.jpg"), rubber_img)

    # 6. Conveyor motion blur
    blur_img = augmentor.add_conveyor_motion_blur(img)
    cv2.imwrite(str(output_dir / "aug_7_conveyor_motion_blur.jpg"), blur_img)

    # 7. Composite pipeline
    composite_img, _ = augmentor.augment(img, mask)
    cv2.imwrite(str(output_dir / "aug_8_full_composite.jpg"), composite_img)

    print(f"[+] Generated 8 realistic packhouse augmented variations in: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Fruit Freshness Detection & AGMARK Quality Grading System (Govt. of India / FSSAI)")
    parser.add_argument("--image", type=str, help="Path to static fruit image for inspection")
    parser.add_argument("--webcam", action="store_true", help="Launch real-time webcam edge inspection")
    parser.add_argument("--camera-id", type=int, default=0, help="Camera index for webcam mode")
    parser.add_argument("--model", type=str, default=None, help="Path to .keras or .pt model file")
    parser.add_argument("--output", type=str, default=None, help="Save inspected image to path")
    parser.add_argument("--augment-demo", action="store_true", help="Run grocery/packhouse data augmentation demo")
    parser.add_argument("--aug-output-dir", type=str, default="augmented_samples", help="Directory for augmented demo images")

    args = parser.parse_args()

    if args.augment_demo:
        img_p = Path(args.image) if args.image else Path("assets/samples/fresh_apple.jpg")
        demo_augmentation(img_p, Path(args.aug_output_dir))
    elif args.webcam:
        model_p = Path(args.model) if args.model else None
        run_webcam(camera_id=args.camera_id, model_path=model_p)
    elif args.image:
        model_p = Path(args.model) if args.model else None
        inspect_image(Path(args.image), model_p, args.output)
    else:
        # Default test run on sample image in repository
        default_img = Path("assets/samples/fresh_apple.jpg")
        if default_img.exists():
            print("[*] No arguments specified. Running demonstration on test specimen...")
            inspect_image(default_img, output_path=Path("inspection_sample_result.jpg"))
        else:
            parser.print_help()


if __name__ == "__main__":
    main()
