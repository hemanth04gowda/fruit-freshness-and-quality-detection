"""
Real-time edge video stream processing and inspection HUD overlay.
Optimized for mobile systems, Raspberry Pi 5 / Jetson Nano, and industrial webcam lines.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any
import threading
import time
import cv2
import numpy as np

from ..config import AGMARKGrade, USDAGrade, EdgeConfig
from ..core.preprocessor import FruitSegmenter, SegmentationResult
from ..core.color_analyzer import ColorAnalyzer, ColorFeatures
from ..core.contour_analyzer import ContourAnalyzer, ContourFeatures
from ..core.usda_grader import AGMARKGrader, USDAGrader, GradingReport
from ..core.classifier import SpoilageClassifier, DLInferenceResult


class ThreadedCapture:
    """
    Decoupled non-blocking video frame capture thread.
    Prevents camera driver latency from bottlenecking vision pipelines.
    """

    def __init__(self, src: Any = 0, resolution: Tuple[int, int] = (640, 480)):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.grabbed, self.frame = self.cap.read()
        self.started = False
        self.read_lock = threading.Lock()
        self.thread = None

    def start(self) -> "ThreadedCapture":
        if self.started:
            return self
        self.started = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        return self

    def _update(self):
        while self.started:
            grabbed, frame = self.cap.read()
            with self.read_lock:
                self.grabbed = grabbed
                self.frame = frame
            time.sleep(0.005)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self.read_lock:
            if not self.grabbed or self.frame is None:
                return False, None
            return True, self.frame.copy()

    def stop(self):
        self.started = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.cap.release()


# Color styling for AGMARK Grade Badges in BGR
GRADE_COLORS = {
    AGMARKGrade.EXTRA_CLASS: (40, 200, 40),    # Emerald Green
    AGMARKGrade.GRADE_I: (220, 180, 20),       # Vibrant Cyan/Teal
    AGMARKGrade.GRADE_II: (20, 180, 240),      # Gold / Amber
    AGMARKGrade.GRADE_III: (20, 110, 240),     # Orange
    AGMARKGrade.REJECTION: (40, 40, 230)       # Crimson Red
}


class RealTimeEdgePipeline:
    """
    End-to-end edge pipeline orchestrating segmentation, colorimetry,
    morphological analysis, deep-learning inference, and project quality grading.
    """

    def __init__(
        self,
        classifier: Optional[SpoilageClassifier] = None,
        config: Optional[EdgeConfig] = None,
        dl_inference_interval: int = 1
    ):
        self.config = config or EdgeConfig()
        self.segmenter = FruitSegmenter()
        self.color_analyzer = ColorAnalyzer()
        self.contour_analyzer = ContourAnalyzer()
        self.grader = USDAGrader()
        self.classifier = classifier or SpoilageClassifier()

        # Edge optimization: run DL inference every N frames, track features across intervening frames
        self.dl_interval = dl_inference_interval
        self.frame_counter = 0

        # Cached state for temporal smoothing
        self.cached_dl_res: Optional[DLInferenceResult] = None
        self.cached_report: Optional[GradingReport] = None

        # FPS metering
        self.prev_time = time.perf_counter()
        self.fps_smooth = 30.0

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        render_hud: bool = True
    ) -> Tuple[np.ndarray, Optional[GradingReport], Optional[DLInferenceResult]]:
        """
        Executes real-time processing pass on a single video frame.

        Args:
            bgr_frame: Raw frame from camera or video (H, W, 3)
            render_hud: Whether to draw HUD graphics and project grading results onto the frame

        Returns:
            Tuple of (output_frame, grading_report, dl_inference_result)
        """
        t_start = time.perf_counter()
        self.frame_counter += 1

        # 1. Foreground Fruit Segmentation
        seg_res = self.segmenter.segment(bgr_frame)

        if not seg_res.success:
            # No fruit detected in viewport
            out_frame = self._render_idle_hud(bgr_frame) if render_hud else bgr_frame
            return out_frame, None, None

        # 2. Extract Color & Contour Features
        color_feats = self.color_analyzer.analyze(bgr_frame, seg_res.mask)
        contour_feats = self.contour_analyzer.analyze(bgr_frame, seg_res.contour, seg_res.mask)

        # 3. Edge-optimized DL Inference (intermittent or continuous)
        should_run_dl = (
            self.cached_dl_res is None or
            (self.frame_counter % self.dl_interval == 0)
        )

        if should_run_dl:
            dl_res = self.classifier.predict(
                bgr_frame,
                fruit_mask=seg_res.mask,
                contour=seg_res.contour,
                blemish_pct=contour_feats.blemish_area_pct,
                solidity=contour_feats.solidity
            )
            self.cached_dl_res = dl_res
        else:
            dl_res = self.cached_dl_res

        # 4. Project-configured quality evaluation
        report = self.grader.evaluate(
            color_features=color_feats,
            contour_features=contour_feats,
            dl_spoilage_prob=dl_res.spoilage_prob,
            fruit_name=dl_res.commodity
        )
        self.cached_report = report

        # 5. Measure instantaneous FPS
        dt = time.perf_counter() - t_start
        if dt > 0:
            current_fps = 1.0 / dt
            self.fps_smooth = 0.85 * self.fps_smooth + 0.15 * current_fps

        # 6. Render HUD Overlay
        if render_hud:
            out_frame = self.render_inspection_hud(
                bgr_frame, seg_res, color_feats, contour_feats, dl_res, report
            )
        else:
            out_frame = bgr_frame

        return out_frame, report, dl_res

    def render_inspection_hud(
        self,
        bgr_frame: np.ndarray,
        seg_res: SegmentationResult,
        color_feats: ColorFeatures,
        contour_feats: ContourFeatures,
        dl_res: DLInferenceResult,
        report: GradingReport
    ) -> np.ndarray:
        """Draws visual diagnostics and a project quality-grade badge."""
        canvas = bgr_frame.copy()
        h, w = canvas.shape[:2]

        # 1. Fruit Silhouette Contour (Greenish Cyan)
        if seg_res.contour is not None:
            cv2.drawContours(canvas, [seg_res.contour], -1, (240, 220, 0), 2, cv2.LINE_AA)

        # 2. Blemish / Bruise Overlay (Highlighted in Crimson)
        if contour_feats.defect_mask is not None and np.any(contour_feats.defect_mask > 0):
            blemish_bgr = np.zeros_like(canvas)
            blemish_bgr[:, :] = (0, 0, 255)  # Red
            # Alpha blend blemishes
            alpha = 0.55
            mask_bool = contour_feats.defect_mask > 0
            canvas[mask_bool] = cv2.addWeighted(canvas, 1.0 - alpha, blemish_bgr, alpha, 0)[mask_bool]

        # 3. Bounding Box & Commodity Label
        x, y, bw, bh = seg_res.bbox
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), (220, 220, 220), 1, cv2.LINE_AA)

        # 4. Top Telemetry Card (Semi-transparent HUD banner)
        hud_overlay = canvas.copy()
        cv2.rectangle(hud_overlay, (10, 10), (330, 210), (20, 20, 20), -1)
        cv2.addWeighted(hud_overlay, 0.75, canvas, 0.25, 0, canvas)
        cv2.rectangle(canvas, (10, 10), (330, 210), (80, 80, 80), 1)

        # Telemetry Text
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(canvas, f"FPS: {self.fps_smooth:.1f} | Latency: {dl_res.latency_ms:.1f}ms", (20, 32), font, 0.45, (0, 255, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Detected: {dl_res.commodity} ({dl_res.condition})", (20, 58), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"DL Confidence: {dl_res.confidence:.1%}", (20, 80), font, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Surface Blemish: {contour_feats.blemish_area_pct:.1f}%", (20, 104), font, 0.48, (100, 200, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Browning (BI): {color_feats.browning_index_lab:.1f} | Area: {color_feats.browning_area_pct:.1f}%", (20, 126), font, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Ripening Index: {color_feats.ripening_index:.2f}", (20, 148), font, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Solidity: {contour_feats.solidity:.2f} | Shrinkage: {contour_feats.shrinkage_index:.2f}", (20, 170), font, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

        if report.primary_demotion_reason:
            reason_text = report.primary_demotion_reason[:38] + "..." if len(report.primary_demotion_reason) > 38 else report.primary_demotion_reason
            cv2.putText(canvas, f"! {reason_text}", (20, 196), font, 0.38, (80, 100, 255), 1, cv2.LINE_AA)

        # 5. AGMARK-style Project Grade Badge (Top Right)
        grade_color = GRADE_COLORS.get(report.grade, (200, 200, 200))
        badge_w, badge_h = 260, 68
        bx1, by1 = w - badge_w - 15, 15
        bx2, by2 = bx1 + badge_w, by1 + badge_h

        # Badge background
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (25, 25, 25), -1)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), grade_color, 2)

        # Grade title
        cv2.putText(canvas, "PROJECT QUALITY GRADE", (bx1 + 12, by1 + 20), font, 0.40, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(canvas, report.grade.value, (bx1 + 12, by1 + 46), font, 0.60, grade_color, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Score: {report.quality_score:.0f}/100", (bx1 + 12, by1 + 62), font, 0.38, (220, 220, 220), 1, cv2.LINE_AA)

        return canvas

    def _render_idle_hud(self, bgr_frame: np.ndarray) -> np.ndarray:
        """HUD when no fruit target is detected in scene."""
        canvas = bgr_frame.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(canvas, "SCANNING CONVEYOR... [Place fruit in view]", (30, 40), font, 0.6, (0, 220, 255), 2, cv2.LINE_AA)
        return canvas
