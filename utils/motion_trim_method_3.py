"""Method 3: Sliding-window scored delivery detection.

Scoring per frame per track (0–4 pts):
  +1  arm-up (MediaPipe; 0 if pose fails — partial-score allowed)
  +1  rising trajectory (last 3 grads all positive and non-decreasing)
  +1  gradient > GRAD_THRESH
  +1  spatial OK (y2 > umpire_top_y)  — also a hard-reject gate

Hard-reject gates (applied before any scoring):
  • max IoU with any stump box > IOU_REJECT_THRESH  → discard
  • NOT spatial OK (y2 <= umpire_top_y)              → discard

Sliding window (per track, width = WINDOW_SIZE = 5 frames):
  • window_sum = sum of last WINDOW_SIZE frame scores
  • Candidate frame accepted when window_sum >= WINDOW_THRESHOLD (default 10/20)
  • Global best = frame with highest window_sum; tiebreak: highest single-frame grad

Input video: replay.mp4 (not input.mp4)
Output artifacts (all suffixed _method_3):
  • annotated_{folder}_method_3.mp4   – annotated debug video
  • final_input_delivery_method_3.mp4 – trimmed delivery clip
  • motion_trim_info_method_3.log     – INFO-level log
  • motion_trim_debug_method_3.log    – DEBUG-level log
"""

import argparse
import collections
import glob
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks.python.core import base_options
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Types and constants
# ---------------------------------------------------------------------------

BBox = Tuple[int, int, int, int]

WINDOW_SIZE: int = 5
WINDOW_THRESHOLD: int = 10     # >= 10 out of max 20 (5 frames × 4 pts)
GRAD_THRESH: float = 0.0       # grad must be strictly > this to earn +1
IOU_REJECT_THRESH: float = 0.03


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class CandidateState:
    frame_idx: int
    grad: float
    window_sum: int
    reason: str = ""


@dataclass
class TrackState:
    last_height: Optional[float] = None
    grad_history: List[float] = field(default_factory=list)
    score_window: Any = field(
        default_factory=lambda: collections.deque(maxlen=WINDOW_SIZE)
    )
    best_candidate: Optional[CandidateState] = None


# ---------------------------------------------------------------------------
# Main extractor class
# ---------------------------------------------------------------------------

class Method3DeliveryExtractor:
    def __init__(self, run_dir: str, log_suffix: str = "method_3") -> None:
        self.run_dir = run_dir
        self.log_suffix = log_suffix
        self.debug_logger = self._build_logger(
            f"motion_trim_debug_{log_suffix}",
            os.path.join(run_dir, f"motion_trim_debug_{log_suffix}.log"),
            level=logging.DEBUG,
        )
        self.info_logger = self._build_logger(
            f"motion_trim_info_{log_suffix}",
            os.path.join(run_dir, f"motion_trim_info_{log_suffix}.log"),
            level=logging.INFO,
        )
        self._pose_landmarker: Optional[Any] = None
        self._yolo_person: Optional[YOLO] = None
        self._yolo_stump: Optional[YOLO] = None

    # ------------------------------------------------------------------
    # Logger helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_logger(name: str, file_path: str, level: int) -> logging.Logger:
        logger = logging.getLogger(name)
        logger.setLevel(level)
        logger.handlers.clear()
        fh = logging.FileHandler(file_path, mode="a", encoding="utf-8")
        fh.setLevel(level)
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        logger.propagate = False
        return logger

    def _log_step_start(self, step: str) -> float:
        self.info_logger.info("STEP_START | %s", step)
        return time.perf_counter()

    def _log_step_end(self, step: str, t0: float) -> None:
        self.info_logger.info("STEP_END | %s | %.4fs", step, time.perf_counter() - t0)

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _model_path(self, model_name: str) -> str:
        here = os.path.dirname(os.path.abspath(__file__))
        root = os.path.abspath(os.path.join(here, ".."))
        return os.path.join(root, "AI_models", model_name)

    def _get_person_model(self) -> YOLO:
        if self._yolo_person is None:
            path = self._model_path("yolov8n.pt")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Person model not found: {path}")
            self.info_logger.info("Loading person model: %s", path)
            self._yolo_person = YOLO(path)
        return self._yolo_person

    def _get_stump_model(self) -> YOLO:
        if self._yolo_stump is None:
            path = self._model_path("stump-detection.pt")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Stump model not found: {path}")
            self.info_logger.info("Loading stump model: %s", path)
            self._yolo_stump = YOLO(path)
        return self._yolo_stump

    def _get_pose_landmarker(self) -> Any:
        if self._pose_landmarker is None:
            path = self._model_path("pose_landmarker_lite.task")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Pose landmarker not found: {path}")
            self.info_logger.info("Loading pose landmarker: %s", path)
            options = PoseLandmarkerOptions(
                base_options=base_options.BaseOptions(model_asset_path=path),
                running_mode=RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._pose_landmarker = PoseLandmarker.create_from_options(options)
        return self._pose_landmarker

    def close(self) -> None:
        if self._pose_landmarker is not None:
            try:
                close_fn = getattr(self._pose_landmarker, "close", None)
                if callable(close_fn):
                    close_fn()
            finally:
                self._pose_landmarker = None

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    @staticmethod
    def iou(box_a: BBox, box_b: BBox) -> float:
        x_a = max(box_a[0], box_b[0])
        y_a = max(box_a[1], box_b[1])
        x_b = min(box_a[2], box_b[2])
        y_b = min(box_a[3], box_b[3])
        inter = max(0, x_b - x_a) * max(0, y_b - y_a)
        if inter <= 0:
            return 0.0
        area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
        area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
        denom = float(area_a + area_b - inter)
        if denom <= 0:
            return 0.0
        return inter / denom

    @staticmethod
    def scale_boxes(
        stump_boxes: List[BBox], ref_w: int, ref_h: int, out_w: int, out_h: int
    ) -> List[BBox]:
        if ref_w <= 0 or ref_h <= 0:
            return stump_boxes
        sx = out_w / ref_w
        sy = out_h / ref_h
        return [
            (int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy))
            for x1, y1, x2, y2 in stump_boxes
        ]

    # ------------------------------------------------------------------
    # Stump image discovery (same preference order as method_2)
    # ------------------------------------------------------------------

    def _find_stump_image(self, folder: str) -> Optional[str]:
        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
        candidates: List[str] = []
        for path in sorted(glob.glob(os.path.join(folder, "*"))):
            if not os.path.isfile(path):
                continue
            base = os.path.basename(path).lower()
            ext = os.path.splitext(base)[1]
            if "stump" in base and ext in image_exts:
                candidates.append(path)

        if not candidates:
            return None

        annotated = [p for p in candidates if "stump_annotated" in os.path.basename(p).lower()]
        if annotated:
            return annotated[0]

        starts_with_stump = [
            p for p in candidates if os.path.basename(p).lower().startswith("stump")
        ]
        if starts_with_stump:
            return starts_with_stump[0]

        return candidates[0]

    # ------------------------------------------------------------------
    # Stump detection
    # ------------------------------------------------------------------

    def detect_top2_stumps(
        self, stump_image_path: str
    ) -> Tuple[List[BBox], Tuple[int, int]]:
        t0 = self._log_step_start("detect_top2_stumps")
        img = cv2.imread(stump_image_path)
        if img is None:
            raise ValueError(f"Failed to read stump image: {stump_image_path}")
        h, w = img.shape[:2]
        self.info_logger.info(
            "Using stump image: %s | size=%dx%d", stump_image_path, w, h
        )
        if (w, h) != (1280, 720):
            self.info_logger.warning(
                "Stump image is not 720p (1280x720). Found %dx%d", w, h
            )

        model = self._get_stump_model()
        results = model(img, verbose=False)
        detections: List[Tuple[BBox, float]] = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0]) if box.conf is not None else 0.0
                detections.append(((x1, y1, x2, y2), conf))

        if not detections:
            self.info_logger.error("No stumps detected in: %s", stump_image_path)
            self._log_step_end("detect_top2_stumps", t0)
            return [], (w, h)

        detections.sort(key=lambda item: item[1], reverse=True)
        top2 = [box for box, _ in detections[:2]]
        top2 = sorted(top2, key=lambda b: b[1])   # batsman-end first (smaller y)
        self.debug_logger.debug(
            "Top2 stump boxes (batsman first, umpire second): %s", top2
        )
        self._log_step_end("detect_top2_stumps", t0)
        return top2, (w, h)

    # ------------------------------------------------------------------
    # Pose helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _lm_to_px(lm, roi_bbox: BBox, roi_shape) -> Tuple[int, int]:
        x1, y1, _, _ = roi_bbox
        roi_h, roi_w = roi_shape[:2]
        px = int(lm.x * roi_w) + x1
        py = int(lm.y * roi_h) + y1
        return px, py

    def arm_up_pose(
        self, lm, roi_bbox: BBox, roi_shape, vis_thresh: float = 0.3
    ) -> bool:
        pairs = [(15, 13, 11), (16, 14, 12)]
        for w_id, e_id, s_id in pairs:
            w_lm = lm[w_id]
            e_lm = lm[e_id]
            s_lm = lm[s_id]
            if (
                w_lm.visibility < vis_thresh
                or e_lm.visibility < vis_thresh
                or s_lm.visibility < vis_thresh
            ):
                continue
            _, wy = self._lm_to_px(w_lm, roi_bbox, roi_shape)
            _, ey = self._lm_to_px(e_lm, roi_bbox, roi_shape)
            _, sy = self._lm_to_px(s_lm, roi_bbox, roi_shape)
            if wy < ey < sy:
                return True
        return False

    @staticmethod
    def _rising_last3(grads: List[float]) -> bool:
        if len(grads) < 3:
            return False
        g1, g2, g3 = grads[-3], grads[-2], grads[-1]
        return g1 > 0 and g2 > 0 and g3 > 0 and (g1 <= g2 <= g3)

    # ------------------------------------------------------------------
    # Clip extraction
    # ------------------------------------------------------------------

    def _extract_clip(
        self,
        video_path: str,
        out_path: str,
        release_frame: int,
        pre_frames: int = 15,
        post_frames: int = 60,
        min_seconds: float = 2.0,
    ) -> Optional[str]:
        t0 = self._log_step_start("extract_clip")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self.info_logger.error("Failed to open video for clip: %s", video_path)
            self._log_step_end("extract_clip", t0)
            return None

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        start = max(0, release_frame - pre_frames)
        end = min(total - 1, release_frame + post_frames)
        min_frames = int(min_seconds * fps)
        if (end - start + 1) < min_frames:
            half = min_frames // 2
            start = max(0, release_frame - half)
            end = min(total - 1, start + min_frames - 1)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

        curr = start
        while curr <= end:
            ret, frame = cap.read()
            if not ret:
                break
            writer.write(frame)
            curr += 1

        cap.release()
        writer.release()
        self.info_logger.info("Clip saved: %s | frames=[%d,%d]", out_path, start, end)
        self._log_step_end("extract_clip", t0)
        return out_path

    # ------------------------------------------------------------------
    # Main detection loop
    # ------------------------------------------------------------------

    def find_delivery_frame(
        self,
        video_path: str,
        stump_boxes: List[BBox],
        stump_ref_size: Tuple[int, int],
        annotated_out_path: str,
        iou_reject_thresh: float = IOU_REJECT_THRESH,
    ) -> Optional[int]:
        t0 = self._log_step_start("find_delivery_frame")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")

        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        ref_w, ref_h = stump_ref_size
        mapped_stumps = self.scale_boxes(stump_boxes, ref_w, ref_h, frame_w, frame_h)
        self.debug_logger.debug("Mapped stump boxes (video-scale): %s", mapped_stumps)

        person_model = self._get_person_model()
        pose_model = self._get_pose_landmarker()

        os.makedirs(os.path.dirname(os.path.abspath(annotated_out_path)), exist_ok=True)
        writer = cv2.VideoWriter(
            annotated_out_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (frame_w, frame_h),
        )

        # Umpire stump = box with larger y1 (lower on screen)
        umpire_stump: Optional[BBox] = (
            max(mapped_stumps, key=lambda b: b[1]) if mapped_stumps else None
        )
        umpire_top_y: Optional[int] = umpire_stump[1] if umpire_stump is not None else None
        self.info_logger.info(
            "Umpire stump box: %s  umpire_top_y=%s", umpire_stump, umpire_top_y
        )

        track_state: Dict[int, TrackState] = {}
        frame_idx: int = 0
        final_frame: Optional[int] = None
        final_track: Optional[int] = None
        final_window_sum: int = -1
        final_grad: float = float("-inf")

        max_score_per_window = WINDOW_SIZE * 4

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                results = person_model.track(
                    frame,
                    persist=True,
                    classes=[0],
                    tracker="botsort.yaml",
                    conf=0.4,
                    verbose=False,
                )

                # Draw stump overlays
                for sb in mapped_stumps:
                    sx1, sy1, sx2, sy2 = sb
                    cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (0, 255, 255), 2)
                    cv2.putText(
                        frame, "stump",
                        (sx1, max(0, sy1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2,
                    )

                # Draw umpire_top_y guide line
                if umpire_top_y is not None:
                    cv2.line(
                        frame, (0, umpire_top_y), (frame_w, umpire_top_y),
                        (255, 100, 0), 1,
                    )
                    cv2.putText(
                        frame, "umpire_top",
                        (4, max(0, umpire_top_y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 100, 0), 1,
                    )

                # Frame counter
                cv2.putText(
                    frame, f"f:{frame_idx}",
                    (10, frame_h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
                )

                if results[0].boxes.id is None:
                    cv2.putText(
                        frame, "no_track",
                        (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 1,
                    )
                    writer.write(frame)
                    frame_idx += 1
                    continue

                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)

                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    if x2 <= x1 or y2 <= y1:
                        continue

                    person_box: BBox = (x1, y1, x2, y2)

                    # ---- Hard filter 1: IoU with any stump ----
                    max_iou = max(
                        [self.iou(person_box, s) for s in mapped_stumps], default=0.0
                    )
                    if max_iou > iou_reject_thresh:
                        self.debug_logger.debug(
                            "Frame %d Trk %d HARD_REJECT iou=%.4f",
                            frame_idx, track_id, max_iou,
                        )
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 80, 80), 1)
                        cv2.putText(
                            frame, f"id:{track_id} iou_rej",
                            (x1, max(0, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1,
                        )
                        continue

                    # ---- Hard filter 2: spatial (same as method_2) ----
                    # Person's lower bbox edge must be below the top of the umpire stump
                    spatial_ok = True
                    if umpire_top_y is not None:
                        spatial_ok = y2 > umpire_top_y
                    if not spatial_ok:
                        self.debug_logger.debug(
                            "Frame %d Trk %d HARD_REJECT spatial y2=%d umpire_top_y=%s",
                            frame_idx, track_id, y2, str(umpire_top_y),
                        )
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 60, 180), 1)
                        cv2.putText(
                            frame, f"id:{track_id} spa_rej",
                            (x1, max(0, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 180), 1,
                        )
                        continue

                    # ---- Update TrackState (height, gradient) ----
                    state = track_state.setdefault(track_id, TrackState())
                    height = float(y2 - y1)
                    grad = (
                        0.0 if state.last_height is None
                        else (height - state.last_height)
                    )
                    state.last_height = height
                    state.grad_history.append(grad)

                    # ---- Pose estimation (partial score if fails) ----
                    arm_up = False
                    pose_ok = False
                    roi = frame[y1:y2, x1:x2]
                    if roi.size > 0:
                        try:
                            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                            mp_img = mp.Image(
                                image_format=mp.ImageFormat.SRGB, data=roi_rgb
                            )
                            pose_result = pose_model.detect(mp_img)
                            if pose_result.pose_landmarks:
                                pose_ok = True
                                first = pose_result.pose_landmarks[0]
                                lm = (
                                    first.landmarks
                                    if hasattr(first, "landmarks") else first
                                )
                                arm_up = self.arm_up_pose(lm, person_box, roi.shape)
                        except Exception as exc:
                            self.debug_logger.debug(
                                "Frame %d Trk %d pose_exc: %s", frame_idx, track_id, exc
                            )

                    rising = self._rising_last3(state.grad_history)
                    grad_ok = grad > GRAD_THRESH

                    # ---- Frame score (0–4) ----
                    # +1 spatial is always True here (hard-filtered above)
                    frame_score = int(arm_up) + int(rising) + int(grad_ok) + 1
                    state.score_window.append(frame_score)
                    window_sum = sum(state.score_window)

                    self.debug_logger.debug(
                        "Frame %d Trk %d | h=%.2f grad=%.2f arm_up=%s rising3=%s "
                        "grad_ok=%s pose_ok=%s | frame_sc=%d win=%d/%d | "
                        "umpire_top_y=%s y2=%d",
                        frame_idx, track_id,
                        height, grad, arm_up, rising, grad_ok, pose_ok,
                        frame_score, window_sum, max_score_per_window,
                        str(umpire_top_y), y2,
                    )

                    # ---- Annotate track on frame ----
                    candidate_color = (0, 255, 0) if window_sum >= WINDOW_THRESHOLD else (0, 200, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), candidate_color, 2)

                    label_y = max(0, y1 - 76)
                    cv2.putText(
                        frame, f"id:{track_id}",
                        (x1, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, candidate_color, 2,
                    )
                    cv2.putText(
                        frame, f"g:{grad:+.1f}  arm:{int(arm_up)}  rise:{int(rising)}  gok:{int(grad_ok)}",
                        (x1, max(0, y1 - 56)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, candidate_color, 1,
                    )
                    cv2.putText(
                        frame, f"sc:{frame_score}/4",
                        (x1, max(0, y1 - 38)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, candidate_color, 2,
                    )
                    cv2.putText(
                        frame, f"win:{window_sum}/{max_score_per_window}",
                        (x1, max(0, y1 - 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, candidate_color, 2,
                    )
                    if not pose_ok:
                        cv2.putText(
                            frame, "POSE_FAIL",
                            (x1, min(frame_h - 10, y2 + 18)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 80, 255), 1,
                        )

                    # ---- Update global best if window threshold met ----
                    if window_sum >= WINDOW_THRESHOLD:
                        is_global_better = (
                            window_sum > final_window_sum
                            or (window_sum == final_window_sum and grad > final_grad)
                        )
                        if is_global_better:
                            final_window_sum = window_sum
                            final_grad = grad
                            final_frame = frame_idx
                            final_track = track_id
                            self.debug_logger.debug(
                                "Frame %d Trk %d → NEW GLOBAL BEST win_sum=%d grad=%.3f",
                                frame_idx, track_id, window_sum, grad,
                            )

                        # Per-track best
                        prev = state.best_candidate
                        if (
                            prev is None
                            or window_sum > prev.window_sum
                            or (window_sum == prev.window_sum and grad > prev.grad)
                        ):
                            state.best_candidate = CandidateState(
                                frame_idx=frame_idx,
                                grad=grad,
                                window_sum=window_sum,
                                reason=(
                                    f"arm_up={arm_up},rising={rising},"
                                    f"grad_ok={grad_ok},spatial=True,pose_ok={pose_ok}"
                                ),
                            )
                            self.debug_logger.debug(
                                "Trk %d per-track best updated frame=%d win=%d",
                                track_id, frame_idx, window_sum,
                            )

                # ---- Global best overlay ----
                if final_frame is not None:
                    cv2.putText(
                        frame,
                        f"BEST_CAND  f:{final_frame}  t:{final_track}  "
                        f"win:{final_window_sum}/{max_score_per_window}",
                        (20, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2,
                    )

                writer.write(frame)
                frame_idx += 1

        finally:
            cap.release()
            writer.release()

        if final_frame is None:
            self.info_logger.warning(
                "No delivery frame found (window threshold %d never met)", WINDOW_THRESHOLD
            )
        else:
            self.info_logger.info(
                "Delivery frame: frame=%d track=%s win_sum=%d grad=%.4f",
                final_frame, final_track, final_window_sum, final_grad,
            )

        self._log_step_end("find_delivery_frame", t0)
        return final_frame

    # ------------------------------------------------------------------
    # Folder-level runner
    # ------------------------------------------------------------------

    def run_on_folder(
        self, input_folder: str, output_root: str
    ) -> Dict[str, Optional[str]]:
        start_run = time.perf_counter()
        self.info_logger.info("RUN_START | method_3 | input=%s", input_folder)

        video_path = os.path.join(input_folder, "replay.mp4")
        if not os.path.exists(video_path):
            msg = f"Video not found: {video_path}"
            self.info_logger.error(msg)
            raise FileNotFoundError(msg)

        stump_path = self._find_stump_image(input_folder)
        if stump_path is None:
            msg = (
                f"No stump image file found in {input_folder} "
                "(expected filename containing 'stump')"
            )
            self.info_logger.error(msg)
            raise FileNotFoundError(msg)

        folder_name = os.path.basename(os.path.normpath(input_folder))
        run_dir = os.path.join(output_root, folder_name)
        os.makedirs(run_dir, exist_ok=True)

        annotated_out = os.path.join(run_dir, f"annotated_{folder_name}_method_3.mp4")
        clip_out = os.path.join(run_dir, f"final_input_delivery_method_3.mp4")

        stumps, ref_size = self.detect_top2_stumps(stump_path)
        if len(stumps) < 2:
            self.info_logger.warning(
                "Expected 2 stumps but detected %d — continuing with available", len(stumps)
            )

        release = self.find_delivery_frame(
            video_path=video_path,
            stump_boxes=stumps,
            stump_ref_size=ref_size,
            annotated_out_path=annotated_out,
        )

        if release is None:
            cap_tmp = cv2.VideoCapture(video_path)
            total_frames = int(cap_tmp.get(cv2.CAP_PROP_FRAME_COUNT))
            cap_tmp.release()
            release = total_frames // 2 if total_frames > 0 else 0
            self.info_logger.warning(
                "No delivery frame found; using center fallback frame=%d", release
            )

        saved_clip = self._extract_clip(video_path, clip_out, release_frame=release)

        elapsed = time.perf_counter() - start_run
        self.info_logger.info(
            "RUN_END | method_3 | folder=%s | elapsed=%.4fs", folder_name, elapsed
        )

        return {
            "method": "method_3",
            "input_folder": input_folder,
            "output_folder": run_dir,
            "stump_image": stump_path,
            "annotated_video": annotated_out if os.path.exists(annotated_out) else None,
            "delivery_frame": str(release),
            "delivery_clip": saved_clip,
        }


# ---------------------------------------------------------------------------
# Module-level entry points
# ---------------------------------------------------------------------------

def process_folder(input_folder: str, output_root: str) -> Dict[str, Optional[str]]:
    folder_name = os.path.basename(os.path.normpath(input_folder))
    run_dir = os.path.join(output_root, folder_name)
    os.makedirs(run_dir, exist_ok=True)

    extractor = Method3DeliveryExtractor(run_dir=run_dir, log_suffix="method_3")
    try:
        return extractor.run_on_folder(input_folder, output_root)
    except Exception as exc:
        extractor.info_logger.exception("RUN_FAIL | method_3 | %s", exc)
        raise
    finally:
        extractor.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Method 3 delivery extraction on a single folder"
    )
    parser.add_argument(
        "--input-folder", required=True,
        help="Folder containing replay.mp4 and a stump image",
    )
    parser.add_argument(
        "--output-root", required=True,
        help="Root directory for all output artifacts",
    )
    args = parser.parse_args()
    result = process_folder(args.input_folder, args.output_root)
    print(result)


if __name__ == "__main__":
    main()
