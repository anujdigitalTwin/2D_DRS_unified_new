import os
from typing import Optional, Tuple

import cv2
from mediapipe.python.solutions import pose as mp_pose
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# debugging support
# ---------------------------------------------------------------------------
DEBUG = True


def _dbg(msg: str):
    if DEBUG:
        print(msg)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute intersection-over-union of two boxes (x1,y1,x2,y2)."""
    x_a = max(box_a[0], box_b[0])
    y_a = max(box_a[1], box_b[1])
    x_b = min(box_a[2], box_b[2])
    y_b = min(box_a[3], box_b[3])
    inter = max(0, x_b - x_a) * max(0, y_b - y_a)
    if inter == 0:
        return 0.0
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    denom = float(area_a + area_b - inter)
    if denom <= 0:
        return 0.0
    return inter / denom


def lm_to_px(lm, roi_bbox: Tuple[int, int, int, int], roi_shape) -> Tuple[int, int]:
    """Convert ROI-normalized landmark to full-frame pixel coords."""
    x1, y1, x2, y2 = roi_bbox
    roi_h, roi_w = roi_shape[:2]
    px = int(lm.x * roi_w) + x1
    py = int(lm.y * roi_h) + y1
    return px, py


def scale_stump_boxes(stump_boxes, ref_w, ref_h, actual_w, actual_h):
    """Scale stump bounding boxes from reference resolution to actual resolution."""
    if ref_w <= 0 or ref_h <= 0:
        return stump_boxes
    scale_x = actual_w / ref_w
    scale_y = actual_h / ref_h

    scaled = []
    for (x1, y1, x2, y2) in stump_boxes:
        scaled.append((
            int(x1 * scale_x),
            int(y1 * scale_y),
            int(x2 * scale_x),
            int(y2 * scale_y),
        ))
    return scaled


def infer_stump_boxes_from_image(stump_image_path: str) -> tuple[list[Tuple[int, int, int, int]], Optional[Tuple[int, int]]]:
    """Detect stump bboxes from a stump image using the stump_detection YOLO model.

    Returns the top-2 boxes by confidence score together with the image dimensions
    as the reference size.  Since the stump image is captured at the same resolution
    as the video frame, passing the image dimensions as ref_size makes the scaling
    step in find_delivery_frame a 1:1 no-op — the boxes are used as-is.
    """
    img = cv2.imread(stump_image_path)
    if img is None:
        raise ValueError(f"Failed to read stump image: {stump_image_path}")

    h, w = img.shape[:2]

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))
    stump_model_path = os.path.join(root, "AI_models", "stump-detection.pt")
    if not os.path.exists(stump_model_path):
        raise FileNotFoundError(f"Stump detection model not found: {stump_model_path}")

    _dbg(f"loading stump_detection model from {stump_model_path}")
    stump_model = YOLO(stump_model_path)
    results = stump_model(img, verbose=False)

    boxes_conf: list[tuple[Tuple[int, int, int, int], float]] = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            boxes_conf.append(((x1, y1, x2, y2), conf))

    if not boxes_conf:
        _dbg("No stumps detected in stump image; suppression disabled")
        return [], (w, h)

    # Sort by confidence descending and keep the top 2.
    boxes_conf.sort(key=lambda item: item[1], reverse=True)
    top2 = boxes_conf[:2]

    for box, conf in top2:
        _dbg(f"stump detected box={box} conf={conf:.3f}")

    stump_boxes = [box for box, _ in top2]
    return stump_boxes, (w, h)


# ---------------------------------------------------------------------------
# notebook-equivalent pose logic
# ---------------------------------------------------------------------------
def wrist_above_shoulder_(lm, frame_shape, roi_bbox, vis_thresh: float = 0.3) -> bool:
    """Returns True if the human whose HIP lies inside roi_bbox has either wrist above shoulder."""
    _h, _w, _ = frame_shape
    x1, y1, x2, y2 = roi_bbox
    roi_h, roi_w = y2 - y1, x2 - x1

    pose_in_roi = False
    for hip_id in (
        mp_pose.PoseLandmark.LEFT_HIP,
        mp_pose.PoseLandmark.RIGHT_HIP,
    ):
        hip = lm[hip_id]
        if hip.visibility < vis_thresh:
            continue

        hx, hy = lm_to_px(hip, roi_bbox, (roi_h, roi_w))
        if x1 <= hx <= x2 and y1 <= hy <= y2:
            pose_in_roi = True
            _dbg("hip found")
            break

    if not pose_in_roi:
        _dbg("no hip found")
        return False

    joint_pairs = (
        (mp_pose.PoseLandmark.LEFT_WRIST, mp_pose.PoseLandmark.LEFT_SHOULDER),
        (mp_pose.PoseLandmark.RIGHT_WRIST, mp_pose.PoseLandmark.RIGHT_SHOULDER),
    )

    for wrist_id, shoulder_id in joint_pairs:
        wrist = lm[wrist_id]
        shoulder = lm[shoulder_id]

        if wrist.visibility < vis_thresh or shoulder.visibility < vis_thresh:
            _dbg(f"wrist or shoulder not visible {wrist_id}")
            continue

        _, wy = lm_to_px(wrist, roi_bbox, (roi_h, roi_w))
        _, sy = lm_to_px(shoulder, roi_bbox, (roi_h, roi_w))

        if wy < sy:
            _dbg(f"Wrist above shoulder {wrist_id}")
            return True

    return False


def face_backward(lm, frame_shape, roi_bbox, vis_thresh: float = 0.3) -> bool:
    """Face BACKWARD if both eyes are not confidently visible in the ROI pose."""
    _ = frame_shape, roi_bbox  # kept for signature compatibility

    # NOTE:
    # pose.process(roi_rgb) returns landmarks normalized to the ROI itself.
    # Checking those landmarks against full-frame ROI bounds makes almost all
    # eyes appear out-of-box, which incorrectly forces face_back=True.
    le = lm[mp_pose.PoseLandmark.LEFT_EYE]
    re = lm[mp_pose.PoseLandmark.RIGHT_EYE]
    nose = lm[mp_pose.PoseLandmark.NOSE]

    left_eye_valid = le.visibility > vis_thresh
    right_eye_valid = re.visibility > vis_thresh

    _dbg(
        f"face vis -> nose:{nose.visibility:.3f} "
        f"left_eye:{le.visibility:.3f} right_eye:{re.visibility:.3f}"
    )

    # If any eye is visible enough, treat as NOT backward.
    if left_eye_valid or right_eye_valid:
        return False

    return True


def delivery_pose_valid(lm, frame_shape, roi_bbox, vis_thresh: float = 0.3) -> tuple[bool, bool, bool]:
    """Notebook-equivalent final decision for one human pose."""
    wrist_ok = wrist_above_shoulder_(
        lm,
        frame_shape,
        roi_bbox,
        vis_thresh=vis_thresh,
    )
    face_ok = face_backward(
        lm,
        frame_shape,
        roi_bbox,
        vis_thresh=vis_thresh,
    )

    _dbg(f"Wrist OK: {wrist_ok}, Face OK: {face_ok}")
    return wrist_ok and face_ok, wrist_ok, face_ok


# ---------------------------------------------------------------------------
# core algorithm
# ---------------------------------------------------------------------------
def find_delivery_frame(
    video_path: str,
    annotate_output: Optional[str] = None,
    stump_bboxes: Optional[list[Tuple[int, int, int, int]]] = None,
    stump_ref_size: Optional[Tuple[int, int]] = None,
    skip_frames: int = 0,
    conf_yolo: float = 0.3,
    vis_thresh: float = 0.3,
    min_consecutive: int = 1,
) -> Optional[int]:
    """Scan video and return relative release frame index, or None if not found."""
    _dbg(f"opening video {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Failed to open video for delivery search")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.set(cv2.CAP_PROP_POS_FRAMES, skip_frames)
    frame_idx = skip_frames
    valid_counter = 0
    release_rel_idx: Optional[int] = None  # set once delivery is found

    # Stump suppression setup
    if stump_bboxes is None:
        _dbg("⚠️ no stump boxes provided; suppression disabled")
        stump_bboxes = []
    elif stump_ref_size is not None:
        ref_w, ref_h = stump_ref_size
        stump_bboxes = scale_stump_boxes(stump_bboxes, ref_w, ref_h, frame_w, frame_h)
    else:
        # Keep motion_trim7 default convention: assume 1280x720 reference for upstream boxes.
        stump_bboxes = scale_stump_boxes(stump_bboxes, 1280, 720, frame_w, frame_h)

    print("Stump boxes (after ref→frame mapping):", stump_bboxes)

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))
    yolo_path = os.path.join(root, "AI_models", "yolov8n.pt")
    _dbg(f"loading yolo model from {yolo_path}")
    if not os.path.exists(yolo_path):
        raise FileNotFoundError(f"YOLO checkpoint not found: {yolo_path}")
    yolo = YOLO(yolo_path)

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    writer = None
    ann_red = (0, 0, 255)
    ann_yellow = (0, 255, 255)
    ann_green = (0, 255, 0)
    ann_font_scale = 0.8
    ann_thickness = 2

    try:
        while cap.isOpened() and frame_idx < total_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if DEBUG and frame_idx % 50 == 0:
                _dbg(f"processing frame {frame_idx}")

            if annotate_output and writer is None:
                os.makedirs(os.path.dirname(annotate_output) or ".", exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(annotate_output, fourcc, fps, (frame_w, frame_h))

            results = yolo(frame, conf=conf_yolo, classes=[0], verbose=False)

            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    x1 = max(0, min(x1, frame_w - 1))
                    x2 = max(0, min(x2, frame_w - 1))
                    y1 = max(0, min(y1, frame_h - 1))
                    y2 = max(0, min(y2, frame_h - 1))

                    if x2 <= x1 or y2 <= y1:
                        continue

                    roi_bbox = (x1, y1, x2, y2)

                    if annotate_output:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), ann_green, 2)

                    if stump_bboxes:
                        iou_vals = [iou(roi_bbox, sb) for sb in stump_bboxes]
                        max_iou = max(iou_vals) if iou_vals else 0.0
                        _dbg(f"stump_iou_list={iou_vals} max={max_iou:.3f}")
                        if annotate_output:
                            cv2.putText(
                                frame,
                                f"iou:{max_iou:.2f}",
                                (x1, max(0, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                ann_font_scale,
                                ann_yellow,
                                ann_thickness,
                            )
                        if max_iou > 0.03:
                            if annotate_output:
                                cv2.putText(
                                    frame,
                                    "SUPPRESSED",
                                    (x1, min(frame_h - 10, y2 + 20)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    ann_font_scale,
                                    ann_yellow,
                                    ann_thickness,
                                )
                            continue

                    roi = frame[y1:y2, x1:x2]
                    if roi.size == 0:
                        continue

                    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                    pose_res = pose.process(roi_rgb)

                    if not pose_res.pose_landmarks:
                        valid_counter = 0
                        continue

                    lm = pose_res.pose_landmarks.landmark

                    if annotate_output:
                        for landmark in lm:
                            if landmark.visibility > 0.6:
                                px, py = lm_to_px(landmark, roi_bbox, roi.shape)
                                cv2.circle(frame, (px, py), 3, ann_red, -1)

                    is_valid, wrist_ok, face_ok = delivery_pose_valid(
                        lm,
                        frame.shape,
                        roi_bbox,
                        vis_thresh=vis_thresh,
                    )

                    if annotate_output:
                        info_text = f"wrist:{wrist_ok} face_back:{face_ok}"
                        cv2.putText(
                            frame,
                            info_text,
                            (x1, min(frame_h - 10, y2 + 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            ann_font_scale,
                            ann_red,
                            ann_thickness,
                        )

                    if is_valid:
                        valid_counter += 1
                    else:
                        valid_counter = 0

                    if is_valid and annotate_output:
                        cv2.putText(
                            frame,
                            "DELIVERY CANDIDATE",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.1,
                            ann_red,
                            3,
                        )

                    if valid_counter >= min_consecutive and release_rel_idx is None:
                        release_rel_idx = frame_idx - skip_frames
                        print(f"🏏 Delivery detected at frame {frame_idx}")

            if annotate_output and stump_bboxes:
                for sx1, sy1, sx2, sy2 in stump_bboxes:
                    cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), ann_yellow, 2)
                    cv2.putText(
                        frame,
                        "stumps",
                        (sx1, max(0, sy1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        ann_font_scale,
                        ann_yellow,
                        ann_thickness,
                    )

            # Label every frame after delivery with the detected marker
            if annotate_output and release_rel_idx is not None:
                cv2.putText(
                    frame,
                    f"DELIVERY@{skip_frames + release_rel_idx}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 200, 0),
                    2,
                )

            if annotate_output and writer is not None:
                writer.write(frame)

            frame_idx += 1

        if release_rel_idx is None:
            print("❌ Delivery frame not found")
        return release_rel_idx
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        close_fn = getattr(pose, "close", None)
        if callable(close_fn):
            close_fn()


# ---------------------------------------------------------------------------
# clipping utilities
# ---------------------------------------------------------------------------
def extract_delivery_clip(
    video_path: str,
    output_path: str,
    release_rel_idx: Optional[int],
    skip_frames: int,
    pre_frames: int,
    post_frames: int,
    min_seconds: float = 2.0,
) -> Optional[str]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Failed to open video for clipping")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if release_rel_idx is None:
        print("❌ release_rel_idx is None, cannot extract clip")
        cap.release()
        return None

    release_frame = skip_frames + release_rel_idx
    if release_frame < 0 or release_frame >= total_frames:
        print("❌ release_frame out of bounds")
        cap.release()
        return None

    start = max(0, release_frame - pre_frames)
    end = min(total_frames - 1, release_frame + post_frames)
    min_frames = int(min_seconds * fps)
    if (end - start + 1) < min_frames:
        start = max(0, release_frame - min_frames // 2)
        end = min(total_frames - 1, start + min_frames - 1)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    current = start
    while current <= end:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
        current += 1

    cap.release()
    out.release()
    duration = (end - start + 1) / fps
    print(f"🎬 Extracted clip: frames [{start}–{end}] | {duration:.2f}s")
    return output_path


def trimmer(
    video_path: str,
    output_dir: str,
    release_rel_idx: Optional[int],
    skip_frames: int,
    pre_frames: int = 10,
    post_frames: int = 90,
) -> Optional[str]:
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"delivery_{os.path.basename(video_path)}")
    print("🚀 Cricket Delivery Trimmer — Biomechanics Mode")

    saved = extract_delivery_clip(
        video_path=video_path,
        output_path=output_path,
        release_rel_idx=release_rel_idx,
        skip_frames=skip_frames,
        pre_frames=pre_frames,
        post_frames=post_frames,
        min_seconds=2.0,
    )

    if saved:
        print(f"✅ Saved: {saved}")
    else:
        print("❌ Clip not saved")
    return saved


# ---------------------------------------------------------------------------
# compatibility wrapper for LBWDetection pipeline
# ---------------------------------------------------------------------------
def validate_and_trim(
    analysis_video: str,
    clean_video: str,
    output_dir: str,
    skip_frames: int = 0,
    pre_frames: int = 10,
    post_frames: int = 90,
    stump_bboxes: Optional[list[Tuple[int, int, int, int]]] = None,
    annotate_output: Optional[str] = None,
) -> Optional[str]:
    """Entrypoint used by LBWDetection-like pipeline."""
    print("\n🎯 MOTION TRIM8 — delivery search")
    os.makedirs(output_dir, exist_ok=True)

    rel = find_delivery_frame(
        analysis_video,
        annotate_output=annotate_output,
        stump_bboxes=stump_bboxes,
        skip_frames=skip_frames,
    )

    out_path = os.path.join(output_dir, "final_input_delivery.mp4")
    saved = extract_delivery_clip(
        clean_video,
        out_path,
        release_rel_idx=rel,
        skip_frames=skip_frames,
        pre_frames=pre_frames,
        post_frames=post_frames,
    )

    if saved:
        print(f"✅ SAVED: {saved}")
    else:
        print("❌ Clip not saved")
    return saved


# ---------------------------------------------------------------------------
# CLI support
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("Motion-based delivery trimmer (notebook-logic + stump suppression)")
    parser.add_argument("--video", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--skip_initial_seconds", type=float, default=0.2)
    parser.add_argument("--pre_frames", type=int, default=10)
    parser.add_argument("--post_frames", type=int, default=90)
    parser.add_argument("--conf_yolo", type=float, default=0.3)
    parser.add_argument("--vis_thresh", type=float, default=0.3)
    parser.add_argument("--min_consecutive", type=int, default=1)
    parser.add_argument(
        "--stumps",
        nargs="+",
        type=int,
        help="multiple stump boxes as x1 y1 x2 y2 ...",
    )
    parser.add_argument(
        "--stump_image",
        type=str,
        default=None,
        help="optional stump image path from which stump bbox will be inferred",
    )

    args = parser.parse_args()

    if args.debug:
        DEBUG = True

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    skip_frames = int(args.skip_initial_seconds * fps)

    annotate_output = None
    if args.visualize:
        os.makedirs(args.output_dir, exist_ok=True)
        annotate_output = os.path.join(args.output_dir, f"annotated_{os.path.basename(args.video)}")

    stump_boxes: Optional[list[Tuple[int, int, int, int]]] = None
    stump_ref_size: Optional[Tuple[int, int]] = None

    if args.stumps:
        coords = args.stumps
        if len(coords) % 4 != 0:
            raise ValueError("Stump coordinates must be multiples of 4")

        stump_boxes = [tuple(coords[i:i + 4]) for i in range(0, len(coords), 4)]
        # motion_trim7 convention: explicit --stumps are treated as 1280x720 refs
        stump_ref_size = (1280, 720)
        print("Using stump boxes:", stump_boxes)

    if args.stump_image and not stump_boxes:
        inferred, ref_size = infer_stump_boxes_from_image(args.stump_image)
        stump_boxes = inferred
        stump_ref_size = ref_size
        print("Inferred stump boxes from image:", stump_boxes)
        print("Stump image size (reference):", stump_ref_size)

    idx = find_delivery_frame(
        args.video,
        annotate_output=annotate_output,
        stump_bboxes=stump_boxes,
        stump_ref_size=stump_ref_size,
        skip_frames=skip_frames,
        conf_yolo=args.conf_yolo,
        vis_thresh=args.vis_thresh,
        min_consecutive=args.min_consecutive,
    )

    trimmer(
        video_path=args.video,
        output_dir=args.output_dir,
        release_rel_idx=idx,
        skip_frames=skip_frames,
        pre_frames=args.pre_frames,
        post_frames=args.post_frames,
    )
