# motion_trim6.py
# Utility for trimming a cricket delivery clip based on bowler motion and pose.
# Logic is carried over from earlier commented implementation; exposes a
# validate_and_trim() entrypoint so it can replace the function imported in
# LBWDetection.py (currently rtdetr_ball_release_validator.validate_and_trim).
# The script uses YOLOv8 for person tracking plus MediaPipe pose to find the
# frame where the bowler raises his arm before delivery. A stump detector is
# optionally employed to ignore non-bowler persons (e.g. umpire) who overlap
# the stumps.


import os
import random
from typing import Optional, Tuple
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision import PoseLandmarker
    


import cv2
import numpy as np
# new Mediapipe Tasks API imports (version 0.10+)
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)
from mediapipe.tasks.python.core import base_options
import mediapipe as mp



from ultralytics import YOLO
import atexit


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def iou(boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
    """Compute intersection-over-union of two boxes (x1,y1,x2,y2)."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / float(areaA + areaB - inter)


def lm_to_px(lm, roi_bbox, roi_shape):
    """Convert a normalized landmark to full-frame pixel coordinates."""
    x1, y1, x2, y2 = roi_bbox
    roi_h, roi_w = roi_shape[:2]
    px = int(lm.x * roi_w) + x1
    py = int(lm.y * roi_h) + y1
    return px, py


# def delivery_candidate(lm, roi_bbox, roi_shape, frame_idx, vis_thresh: float = 0.3):
#     """Return True if the pose landmarks in the ROI look like a delivery pose.

#     The simple heuristic is:
#       * wrist above elbow above shoulder on one arm
#       * both eyes are not visible (face turned away)
#     """
#     pairs = [
#     (15, 13, 11),  # left wrist, elbow, shoulder
#     (16, 14, 12),  # right wrist, elbow, shoulder
#     ]

#     arm_up = False
#     for w_id, e_id, s_id in pairs:
#         w = lm[w_id]
#         e = lm[e_id]
#         s = lm[s_id]
#         if w.visibility < vis_thresh or e.visibility < vis_thresh or s.visibility < vis_thresh:
#             continue
#         _, wy = lm_to_px(w, roi_bbox, roi_shape)
#         _, ey = lm_to_px(e, roi_bbox, roi_shape)
#         _, sy = lm_to_px(s, roi_bbox, roi_shape)
#         if wy < ey < sy:
#             arm_up = True
#             break

#     # if nose present

    
#     nose = lm[0]  # Nose index in Tasks API
#     face_backward = nose.visibility < 0.2

#     _dbg(
#         f"[Frame {frame_idx}] "
#         f"Nose -> "
#         f"x:{nose.x:.3f} "
#         f"y:{nose.y:.3f} "
#         f"z:{nose.z:.3f} "
#         f"vis:{nose.visibility:.3f}")
#     # return tuple: (is_candidate, arm_up, face_backward)
#     return (arm_up and face_backward, arm_up, face_backward)

def estimate_yaw_strict(lm,
                        high=0.75,   # strong visibility
                        low=0.40):   # weak visibility

    nose = lm[0]
    left_eye = lm[2]
    right_eye = lm[5]
    left_ear = lm[7]
    right_ear = lm[8]

    # Visibility values
    nose_vis = nose.visibility
    leye_vis = left_eye.visibility
    reye_vis = right_eye.visibility
    lear_vis = left_ear.visibility
    rear_vis = right_ear.visibility

    # -------------------------
    # FRONT detection (strict)
    # -------------------------
    front_confident = (
        nose_vis > high and
        leye_vis > high and
        reye_vis > high and
        lear_vis < low and
        rear_vis < low
    )

    if front_confident:
        return "front"

    # -----------------------------------
    # BACK detection (clear ear evidence)
    # -----------------------------------
    ears_strong = (
        lear_vis > high and
        rear_vis > high
    )

    eyes_weak = (
        leye_vis < high and
        reye_vis < high
    )

    nose_weak = nose_vis < high

    if ears_strong and eyes_weak and nose_weak:
        return "back"

    # -----------------------------------
    # UNCERTAIN → BACK (your rule)
    # -----------------------------------
    return "back"
# def delivery_candidate(lm, roi_bbox, roi_shape, frame_idx, vis_thresh: float = 0.3):

#     pairs = [
#         (15, 13, 11),  # left arm
#         (16, 14, 12),  # right arm
#     ]

#     arm_up = False

#     for w_id, e_id, s_id in pairs:
#         w = lm[w_id]
#         e = lm[e_id]
#         s = lm[s_id]

#         if w.visibility < vis_thresh or e.visibility < vis_thresh or s.visibility < vis_thresh:
#             continue

#         _, wy = lm_to_px(w, roi_bbox, roi_shape)
#         _, ey = lm_to_px(e, roi_bbox, roi_shape)
#         _, sy = lm_to_px(s, roi_bbox, roi_shape)

#         if wy < ey < sy:
#             arm_up = True
#             break

#     nose = lm[0]  # Nose index
#     face_backward = nose.visibility < 0.2

#     _dbg(
#         f"[Frame {frame_idx}] "
#         f"Nose x:{nose.x:.3f} y:{nose.y:.3f} "
#         f"z:{nose.z:.3f} vis:{nose.visibility:.3f}"
#     )

#     return (arm_up and face_backward, arm_up, face_backward)
def delivery_candidate(lm, roi_bbox, roi_shape, frame_idx, vis_thresh: float = 0.3):

    pairs = [
        (15, 13, 11),
        (16, 14, 12),
    ]

    arm_up = False

    for w_id, e_id, s_id in pairs:
        w = lm[w_id]
        e = lm[e_id]
        s = lm[s_id]

        if w.visibility < vis_thresh or e.visibility < vis_thresh or s.visibility < vis_thresh:
            continue

        _, wy = lm_to_px(w, roi_bbox, roi_shape)
        _, ey = lm_to_px(e, roi_bbox, roi_shape)
        _, sy = lm_to_px(s, roi_bbox, roi_shape)

        if wy < ey < sy:
            arm_up = True
            break

    yaw_state = estimate_yaw_strict(lm)

    face_backward = yaw_state == "back"


    _dbg(
        f"[Frame {frame_idx}] arm_up={arm_up} yaw={yaw_state}"
    )

    return (arm_up and face_backward, arm_up, yaw_state)
# --------------------------------------------------------------------------
# core algorithm
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# debugging support
# ---------------------------------------------------------------------------
DEBUG = True

def _dbg(msg: str):
    if DEBUG:
        print(msg)

# We will lazily initialise the PoseLandmarker when needed.
_landmarker = None

def _get_landmarker() -> PoseLandmarker: # type: ignore
    # only log when the model is actually loaded, not on every fetch
    global _landmarker
    if _landmarker is None:
        here = os.path.dirname(os.path.abspath(__file__))
        root = os.path.abspath(os.path.join(here, ".."))
        model_path = os.path.join(root, "AI_models", "pose_landmarker_lite.task")
        _dbg(f"loading landmarker model from {model_path}")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Pose landmarker task file not found: {model_path}")
        options = PoseLandmarkerOptions(
            base_options=base_options.BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        try:
            _landmarker = PoseLandmarker.create_from_options(options)
            if _landmarker is None:
                _dbg("WARNING: landmarker creation returned None")
        except Exception as exc:
            _dbg(f"Exception while creating landmarker: {exc}")
            raise
    return _landmarker


def _close_landmarker():
    """Close and release the global landmarker if it exists.

    This avoids Mediapipe destructor errors that can occur at interpreter
    shutdown if internal resources have already been freed.
    """
    global _landmarker
    if _landmarker is not None:
        try:
            _dbg("closing landmarker")
            # some Task API versions expose a close() method
            close_fn = getattr(_landmarker, "close", None)
            if callable(close_fn):
                close_fn()
        except Exception as exc:
            _dbg(f"Exception while closing landmarker: {exc}")
        finally:
            _landmarker = None


# ensure the landmarker is closed at process exit
atexit.register(_close_landmarker)

# Note: old "pose" object from mp.solutions has been replaced by above landmarker.

# stump model loading is deprecated; we expect upstream to provide boxes
# _stump_model and _get_stump_model are left here for compatibility but are
# no longer invoked by this module.
_stump_model: Optional[YOLO] = None

def _get_stump_model() -> YOLO:
    """Deprecated stub; callers should not use this."""
    raise RuntimeError("stump model loading disabled; supply bboxes instead")
def scale_stump_boxes(stump_boxes, ref_w, ref_h, actual_w, actual_h):
    """
    Scale stump bounding boxes from reference resolution
    to actual video resolution.
    """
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


def find_delivery_frame(video_path: str,
                        annotate_output: Optional[str] = None,
                        stump_bboxes: Optional[list[Tuple[int,int,int,int]]] = None) -> Optional[int]:
    """Scan the video and return the index of the release frame (or None).

    If `annotate_output` is provided, writes an annotated copy of the input
    video with visual cues (person boxes, track ids, stump bbox, pose
    landmarks and delivery markers) to that path.

    The optional ``stump_bboxes`` argument **must** be supplied by an upstream
    caller (e.g. LBWDetection).  The list of boxes is used for IOU-based
    suppression of persons overlapping any of the stumps.  No internal model
    call is made; if ``stump_bboxes`` is ``None`` we simply disable suppression
    and log a warning (the function no longer performs any stump inference).
    """
    _dbg(f"opening video {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        # print("❌ Failed to open video for delivery search")
        raise ValueError("Failed to open video for delivery search")

    frame_idx = 0
    wrist_memory = {}  # track_id -> last wrist-up frame
    # gradient-based motion memories per track
    track_height_hist = {}   # track_id -> list of bbox heights
    grad_hist = {}           # track_id -> list of bbox-height gradients

    # handle absent input arrays
    if stump_bboxes is None:
        print("⚠️ no stump boxes provided; suppression disabled")
        stump_bboxes = []

    # load the person detector from the project’s AI_models directory
    # (the user has moved the checkpoint out of output/test_outputs). this avoids
    # the network download that YOLO( ) would otherwise attempt when passed a
    # string such as "yolov8n.pt". the path is constructed relative to this
    # source file so the module remains relocatable.
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))
    yolo_path = os.path.join(root, "AI_models", "yolov8n.pt")
    _dbg(f"loading yolo model from {yolo_path}")
    if not os.path.exists(yolo_path):
        raise FileNotFoundError(f"YOLO checkpoint not found: {yolo_path}")
    yolo = YOLO(yolo_path)  # class 0 = person

    writer = None
    out_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ann_red = (0, 0, 255)
    ann_yellow = (0, 255, 255)
    ann_font_scale = 0.9
    ann_thickness = 2
    ann_title_scale = 1.2
    ann_title_thickness = 3
    # ---- AUTO SCALE STUMP BOXES ----
    # ---- AUTO SCALE STUMP BOXES ----
    if stump_bboxes:
        REF_W = 1280
        REF_H = 720

        stump_bboxes = scale_stump_boxes(
            stump_bboxes,
            REF_W,
            REF_H,
            frame_w,
            frame_h)
    else:
        stump_bboxes = []

    print("Scaled stump boxes:", stump_bboxes)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if DEBUG and frame_idx % 50 == 0:
            _dbg(f"processing frame {frame_idx}")

        # initialize writer if requested
        if annotate_output and writer is None:
            os.makedirs(os.path.dirname(annotate_output) or ".", exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(annotate_output, fourcc, out_fps, (frame_w, frame_h))

        # stump detection entirely disabled; rely on caller-supplied boxes
        pass

        # track persons
        results = yolo.track(
            frame,
            persist=True,
            classes=[0],
            tracker="botsort.yaml",
            conf=0.4,
            verbose=False,
        )

        if results[0].boxes.id is None:
            # write frame even if nothing detected
            if annotate_output and writer is not None:
                writer.write(frame)
            frame_idx += 1
            continue

        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)
        _dbg(f"frame {frame_idx}: found {len(boxes)} person boxes, ids {track_ids}")

        # update history for all tracks seen this frame
        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = map(int, box)
            height = y2 - y1
            track_height_hist.setdefault(track_id, [])
            grad_hist.setdefault(track_id, [])

            hist = track_height_hist[track_id]
            if len(hist) >= 1:
                prev_height = hist[-1]
                grad = height - prev_height
            else:
                grad = 0.0

            hist.append(height)
            grad_hist[track_id].append(grad)

        # draw person boxes & ids for visualization
        for box, track_id in zip(boxes, track_ids):
            _dbg(f"evaluating track {track_id} box {box}")
            x1, y1, x2, y2 = map(int, box)
            
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            if annotate_output:
                grads = grad_hist.get(track_id, [])
                current_grad = grads[-1] if grads else 0.0

                if current_grad > 3:
                    grad_color = ann_red
                elif current_grad < -3:
                    grad_color = ann_red
                else:
                    grad_color = ann_yellow

                cv2.rectangle(frame, (x1, y1), (x2, y2), ann_yellow, 2)
                cv2.putText(frame, f"id:{track_id}", (x1, max(0, y1-6)), cv2.FONT_HERSHEY_SIMPLEX, ann_font_scale, ann_yellow, ann_thickness)
                cv2.putText(frame, f"h_grad:{current_grad:+.2f}", (x1, max(0, y1 - 24)), cv2.FONT_HERSHEY_SIMPLEX, ann_font_scale, grad_color, ann_thickness)
                # Draw centroid dot
                cv2.circle(frame, (cx, cy), 5, ann_red, -1)

                # Label centroid
                cv2.putText(frame,f"C:({cx},{cy})",(x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,ann_font_scale,ann_red,ann_thickness)
            if stump_bboxes is not None:
                # compute max IoU across provided boxes
                iou_vals = [iou((x1, y1, x2, y2), sb) for sb in stump_bboxes]
                max_iou = max(iou_vals)
                _dbg(f"track {track_id} stump_iou_list={iou_vals} max={max_iou:.3f}")
                if annotate_output:
                    cv2.putText(frame, f"iou:{max_iou:.2f}", (x1, max(0, y1-24)),
                                cv2.FONT_HERSHEY_SIMPLEX, ann_font_scale, ann_yellow, ann_thickness)
                if max_iou > 0.03:
                    # ignore person overlapping any stump region
                    continue

            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            # run the MediaPipe Tasks landmarker (image mode)
            _dbg(f"running landmarker on ROI of shape {roi.shape}")
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,data=roi_rgb,)
            res = _get_landmarker().detect(mp_img)
            _dbg(f"landmarker result: poses {len(res.pose_landmarks) if res.pose_landmarks else 0}")
            if not res.pose_landmarks:
                continue
            # Depending on the task API version, pose_landmarks[0] may already be a
            # list of Landmark objects or an object with a .landmarks attr.
            first = res.pose_landmarks[0]
            if hasattr(first, "landmarks"):
                lm = first.landmarks
            else:
                lm = first  # assume list

            # draw pose landmarks on annotated frame (convert to full-frame coords)
            
            if annotate_output:
            
                for landmark in lm:
                    if landmark.visibility > 0.6:
                        px, py = lm_to_px(landmark, (x1, y1, x2, y2), roi.shape)
                        cv2.circle(frame, (px, py), 3, (0, 0, 255), -1)

            # get candidate status plus flags so we can visualise them per-track
           
            is_cand, arm_up, face_backward = delivery_candidate(lm,(x1, y1, x2, y2),roi.shape,frame_idx)
            _dbg(f"track {track_id} flags: arm_up={arm_up} face_backward={face_backward}")
            # annotate the arm/face flags just below the person bbox
            if annotate_output:
                info_text = f"arm_up:{str(arm_up)} face_back:{str(face_backward)}"
                ty = min(frame_h - 10, y2 + 18)
                cv2.putText(frame, info_text, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, ann_font_scale, ann_red, ann_thickness)
            if is_cand:
                if annotate_output:
                    cv2.putText(
                        frame,
                        "DELIVERY CANDIDATE",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        ann_title_scale,
                        ann_red,
                        ann_title_thickness,
                    )
                accept = False
                grads = grad_hist.get(track_id, [])

                _dbg(f"track {track_id} grad_history={grads}")

                if len(grads) >= 5:
                    current_grad = grads[-1]
                    max_grad = max(grads)
                    _dbg(
                        f"track {track_id} current_grad={current_grad:.3f} "
                        f"max_grad={max_grad:.3f}"
                    )
                    if current_grad > 3:
                        if current_grad == max_grad:
                            accept = True
                    else:
                        _dbg(
                            f"track {track_id} rejected: current_grad={current_grad:.3f} <= 3"
                        )
                else:
                    _dbg(
                        f"track {track_id} rejected: insufficient grad history len={len(grads)}"
                    )

                if accept:
                    _dbg(f"delivery candidate detected for track {track_id}")
                    wrist_memory[track_id] = frame_idx
                else:
                    _dbg(f"skipping candidate for track {track_id}; motion filter failed")
            else:
                _dbg(f"track {track_id} not a delivery candidate")

        # draw stump boxes if present
        if annotate_output and stump_bboxes is not None:
            for sb in stump_bboxes:
                sx1, sy1, sx2, sy2 = sb
                cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), ann_yellow, 2)
                cv2.putText(frame, "stumps", (sx1, max(0, sy1-6)),
                            cv2.FONT_HERSHEY_SIMPLEX, ann_font_scale, ann_yellow, ann_thickness)

        # write annotated frame
        if annotate_output and writer is not None:
            writer.write(frame)

        frame_idx += 1
    
    cap.release()
    print("Frame size:", frame_w, frame_h)
    print("Stump boxes:", stump_bboxes)
    if writer is not None:
        writer.release()

    if not wrist_memory:
        print("❌ No delivery found")
    
    
        return None

    final_track = max(wrist_memory, key=wrist_memory.get)
    print("printing final track")
    print(final_track)
    _dbg(f"final_track {final_track} in video {video_path}")
    release_frame = wrist_memory[final_track]
    print(f"🏏 Delivery detected at frame {release_frame} (track {final_track})")
    return release_frame


# ---------------------------------------------------------------------------
# clipping utilities
# ---------------------------------------------------------------------------

def extract_delivery_clip(
    video_path: str,
    output_path: str,
    release_rel_idx: int,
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
    release_frame = skip_frames + release_rel_idx
    if release_frame < 0 or release_frame >= total_frames:
        print("❌ release_frame out of bounds")
        cap.release()
        return None

    start = max(0, release_frame - pre_frames)
    end = min(total_frames - 1, release_frame + post_frames)
    min_frames = int(min_seconds * fps)
    if (end - start + 1) < min_frames:
        half = min_frames // 2
        start = max(0, release_frame - half)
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
    pre_frames: int = 0,
    post_frames: int = 60,
) -> Optional[str]:
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(
        output_dir, f"delivery_{os.path.basename(video_path)}"
    )
    print("🚀 Cricket Delivery Trimmer — Biomechanics Mode")
    if release_rel_idx is None:
        print("❌ release_rel_idx is None, cannot extract clip")
        return None
    return extract_delivery_clip(
        video_path=video_path,
        output_path=output_path,
        release_rel_idx=release_rel_idx,
        skip_frames=skip_frames,
        pre_frames=pre_frames,
        post_frames=post_frames,
        min_seconds=2.0,
    )


# ---------------------------------------------------------------------------
# compatibility wrapper for LBWDetection pipeline
# ---------------------------------------------------------------------------

def validate_and_trim(
    analysis_video: str,
    clean_video: str,
    output_dir: str,
    skip_frames: int = 0,
    pre_frames: int = 15,
    post_frames: int = 60,
    stump_bboxes: Optional[list[Tuple[int,int,int,int]]] = None,
    annotate_output: Optional[str] = None,
) -> Optional[str]:
    """Entrypoint used by LBWDetection.

    * analysis_video  : video scanned for delivery (could be same as clean_video)
    * clean_video     : video from which the clip is cut
    * output_dir      : where to write trimmed mp4
    * stump_bboxes    : optional list of pre-computed stump rectangles
      to bypass detection (ignored persons overlapping any of these).
    Returns path to clipped file or None.
    """
    try:
        print("\n🎯 MOTION TRIM — delivery search")
        os.makedirs(output_dir, exist_ok=True)
        rel = find_delivery_frame(
            analysis_video,
            annotate_output=annotate_output,
            stump_bboxes=stump_bboxes,
        )
        if rel is None:
            # fallback: choose a random segment of approx 2s around middle
            cap = cv2.VideoCapture(clean_video)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            clip_len = int(2 * fps)
            center = total // 2
            rel = max(0, center - skip_frames)  # just pick middle
            print("⚠️ no delivery; falling back to centre segment")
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
    finally:
        _close_landmarker()


# ---------------------------------------------------------------------------
# CLI support
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("Motion-based delivery trimmer")
    parser.add_argument("--video", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument(
        "--stumps",
        nargs="+",
        type=int,
        help="multiple stump boxes as x1 y1 x2 y2 ..."
    )

    args = parser.parse_args()

    if args.debug:
        DEBUG = True

    annotate_output = None
    if args.visualize:
        os.makedirs(args.output_dir, exist_ok=True)

        annotate_output = os.path.join(
            args.output_dir,
            f"annotated_{os.path.basename(args.video)}")

    stump_boxes = None
    if args.stumps:
        coords = args.stumps
        if len(coords) % 4 != 0:
            raise ValueError("Stump coordinates must be multiples of 4")

        stump_boxes = [
            tuple(coords[i:i+4])
            for i in range(0, len(coords), 4)
        ]

        print("Using stump boxes:", stump_boxes)

    idx = find_delivery_frame(
        args.video,
        annotate_output=annotate_output,
        stump_bboxes=stump_boxes
    )

    trimmer(args.video, args.output_dir, idx, skip_frames=0)
