# import os
# import cv2
# import json
# import csv
# import random
# import numpy as np

# # ==========================================================
# # CONFIG
# # ==========================================================
# MONOTONIC_FRAMES = 5          # consecutive frames where Y increases
# PRE_FRAMES = 20               # frames before detected release
# POST_FRAMES = 180             # frames after detected release
# NO_BALL_CLIP_SEC = 1.0        # fallback clip duration
# # ==========================================================


# # ==========================================================
# # BALL CSV / JSON LOADER
# # ==========================================================
# def load_ball_data(video_path):
#     """
#     Loads RT-DETR ball detections from CSV or JSON.
#     Handles headers:
#     Frame,Detected,CX,CY
#     """
#     base = os.path.basename(video_path)
#     stem = os.path.splitext(base)[0]
#     dir_ = os.path.dirname(video_path)

#     clean_stem = stem.replace("_vis", "")

#     csv_path = os.path.join(dir_, f"{clean_stem}.csv")
#     if os.path.exists(csv_path):
#         print(f"[BALL] Using CSV: {os.path.basename(csv_path)}")
#         detections = []

#         with open(csv_path, newline="") as f:
#             reader = csv.DictReader(f)

#             for row in reader:
#                 # ---- robust column handling ----
#                 detected = int(row.get("Detected", row.get("detected", 0)))
#                 if detected != 1:
#                     continue

#                 frame = int(row.get("Frame", row.get("frame", -1)))
#                 cy = float(row.get("CY", row.get("cy", 0.0)))

#                 if frame >= 0:
#                     detections.append({
#                         "frame": frame,
#                         "cy": cy
#                     })

#         print(f"[BALL] Loaded {len(detections)} ball detections")
#         return detections

#     # ---------- JSON fallback ----------
#     json_path = os.path.join(dir_, f"{clean_stem}_torch_results.json")
#     if os.path.exists(json_path):
#         print(f"[BALL] Using JSON: {os.path.basename(json_path)}")
#         with open(json_path, "r") as f:
#             data = json.load(f)

#         return [
#             {"frame": int(d["frame"]), "cy": float(d["cy"])}
#             for d in data if d.get("detected", 0) == 1
#         ]

#     print(f"[WARN] No ball CSV/JSON found for {stem}")
#     return []

# # ==========================================================
# # DELIVERY DETECTION (MONOTONIC Y LOGIC)
# # ==========================================================
# def find_release_frame_monotonic(ball_detections):
#     """
#     Detects delivery by finding MONOTONIC_FRAMES
#     consecutive detections with strictly increasing Y.
#     """

#     if len(ball_detections) < MONOTONIC_FRAMES:
#         return None

#     ball_detections = sorted(ball_detections, key=lambda d: d["frame"])

#     frames = [d["frame"] for d in ball_detections]
#     ys = [d["cy"] for d in ball_detections]

#     for i in range(len(ys) - MONOTONIC_FRAMES + 1):
#         valid = True

#         for j in range(MONOTONIC_FRAMES - 1):
#             if ys[i + j + 1] <= ys[i + j]:
#                 valid = False
#                 break

#         if valid:
#             # Return the LAST frame of monotonic descent
#             return frames[i + MONOTONIC_FRAMES - 1]

#     return None



# # ==========================================================
# # VIDEO CLIPPING
# # ==========================================================
# def extract_clip(video_path, out_path, center_frame,
#                  pre_frames, post_frames, annotate=None):

#     cap = cv2.VideoCapture(video_path)
#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
#     w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

#     start = max(0, center_frame - pre_frames)
#     end = min(total_frames - 1, center_frame + post_frames)

#     cap.set(cv2.CAP_PROP_POS_FRAMES, start)

#     fourcc = cv2.VideoWriter_fourcc(*"mp4v")
#     out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

#     frame_id = start
#     while frame_id <= end:
#         ret, frame = cap.read()
#         if not ret:
#             break

#         if annotate:
#             cv2.putText(
#                 frame,
#                 annotate,
#                 (50, 80),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 1.6,
#                 (0, 0, 255),
#                 4,
#                 cv2.LINE_AA,
#             )

#         out.write(frame)
#         frame_id += 1

#     cap.release()
#     out.release()


# # ==========================================================
# # MAIN VALIDATOR
# # ==========================================================
# def validate_and_trim(video_path, output_dir):
#     print(f"\n🎯 RT-DETR BALL-ONLY VALIDATION: {os.path.basename(video_path)}")
#     os.makedirs(output_dir, exist_ok=True)

#     cap = cv2.VideoCapture(video_path)
#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
#     cap.release()

#     ball_detections = load_ball_data(video_path)
#     release_frame = find_release_frame_monotonic(ball_detections)

#     out_name = os.path.splitext(os.path.basename(video_path))[0]
#     out_path = os.path.join(output_dir, f"{out_name}_delivery.mp4")

#     # ---------- SUCCESS ----------
#     if release_frame is not None:
#         print(f"[BALL✓] Delivery detected @ frame {release_frame}")

#         extract_clip(
#             video_path,
#             out_path,
#             center_frame=release_frame,
#             pre_frames=PRE_FRAMES,
#             post_frames=POST_FRAMES,
#         )

#         print(f"✅ SAVED: {out_path}")
#         return out_path

#     # ---------- FALLBACK ----------
#     print("[BALL✗] No valid delivery detected — fallback clip")

#     clip_len = int(NO_BALL_CLIP_SEC * fps)
#     rand_center = random.randint(
#         clip_len,
#         max(clip_len + 1, total_frames - clip_len),
#     )

#     extract_clip(
#         video_path,
#         out_path,
#         center_frame=rand_center,
#         pre_frames=clip_len // 2,
#         post_frames=clip_len // 2,
#         annotate="NO BALL FOUND",
#     )

#     print(f"⚠️  SAVED (fallback): {out_path}")
#     return out_path


# # ==========================================================
# # CLI
# # ==========================================================
# if __name__ == "__main__":
#     import argparse

#     parser = argparse.ArgumentParser("RT-DETR Ball-Only Delivery Validator")
#     parser.add_argument("--video", required=True)
#     parser.add_argument("--output_dir", required=True)

#     args = parser.parse_args()
#     validate_and_trim(args.video, args.output_dir)
import os
import cv2
import json
import csv
import random
import numpy as np

# ==========================================================
# CONFIG
# ==========================================================
WINDOW_FRAMES = 15              # sliding window size
MIN_DETECTIONS = 10             # required detections in window
RELEASE_OFFSET_SEC = 5.0        # release = window_start - 5 seconds

PRE_FRAMES = 10
POST_FRAMES = 180
NO_BALL_CLIP_SEC = 1.0

ROI_KEEP_TOP_RATIO = 0.70       # keep top 70%, ignore bottom 30%
# ==========================================================


# ==========================================================
# BALL CSV / JSON LOADER
# ==========================================================
def load_ball_data(analysis_video_path):
    """
    Loads RT-DETR ball detections from CSV or JSON.
    Returns: list of {frame, cy, cx (optional)}
    """
    base = os.path.basename(analysis_video_path)
    stem = os.path.splitext(base)[0]
    dir_ = os.path.dirname(analysis_video_path)

    clean_stem = stem.replace("_vis", "")

    csv_path = os.path.join(dir_, f"{clean_stem}.csv")
    if os.path.exists(csv_path):
        print(f"[BALL] Using CSV: {os.path.basename(csv_path)}")
        detections = []

        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                detected = int(row.get("Detected", row.get("detected", 0)))
                if detected != 1:
                    continue

                frame = int(row.get("Frame", row.get("frame", -1)))
                cy = float(row.get("CY", row.get("cy", 0.0)))

                det = {"frame": frame, "cy": cy}

                if "CX" in row or "cx" in row:
                    try:
                        det["cx"] = float(row.get("CX", row.get("cx")))
                    except Exception:
                        pass

                if frame >= 0:
                    detections.append(det)

        print(f"[BALL] Loaded {len(detections)} detections")
        return detections

    json_path = os.path.join(dir_, f"{clean_stem}_torch_results.json")
    if os.path.exists(json_path):
        print(f"[BALL] Using JSON: {os.path.basename(json_path)}")
        with open(json_path, "r") as f:
            data = json.load(f)

        out = []
        for d in data:
            if int(d.get("detected", 0)) != 1:
                continue
            try:
                det = {
                    "frame": int(d["frame"]),
                    "cy": float(d["cy"]),
                }
                if "cx" in d:
                    det["cx"] = float(d["cx"])
                out.append(det)
            except Exception:
                continue

        print(f"[BALL] Loaded {len(out)} detections")
        return out

    print("[BALL✗] No CSV / JSON found")
    return []


# ==========================================================
# ROI (dynamic from video dimensions)
# ==========================================================
def build_roi(frame_width, frame_height):
    """
    ROI = top 70% of the frame, full width
    """
    x1 = 0
    y1 = 0
    x2 = frame_width
    y2 = int(frame_height * ROI_KEEP_TOP_RATIO)
    return (x1, y1, x2, y2)


def inside_roi(cx, cy, roi):
    x1, y1, x2, y2 = roi
    return x1 <= cx <= x2 and y1 <= cy <= y2


# ==========================================================
# SLIDING-WINDOW DELIVERY DETECTION
# ==========================================================
def find_release_frames_sliding_window(ball_detections, fps, roi, min_frame=0):
    """
    Scans with a sliding window and collects all candidate release frames.

    Improvements over the previous function:
    - collects ALL valid windows (not just first)
    - requires at least MIN_DETECTIONS *with cx* inside ROI (robust to missing cx fields)
    - groups nearby candidates to deduplicate overlapping windows
    - returns the last (most recent) release_frame for extraction
    """
    ball_detections = [d for d in ball_detections if d["frame"] >= min_frame]
    if len(ball_detections) < MIN_DETECTIONS:
        return []

    ball_detections.sort(key=lambda d: d["frame"])
    frames = [d["frame"] for d in ball_detections]

    candidates = []  # list of (window_start, window_end, release_frame)

    for start in range(frames[0], frames[-1] - WINDOW_FRAMES + 2):
        end = start + WINDOW_FRAMES - 1

        window = [d for d in ball_detections if start <= d["frame"] <= end]
        if len(window) < MIN_DETECTIONS:
            continue

        # require MIN_DETECTIONS that actually have cx (we can't check ROI without cx)
        window_with_cx = [d for d in window if "cx" in d]
        if len(window_with_cx) < MIN_DETECTIONS:
            continue

        centers = set()
        valid = True

        for d in window_with_cx:
            cx, cy = d["cx"], d["cy"]

            if not inside_roi(cx, cy, roi):
                valid = False
                break

            centers.add((round(cx, 1), round(cy, 1)))

        if valid and len(centers) >= MIN_DETECTIONS:
            release_frame = int(max(0, start - RELEASE_OFFSET_SEC * fps))
            candidates.append((start, end, release_frame))

    if not candidates:
        return []

    # Deduplicate / group overlapping or near-by windows into instances.
    # We'll merge windows that are closer than WINDOW_FRAMES apart (i.e., sliding windows
    # that are part of the same detection burst).
    candidates.sort(key=lambda x: x[0])
    grouped = []  # list of groups, each group is list of candidates

    current_group = [candidates[0]]
    for c in candidates[1:]:
        prev = current_group[-1]
        # if new window starts within WINDOW_FRAMES of prev end -> same group
        if c[0] <= prev[1] + WINDOW_FRAMES:
            current_group.append(c)
        else:
            grouped.append(current_group)
            current_group = [c]
    grouped.append(current_group)

    # For each group pick the candidate with the largest release_frame (most recent within that group)
    instances = [max(g, key=lambda x: x[2]) for g in grouped]

    # Return list of release_frames (one per grouped instance) sorted ascending
    release_frames = sorted([inst[2] for inst in instances])
    return release_frames


# ==========================================================
# VIDEO CLIPPING
# ==========================================================
def extract_clip(video_path, out_path, center_frame,
                 pre_frames, post_frames, annotate=None):

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    
    start = max(0, center_frame - pre_frames)
    end = min(total_frames - 1, center_frame + post_frames)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    out = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )

    print(f"[CLIP] Extracting frames {start} → {end}")

    f = start
    while f <= end:
        ret, frame = cap.read()
        if not ret:
            break

        if annotate:
            cv2.putText(
                frame,
                annotate,
                (50, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.6,
                (0, 0, 255),
                4,
                cv2.LINE_AA,
            )

        out.write(frame)
        f += 1

    cap.release()
    out.release()


# ==========================================================
# MAIN VALIDATOR
# ==========================================================
def validate_and_trim(analysis_video, clean_video, output_dir):
    print("\n🎯 RT-DETR BALL VALIDATION (DYNAMIC ROI - LAST INSTANCE)")
    print(f"[VALIDATOR] Analysis video : {analysis_video}")
    print(f"[VALIDATOR] Trim source    : {clean_video}")

    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(analysis_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    roi = build_roi(frame_w, frame_h)
    print(f"[ROI] Using dynamic ROI: {roi} (top {int(ROI_KEEP_TOP_RATIO*100)}%)")

    ball_detections = load_ball_data(analysis_video)

    release_frames = find_release_frames_sliding_window(
        ball_detections,
        fps=fps,
        roi=roi,
        min_frame=0,
    )

    out_path = os.path.join(output_dir, "final_input_delivery.mp4")

    # ---------- SUCCESS ----------
    if release_frames:
        # choose the last (most recent) instance
        chosen_release = release_frames[-1]
        print(f"[BALL✓] Found {len(release_frames)} candidate(s). Choosing last release @ frame {chosen_release}")

        extract_clip(
            clean_video,
            out_path,
            center_frame=chosen_release,
            pre_frames=PRE_FRAMES,
            post_frames=POST_FRAMES,
        )

        print(f"✅ SAVED: {out_path}")
        return out_path

    # ---------- FALLBACK ----------
    print("[BALL✗] No delivery found — fallback clip")

    clip_len = int(NO_BALL_CLIP_SEC * fps)
    rand_center = random.randint(
        clip_len,
        max(clip_len + 1, total_frames - clip_len),
    )

    extract_clip(
        clean_video,
        out_path,
        center_frame=rand_center,
        pre_frames=clip_len // 2,
        post_frames=clip_len // 2,
        annotate="NO BALL FOUND",
    )

    print(f"⚠️ SAVED (fallback): {out_path}")
    return out_path


# ==========================================================
# CLI
# ==========================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("RT-DETR Ball Delivery Validator (Dynamic ROI)")
    parser.add_argument("--analysis_video", required=True,
                        help="input_rtdetr_vis.mp4")
    parser.add_argument("--clean_video", required=True,
                        help="original input.mp4")
    parser.add_argument("--output_dir", required=True,
                        help="output directory")

    args = parser.parse_args()

    validate_and_trim(
        analysis_video=args.analysis_video,
        clean_video=args.clean_video,
        output_dir=args.output_dir,
    )
