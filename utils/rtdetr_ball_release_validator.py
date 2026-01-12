import os
import cv2
import json
import csv
import random
import numpy as np

# ==========================================================
# CONFIG
# ==========================================================
MONOTONIC_FRAMES = 5          # consecutive frames where Y increases
PRE_FRAMES = 20               # frames before detected release
POST_FRAMES = 180             # frames after detected release
NO_BALL_CLIP_SEC = 1.0        # fallback clip duration
# ==========================================================


# ==========================================================
# BALL CSV / JSON LOADER
# ==========================================================
def load_ball_data(video_path):
    """
    Loads RT-DETR ball detections from CSV or JSON.
    Handles headers:
    Frame,Detected,CX,CY
    """
    base = os.path.basename(video_path)
    stem = os.path.splitext(base)[0]
    dir_ = os.path.dirname(video_path)

    clean_stem = stem.replace("_vis", "")

    csv_path = os.path.join(dir_, f"{clean_stem}.csv")
    if os.path.exists(csv_path):
        print(f"[BALL] Using CSV: {os.path.basename(csv_path)}")
        detections = []

        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)

            for row in reader:
                # ---- robust column handling ----
                detected = int(row.get("Detected", row.get("detected", 0)))
                if detected != 1:
                    continue

                frame = int(row.get("Frame", row.get("frame", -1)))
                cy = float(row.get("CY", row.get("cy", 0.0)))

                if frame >= 0:
                    detections.append({
                        "frame": frame,
                        "cy": cy
                    })

        print(f"[BALL] Loaded {len(detections)} ball detections")
        return detections

    # ---------- JSON fallback ----------
    json_path = os.path.join(dir_, f"{clean_stem}_torch_results.json")
    if os.path.exists(json_path):
        print(f"[BALL] Using JSON: {os.path.basename(json_path)}")
        with open(json_path, "r") as f:
            data = json.load(f)

        return [
            {"frame": int(d["frame"]), "cy": float(d["cy"])}
            for d in data if d.get("detected", 0) == 1
        ]

    print(f"[WARN] No ball CSV/JSON found for {stem}")
    return []

# ==========================================================
# DELIVERY DETECTION (MONOTONIC Y LOGIC)
# ==========================================================
def find_release_frame_monotonic(ball_detections):
    """
    Detects delivery by finding MONOTONIC_FRAMES
    consecutive detections with strictly increasing Y.
    """

    if len(ball_detections) < MONOTONIC_FRAMES:
        return None

    ball_detections = sorted(ball_detections, key=lambda d: d["frame"])

    frames = [d["frame"] for d in ball_detections]
    ys = [d["cy"] for d in ball_detections]

    for i in range(len(ys) - MONOTONIC_FRAMES + 1):
        valid = True

        for j in range(MONOTONIC_FRAMES - 1):
            if ys[i + j + 1] <= ys[i + j]:
                valid = False
                break

        if valid:
            # Return the LAST frame of monotonic descent
            return frames[i + MONOTONIC_FRAMES - 1]

    return None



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

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    frame_id = start
    while frame_id <= end:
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
        frame_id += 1

    cap.release()
    out.release()


# ==========================================================
# MAIN VALIDATOR
# ==========================================================
def validate_and_trim(video_path, output_dir):
    print(f"\n🎯 RT-DETR BALL-ONLY VALIDATION: {os.path.basename(video_path)}")
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    ball_detections = load_ball_data(video_path)
    release_frame = find_release_frame_monotonic(ball_detections)

    out_name = os.path.splitext(os.path.basename(video_path))[0]
    out_path = os.path.join(output_dir, f"{out_name}_delivery.mp4")

    # ---------- SUCCESS ----------
    if release_frame is not None:
        print(f"[BALL✓] Delivery detected @ frame {release_frame}")

        extract_clip(
            video_path,
            out_path,
            center_frame=release_frame,
            pre_frames=PRE_FRAMES,
            post_frames=POST_FRAMES,
        )

        print(f"✅ SAVED: {out_path}")
        return out_path

    # ---------- FALLBACK ----------
    print("[BALL✗] No valid delivery detected — fallback clip")

    clip_len = int(NO_BALL_CLIP_SEC * fps)
    rand_center = random.randint(
        clip_len,
        max(clip_len + 1, total_frames - clip_len),
    )

    extract_clip(
        video_path,
        out_path,
        center_frame=rand_center,
        pre_frames=clip_len // 2,
        post_frames=clip_len // 2,
        annotate="NO BALL FOUND",
    )

    print(f"⚠️  SAVED (fallback): {out_path}")
    return out_path


# ==========================================================
# CLI
# ==========================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("RT-DETR Ball-Only Delivery Validator")
    parser.add_argument("--video", required=True)
    parser.add_argument("--output_dir", required=True)

    args = parser.parse_args()
    validate_and_trim(args.video, args.output_dir)
