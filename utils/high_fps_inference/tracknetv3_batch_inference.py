import argparse
import glob
import os
import sys
import time
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.track_net_v3.Tracknetv3 import (
    read_video_frames,
    resize_frames,
    build_tracknet_from_checkpoint,
    run_tracknet_inference,
    write_csv_for_lbw,
)

DEFAULT_INPUT_DIR = "/mnt/e2e-server-data/home/ubuntu/clips_new_fps_unzipped/clips_new_fps"
DEFAULT_OUTPUT_DIR = "/mnt/e2e-server-data/home/ubuntu/clips_new_fps_unzipped/inference_results"
DEFAULT_TRACKNET_MODEL = str(PROJECT_ROOT / "AI_models" / "TrackNet_best.pt")

MODEL_W = 512
MODEL_H = 288
DETECT_W = 1280
DETECT_H = 720


def find_mp4_files(video_dir: str):
    pattern = os.path.join(video_dir, "*.mp4")
    return sorted(glob.glob(pattern))


def pick_videos(video_dir: str, videos_arg: str | None):
    if not videos_arg:
        return find_mp4_files(video_dir)

    requested = [item.strip() for item in videos_arg.split(",") if item.strip()]
    selected = []
    for name in requested:
        candidate = os.path.join(video_dir, name)
        if os.path.isfile(candidate) and candidate.lower().endswith(".mp4"):
            selected.append(candidate)
        else:
            print(f"Skipping missing/non-mp4 file: {candidate}")
    return sorted(selected)


def run_batch(
    video_dir: str,
    output_root: str,
    tracknet_model_path: str,
    videos_arg: str | None = None,
):
    os.makedirs(output_root, exist_ok=True)

    videos = pick_videos(video_dir, videos_arg)
    if not videos:
        print(f"No .mp4 files found in: {video_dir}")
        return

    print(f"Found {len(videos)} .mp4 file(s)")
    print(f"TrackNet model: {tracknet_model_path}")
    print(f"Output root: {output_root}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print()

    for index, video_path in tqdm(
        enumerate(videos, start=1),
        total=len(videos),
        desc="TrackNetV3 Batch",
        unit="video",
    ):
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        per_video_output_dir = os.path.join(output_root, video_name)
        os.makedirs(per_video_output_dir, exist_ok=True)
        log_path = os.path.join(per_video_output_dir, f"{video_name}.log")

        tqdm.write(f"[{index}/{len(videos)}] Running TrackNetV3 on: {video_path}")
        tqdm.write(f"Artifacts dir: {per_video_output_dir}")

        start_time = time.time()
        status = "SUCCESS"
        error_message = ""

        try:
            # Read frames
            orig_frames, fps = read_video_frames(video_path)
            orig_h, orig_w = orig_frames[0].shape[:2]

            # Resize to detection size
            detect_frames = resize_frames(orig_frames, DETECT_W, DETECT_H)

            # Resize to model input
            model_frames = resize_frames(detect_frames, MODEL_W, MODEL_H)

            # Load model
            tracknet, seq_len, bg_mode = build_tracknet_from_checkpoint(
                tracknet_model_path, device
            )

            # Run inference
            raw_pred = run_tracknet_inference(
                tracknet, model_frames, seq_len, bg_mode, device, batch_size=8
            )

            # Scale coordinates
            sx_model_to_detect = DETECT_W / float(MODEL_W)
            sy_model_to_detect = DETECT_H / float(MODEL_H)
            sx_detect_to_orig = orig_w / float(DETECT_W)
            sy_detect_to_orig = orig_h / float(DETECT_H)
            sx = sx_model_to_detect * sx_detect_to_orig
            sy = sy_model_to_detect * sy_detect_to_orig

            scaled_pred = {"Frame": [], "X": [], "Y": [], "Visibility": []}
            for i in range(len(raw_pred["Frame"])):
                frame_idx = int(raw_pred["Frame"][i])
                x_mod = raw_pred["X"][i]
                y_mod = raw_pred["Y"][i]
                v = int(raw_pred["Visibility"][i])
                x_orig = int(np.clip(round(x_mod * sx), 0, orig_w - 1))
                y_orig = int(np.clip(round(y_mod * sy), 0, orig_h - 1))
                scaled_pred["Frame"].append(frame_idx)
                scaled_pred["X"].append(x_orig)
                scaled_pred["Y"].append(y_orig)
                scaled_pred["Visibility"].append(v)

            # Save CSV
            out_csv = os.path.join(per_video_output_dir, f"{video_name}_ball.csv")
            write_csv_for_lbw(scaled_pred, out_csv)

        except Exception as exc:
            status = "FAILED"
            error_message = str(exc)
            tqdm.write(f"Error while processing {video_path}: {error_message}")

        elapsed_seconds = time.time() - start_time
        with open(log_path, "w", encoding="utf-8") as log_file:
            log_file.write(f"video={video_path}\n")
            log_file.write(f"tracknet_model={tracknet_model_path}\n")
            log_file.write(f"output_dir={per_video_output_dir}\n")
            log_file.write(f"status={status}\n")
            log_file.write(f"inference_time_seconds={elapsed_seconds:.3f}\n")
            if error_message:
                log_file.write(f"error={error_message}\n")

        tqdm.write(f"Status: {status} | Time: {elapsed_seconds:.2f}s | {log_path}")

    tqdm.write("\n✅ Batch inference completed.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="TrackNetV3 batch inference for all .mp4 videos in a folder"
    )
    parser.add_argument(
        "--video_dir", default=DEFAULT_INPUT_DIR, help="Input directory containing .mp4 videos"
    )
    parser.add_argument(
        "--output_root", default=DEFAULT_OUTPUT_DIR, help="Root output directory"
    )
    parser.add_argument(
        "--tracknet_model",
        default=DEFAULT_TRACKNET_MODEL,
        help="TrackNet model artifact path",
    )
    parser.add_argument(
        "--videos",
        default=None,
        help="Comma-separated mp4 filenames to run (example: 5.mp4,13.mp4)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_batch(
        video_dir=args.video_dir,
        output_root=args.output_root,
        tracknet_model_path=args.tracknet_model,
        videos_arg=args.videos,
    )
