import argparse
import glob
import os
import sys
import time
from pathlib import Path
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.track_net_v4.trackne_pipeline_v4 import run_tracknet


DEFAULT_INPUT_DIR = "/home/ubuntu/clips"
DEFAULT_OUTPUT_DIR = "/home/ubuntu/clips/tracknetv4_4k_inference results"
DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "AI_models" / "TrackNetV4.keras")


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


def run_batch(video_dir: str, output_root: str, model_path: str, queue_length: int, videos_arg: str | None = None):
    os.makedirs(output_root, exist_ok=True)

    videos = pick_videos(video_dir, videos_arg)
    if not videos:
        print(f"No .mp4 files found in: {video_dir}")
        return

    print(f"Found {len(videos)} .mp4 file(s)")
    print(f"Model path: {model_path}")
    print(f"Output root: {output_root}")

    for index, video_path in tqdm(enumerate(videos, start=1), total=len(videos), desc="TrackNetV4 Batch", unit="video"):
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        per_video_output_dir = os.path.join(output_root, video_name)
        os.makedirs(per_video_output_dir, exist_ok=True)
        log_path = os.path.join(per_video_output_dir, f"{video_name}.log")

        tqdm.write(f"[{index}/{len(videos)}] Running TrackNetV4 on: {video_path}")
        tqdm.write(f"Artifacts dir: {per_video_output_dir}")

        start_time = time.time()
        status = "SUCCESS"
        error_message = ""

        try:
            run_tracknet(
                video_path=video_path,
                model_path=model_path,
                output_dir=per_video_output_dir,
                queue_length=queue_length,
            )
        except Exception as exc:
            status = "FAILED"
            error_message = str(exc)
            tqdm.write(f"Error while processing {video_path}: {error_message}")

        elapsed_seconds = time.time() - start_time
        with open(log_path, "w", encoding="utf-8") as log_file:
            log_file.write(f"video={video_path}\n")
            log_file.write(f"model_path={model_path}\n")
            log_file.write(f"output_dir={per_video_output_dir}\n")
            log_file.write(f"status={status}\n")
            log_file.write(f"inference_time_seconds={elapsed_seconds:.3f}\n")
            if error_message:
                log_file.write(f"error={error_message}\n")

        tqdm.write(f"Status: {status} | Time: {elapsed_seconds:.2f}s | {log_path}")

    tqdm.write("\n✅ Batch inference completed.")


def parse_args():
    parser = argparse.ArgumentParser(description="TrackNetV4 batch inference for all .mp4 videos in a folder")
    parser.add_argument("--video_dir", default=DEFAULT_INPUT_DIR, help="Input directory containing .mp4 videos")
    parser.add_argument("--output_root", default=DEFAULT_OUTPUT_DIR, help="Root output directory")
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH, help="TrackNetV4 model artifact path")
    parser.add_argument("--queue_length", type=int, default=5, help="Trajectory queue length")
    parser.add_argument("--videos", default=None, help="Comma-separated mp4 filenames to run (example: 5.mp4,13.mp4)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_batch(
        video_dir=args.video_dir,
        output_root=args.output_root,
        model_path=args.model_path,
        queue_length=args.queue_length,
        videos_arg=args.videos,
    )