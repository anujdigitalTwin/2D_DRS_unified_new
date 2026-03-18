import argparse
import glob
import os
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


RTDETR_ROOT = PROJECT_ROOT / "utils" / "external" / "RT-DETRv4"
TORCH_INF_PATH = RTDETR_ROOT / "tools" / "inference" / "torch_inf.py"
DEFAULT_CONFIG_PATH = RTDETR_ROOT / "configs" / "rtv4" / "rtv4_hgnetv2_s_coco.yml"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "AI_models" / "best_stg.pth"
DEFAULT_OUTPUT_ROOT = Path("/home/ubuntu/clips/rt_detr_results")
DEFAULT_VIDEO_DIRS = [
    "/home/ubuntu/clips",
    "/home/ubuntu/clips/1080p",
    "/home/ubuntu/clips/1440p",
]


def find_mp4_files(video_dir: str):
    pattern = os.path.join(video_dir, "*.mp4")
    return sorted(glob.glob(pattern))


def collect_videos(video_dirs: list[str], videos_arg: str | None):
    requested = None
    if videos_arg:
        requested = {item.strip() for item in videos_arg.split(",") if item.strip()}

    selected = []
    seen = set()
    for video_dir in video_dirs:
        for video_path in find_mp4_files(video_dir):
            file_name = os.path.basename(video_path)
            if requested and file_name not in requested:
                continue
            resolved = str(Path(video_path).resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            selected.append(video_path)

    if requested:
        found_names = {os.path.basename(path) for path in selected}
        for missing in sorted(requested - found_names):
            print(f"Skipping missing/non-mp4 file: {missing}")

    return sorted(selected)


def build_command(video_path: str, model_path: str, config_path: str, device: str, per_video_output_dir: str):
    video_name = Path(video_path).stem
    output_video = os.path.join(per_video_output_dir, f"{video_name}_rt_detr.mp4")
    output_json = os.path.join(per_video_output_dir, f"{video_name}_rt_detr.json")

    return [
        sys.executable,
        str(TORCH_INF_PATH),
        "-c",
        config_path,
        "-r",
        model_path,
        "-i",
        video_path,
        "-d",
        device,
        "--save-json",
        "--output-video",
        output_video,
        "--output-json",
        output_json,
    ]


def run_batch(
    video_dirs: list[str],
    output_root: str,
    model_path: str,
    config_path: str,
    device: str,
    videos_arg: str | None = None,
):
    os.makedirs(output_root, exist_ok=True)

    videos = collect_videos(video_dirs, videos_arg)
    if not videos:
        print(f"No .mp4 files found in: {', '.join(video_dirs)}")
        return

    print(f"Found {len(videos)} .mp4 file(s)")
    print(f"Input directories: {', '.join(video_dirs)}")
    print(f"Config path: {config_path}")
    print(f"Model path: {model_path}")
    print(f"Output root: {output_root}")
    print(f"Device: {device}")

    for index, video_path in enumerate(videos, start=1):
        video_name = Path(video_path).stem
        per_video_output_dir = os.path.join(output_root, video_name)
        os.makedirs(per_video_output_dir, exist_ok=True)
        log_path = os.path.join(per_video_output_dir, f"{video_name}.log")

        print(f"\n[{index}/{len(videos)}] Running RT-DETR on: {video_path}")
        print(f"Artifacts dir: {per_video_output_dir}")

        command = build_command(video_path, model_path, config_path, device, per_video_output_dir)
        start_time = time.time()
        status = "SUCCESS"
        error_message = ""

        try:
            subprocess.run(command, cwd=RTDETR_ROOT, check=True)
        except subprocess.CalledProcessError as exc:
            status = "FAILED"
            error_message = f"Command failed with exit code {exc.returncode}"
            print(f"Error while processing {video_path}: {error_message}")
        except Exception as exc:
            status = "FAILED"
            error_message = str(exc)
            print(f"Error while processing {video_path}: {error_message}")

        elapsed_seconds = time.time() - start_time
        with open(log_path, "w", encoding="utf-8") as log_file:
            log_file.write(f"video={video_path}\n")
            log_file.write(f"config_path={config_path}\n")
            log_file.write(f"model_path={model_path}\n")
            log_file.write(f"output_dir={per_video_output_dir}\n")
            log_file.write(f"device={device}\n")
            log_file.write(f"status={status}\n")
            log_file.write(f"inference_time_seconds={elapsed_seconds:.3f}\n")
            if error_message:
                log_file.write(f"error={error_message}\n")

        print(f"Status: {status}")
        print(f"Inference time: {elapsed_seconds:.2f}s")
        print(f"Log file: {log_path}")

    print("\nBatch inference completed.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="RT-DETR batch inference for one-level .mp4 videos across multiple folders"
    )
    parser.add_argument(
        "--video_dirs",
        nargs="+",
        default=DEFAULT_VIDEO_DIRS,
        help="Input directories containing .mp4 videos scanned at one level only",
    )
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT), help="Root output directory")
    parser.add_argument("--model_path", default=str(DEFAULT_MODEL_PATH), help="RT-DETR model checkpoint path")
    parser.add_argument("--config_path", default=str(DEFAULT_CONFIG_PATH), help="RT-DETR config path")
    parser.add_argument("--device", default="cuda", help="Torch device, for example cuda or cuda:0")
    parser.add_argument(
        "--videos",
        default=None,
        help="Comma-separated mp4 filenames to run across the input directories",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_batch(
        video_dirs=args.video_dirs,
        output_root=args.output_root,
        model_path=args.model_path,
        config_path=args.config_path,
        device=args.device,
        videos_arg=args.videos,
    )