import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.track_net_v2.track_net_v2 import collect_data_tracknet_v2


DEFAULT_OUTPUT_ROOT = Path("/home/ubuntu/clips/tracknetv2_results")
DEFAULT_VIDEO_DIRS = [
    "/home/ubuntu/clips",
    "/home/ubuntu/clips/1080p",
    "/home/ubuntu/clips/1440p",
]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "AI_models" / "TrackNetV2.pt"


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


def run_tracknet_v2(video_path: str, model_path: str) -> pd.DataFrame:
    context = SimpleNamespace(
        input_video_path=video_path,
        masked_video=None,
        tracknet_model_path=model_path,
        ball_detections_df=pd.DataFrame(columns=["frame", "cx", "cy", "method"]),
    )
    collect_data_tracknet_v2(context, draw_bboxes=False)
    df = context.ball_detections_df.copy()
    if df.empty:
        return df

    df["frame"] = df["frame"].astype(int) - 1
    return df.sort_values("frame").drop_duplicates(subset=["frame", "cx", "cy"]).reset_index(drop=True)


def render_annotated_video(video_path: str, df: pd.DataFrame, output_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video for annotation: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if video_path.lower().endswith(".avi"):
        fourcc = cv2.VideoWriter_fourcc(*"DIVX")
    else:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened() and fps > 60.0:
        # mp4v codec rejects timebase denominators > 65535 (seen on high-FPS 4K sources).
        # Cap FPS and retry before giving up.
        writer.release()
        fps = 60.0
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to create annotated video: {output_path}")

    detections_by_frame: dict[int, list[tuple[int, int]]] = {}
    if not df.empty:
        for row in df.itertuples(index=False):
            frame_no = int(row.frame)
            detections_by_frame.setdefault(frame_no, []).append((int(row.cx), int(row.cy)))

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        points = detections_by_frame.get(frame_idx, [])
        for cx, cy in points:
            cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)
            cv2.putText(
                frame,
                f"({cx},{cy})",
                (cx + 10, max(20, cy - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        cv2.putText(
            frame,
            f"Frame: {frame_idx}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()


def write_outputs(
    df: pd.DataFrame,
    video_path: str,
    model_path: str,
    per_video_output_dir: str,
    elapsed_seconds: float,
    annotated_video_path: str,
    status: str,
    error_message: str,
):
    video_name = Path(video_path).stem
    csv_path = os.path.join(per_video_output_dir, f"{video_name}_tracknetv2.csv")
    json_path = os.path.join(per_video_output_dir, f"{video_name}_tracknetv2.json")
    summary_path = os.path.join(per_video_output_dir, f"{video_name}_summary.json")
    log_path = os.path.join(per_video_output_dir, f"{video_name}.log")

    if df.empty:
        empty_df = pd.DataFrame(columns=["frame", "cx", "cy", "method"])
        empty_df.to_csv(csv_path, index=False)
        json_records = []
        frame_min = None
        frame_max = None
    else:
        df.to_csv(csv_path, index=False)
        json_records = df.to_dict(orient="records")
        with open(json_path, "w", encoding="utf-8") as json_file:
            json.dump(json_records, json_file, indent=2)
        frame_min = int(df["frame"].min())
        frame_max = int(df["frame"].max())

    if df.empty:
        with open(json_path, "w", encoding="utf-8") as json_file:
            json.dump([], json_file, indent=2)

    summary = {
        "video": video_path,
        "video_name": video_name,
        "model_path": model_path,
        "output_dir": per_video_output_dir,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "status": status,
        "inference_time_seconds": round(elapsed_seconds, 3),
        "annotated_video_path": annotated_video_path,
        "detection_count": int(len(df)),
        "first_detected_frame": frame_min,
        "last_detected_frame": frame_max,
        "error": error_message or None,
    }

    with open(summary_path, "w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)

    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write(f"video={video_path}\n")
        log_file.write(f"model_path={model_path}\n")
        log_file.write(f"output_dir={per_video_output_dir}\n")
        log_file.write(f"device={summary['device']}\n")
        log_file.write(f"status={status}\n")
        log_file.write(f"annotated_video_path={annotated_video_path}\n")
        log_file.write(f"detection_count={len(df)}\n")
        log_file.write(f"inference_time_seconds={elapsed_seconds:.3f}\n")
        if frame_min is not None:
            log_file.write(f"first_detected_frame={frame_min}\n")
        if frame_max is not None:
            log_file.write(f"last_detected_frame={frame_max}\n")
        if error_message:
            log_file.write(f"error={error_message}\n")


def run_batch(
    video_dirs: list[str],
    output_root: str,
    model_path: str,
    videos_arg: str | None = None,
):
    os.makedirs(output_root, exist_ok=True)

    videos = collect_videos(video_dirs, videos_arg)
    if not videos:
        print(f"No .mp4 files found in: {', '.join(video_dirs)}")
        return

    print(f"Found {len(videos)} .mp4 file(s)")
    print(f"Input directories: {', '.join(video_dirs)}")
    print(f"Model path: {model_path}")
    print(f"Output root: {output_root}")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    for index, video_path in enumerate(videos, start=1):
        video_name = Path(video_path).stem
        per_video_output_dir = os.path.join(output_root, video_name)
        os.makedirs(per_video_output_dir, exist_ok=True)

        print(f"\n[{index}/{len(videos)}] Running TrackNetV2 on: {video_path}")
        print(f"Artifacts dir: {per_video_output_dir}")

        start_time = time.time()
        status = "SUCCESS"
        error_message = ""
        detections_df = pd.DataFrame(columns=["frame", "cx", "cy", "method"])
        annotated_video_path = os.path.join(per_video_output_dir, f"{video_name}_tracknetv2_annotated.mp4")

        try:
            detections_df = run_tracknet_v2(video_path=video_path, model_path=model_path)
            render_annotated_video(video_path=video_path, df=detections_df, output_path=annotated_video_path)
        except Exception as exc:
            status = "FAILED"
            error_message = str(exc)
            print(f"Error while processing {video_path}: {error_message}")

        elapsed_seconds = time.time() - start_time
        write_outputs(
            df=detections_df,
            video_path=video_path,
            model_path=model_path,
            per_video_output_dir=per_video_output_dir,
            elapsed_seconds=elapsed_seconds,
            annotated_video_path=annotated_video_path,
            status=status,
            error_message=error_message,
        )

        print(f"Status: {status}")
        print(f"Detections: {len(detections_df)}")
        print(f"Inference time: {elapsed_seconds:.2f}s")

    print("\nBatch inference completed.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="TrackNetV2 batch inference for one-level .mp4 videos across multiple folders"
    )
    parser.add_argument(
        "--video_dirs",
        nargs="+",
        default=DEFAULT_VIDEO_DIRS,
        help="Input directories containing .mp4 videos scanned at one level only",
    )
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT), help="Root output directory")
    parser.add_argument("--model_path", default=str(DEFAULT_MODEL_PATH), help="TrackNetV2 model artifact path")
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
        videos_arg=args.videos,
    )
