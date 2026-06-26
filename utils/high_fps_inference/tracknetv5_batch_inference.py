import argparse
import importlib.util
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
TRACKNETV5_PROJECT_ROOT = Path(
    "/root/2D_DRS_unified"
)
TRACKNETV5_RUNNER_PATH = (
    TRACKNETV5_PROJECT_ROOT / "utils" / "track_net_v5" / "tracknet_v5_runner.py"
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(TRACKNETV5_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACKNETV5_PROJECT_ROOT))


DEFAULT_OUTPUT_ROOT = str(
    TRACKNETV5_PROJECT_ROOT / "input"
)
DEFAULT_VIDEO_DIRS = [
    str(TRACKNETV5_PROJECT_ROOT / "input"),
]
DEFAULT_MODEL_PATH = str(TRACKNETV5_PROJECT_ROOT / "AI_models" / "epoch_6.pth")


def load_tracknetv5_runner():
    if not TRACKNETV5_RUNNER_PATH.is_file():
        raise FileNotFoundError(f"TrackNetV5 runner not found: {TRACKNETV5_RUNNER_PATH}")

    spec = importlib.util.spec_from_file_location("tracknet_v5_runner_module", TRACKNETV5_RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load TrackNetV5 runner from: {TRACKNETV5_RUNNER_PATH}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "collect_data_tracknet_v5"):
        raise AttributeError("TrackNetV5 runner does not expose collect_data_tracknet_v5")

    return module.collect_data_tracknet_v5


COLLECT_DATA_TRACKNET_V5 = load_tracknetv5_runner()


def find_mp4_files(video_dir: str):
    matches = []
    for root, _, files in os.walk(video_dir):
        for filename in files:
            if filename.lower().endswith(".mp4"):
                matches.append(os.path.join(root, filename))
    return sorted(matches)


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


def run_tracknet_v5(video_path: str, model_path: str) -> pd.DataFrame:
    context = SimpleNamespace(
        input_video_path=video_path,
        masked_video=None,
        tracknet_model_path=model_path,
        ball_detections_df=pd.DataFrame(columns=["frame", "cx", "cy", "method"]),
    )

    original_cwd = os.getcwd()
    try:
        # The upstream runner resolves its model relative to project cwd.
        os.chdir(TRACKNETV5_PROJECT_ROOT)
        if Path(model_path).resolve() != Path(DEFAULT_MODEL_PATH).resolve():
            # Override the runner's hard-coded model lookup by temporarily mirroring the file.
            ai_models_dir = TRACKNETV5_PROJECT_ROOT / "AI_models"
            ai_models_dir.mkdir(exist_ok=True)
            target_model = ai_models_dir / "tracknetv5_epoch_22.pth"
            if Path(model_path).resolve() != target_model.resolve():
                raise ValueError(
                    "TrackNetV5 runner currently expects the model at "
                    f"{target_model}. Received: {model_path}"
                )
        COLLECT_DATA_TRACKNET_V5(context, draw_bboxes=False)
    finally:
        os.chdir(original_cwd)

    df = context.ball_detections_df.copy()
    if df.empty:
        return pd.DataFrame(columns=["frame", "cx", "cy", "method"])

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
    fourcc = cv2.VideoWriter_fourcc(*("DIVX" if video_path.lower().endswith(".avi") else "mp4v"))

    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened() and fps > 60.0:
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

        for cx, cy in detections_by_frame.get(frame_idx, []):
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
    csv_path = os.path.join(per_video_output_dir, f"{video_name}_tracknetv5.csv")
    json_path = os.path.join(per_video_output_dir, f"{video_name}_tracknetv5.json")
    summary_path = os.path.join(per_video_output_dir, f"{video_name}_summary.json")
    log_path = os.path.join(per_video_output_dir, f"{video_name}.log")

    if df.empty:
        output_df = pd.DataFrame(columns=["frame", "cx", "cy", "method"])
        json_records = []
        frame_min = None
        frame_max = None
    else:
        output_df = df
        json_records = df.to_dict(orient="records")
        frame_min = int(df["frame"].min())
        frame_max = int(df["frame"].max())

    output_df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as json_file:
        json.dump(json_records, json_file, indent=2)

    summary = {
        "video": video_path,
        "video_name": video_name,
        "model_path": model_path,
        "output_dir": per_video_output_dir,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "status": status,
        "inference_time_seconds": round(elapsed_seconds, 3),
        "annotated_video_path": annotated_video_path,
        "detection_count": int(len(output_df)),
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
        log_file.write(f"detection_count={len(output_df)}\n")
        log_file.write(f"inference_time_seconds={elapsed_seconds:.3f}\n")
        if frame_min is not None:
            log_file.write(f"first_detected_frame={frame_min}\n")
        if frame_max is not None:
            log_file.write(f"last_detected_frame={frame_max}\n")
        if error_message:
            log_file.write(f"error={error_message}\n")


def determine_output_dir(video_path: str, video_dirs: list[str], output_root: str) -> str:
    resolved_video = Path(video_path).resolve()

    for video_dir in video_dirs:
        resolved_dir = Path(video_dir).resolve()
        try:
            relative_parent = resolved_video.parent.relative_to(resolved_dir)
            break
        except ValueError:
            continue
    else:
        relative_parent = Path()

    return str(Path(output_root) / relative_parent / resolved_video.stem)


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
        per_video_output_dir = determine_output_dir(video_path, video_dirs, output_root)
        os.makedirs(per_video_output_dir, exist_ok=True)

        print(f"\n[{index}/{len(videos)}] Running TrackNetV5 on: {video_path}")
        print(f"Artifacts dir: {per_video_output_dir}")

        start_time = time.time()
        status = "SUCCESS"
        error_message = ""
        detections_df = pd.DataFrame(columns=["frame", "cx", "cy", "method"])
        annotated_video_path = os.path.join(per_video_output_dir, f"{video_name}_tracknetv5_annotated.mp4")

        try:
            detections_df = run_tracknet_v5(video_path=video_path, model_path=model_path)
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
        description="TrackNetV5 batch inference for .mp4 videos across one or more folders"
    )
    parser.add_argument(
        "--video_dirs",
        nargs="+",
        default=DEFAULT_VIDEO_DIRS,
        help="Input directories containing .mp4 videos (searched recursively)",
    )
    parser.add_argument(
        "--output_root",
        default=DEFAULT_OUTPUT_ROOT,
        help="Root output directory; per-video folders are created underneath it",
    )
    parser.add_argument(
        "--model_path",
        default=DEFAULT_MODEL_PATH,
        help="TrackNetV5 model artifact path",
    )
    parser.add_argument(
        "--videos",
        default=None,
        help="Comma-separated mp4 filenames to run across the input directories",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print('GPU Available:', torch.cuda.is_available())
    run_batch(
        video_dirs=args.video_dirs,
        output_root=args.output_root,
        model_path=args.model_path,
        videos_arg=args.videos,
    )
