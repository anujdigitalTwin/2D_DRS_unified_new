import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.high_fps_inference.tracknetv2_batch_inference import (
    run_tracknet_v2,
    render_annotated_video as render_tracknetv2_annotated_video,
    write_outputs as write_tracknetv2_outputs,
)
from utils.high_fps_inference.tracknetv5_batch_inference import (
    run_tracknet_v5,
    render_annotated_video as render_tracknetv5_annotated_video,
    write_outputs as write_tracknetv5_outputs,
)
from utils.track_net_v4.trackne_pipeline_v4 import run_tracknet as run_tracknet_v4


DEFAULT_VIDEO_DIRS = [
    "/mnt/e2e-server-data/home/ubuntu/tracknetv5_inference_extraction/2D_DRS_unified/input",
]
DEFAULT_OUTPUT_ROOT = DEFAULT_VIDEO_DIRS[0]
DEFAULT_TRACKNETV2_MODEL = str(PROJECT_ROOT / "AI_models" / "TrackNetV2.pt")
DEFAULT_TRACKNETV4_MODEL = str(PROJECT_ROOT / "AI_models" / "TrackNetV4.keras")
DEFAULT_TRACKNETV5_MODEL = (
    "/mnt/e2e-server-data/home/ubuntu/tracknetv5_inference_extraction/2D_DRS_unified/AI_models/epoch_6.pth"
)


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


def determine_combined_output_dir(video_path: str, video_dirs: list[str], output_root: str) -> Path:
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

    return Path(output_root) / relative_parent / f"combined_result_{resolved_video.stem}"


def build_model_output_dir(combined_dir: Path, model_key: str, video_name: str) -> Path:
    return combined_dir / model_key / f"{model_key}_{video_name}"


def read_sidecar_frames(json_path: Path) -> tuple[int, int]:
    if not json_path.is_file():
        raise FileNotFoundError(f"Metadata JSON not found: {json_path}")

    with open(json_path, encoding="utf-8") as json_file:
        payload = json.load(json_file)

    pitching_frame = payload.get("pitching_frame")
    impact_frame = payload.get("impact_frame")

    if pitching_frame is None and isinstance(payload.get("overlays"), dict):
        pitching_frame = payload["overlays"].get("Pitching", {}).get("start_frame")
        impact_frame = payload["overlays"].get("Impact", {}).get("start_frame")

    if pitching_frame is None and isinstance(payload.get("Pitching"), dict):
        pitching_frame = payload.get("Pitching", {}).get("start_frame")
        impact_frame = payload.get("Impact", {}).get("start_frame")

    if pitching_frame is None or impact_frame is None:
        raise ValueError(
            f"Metadata JSON must contain pitching_frame and impact_frame: {json_path}"
        )

    pitching_frame = int(pitching_frame)
    impact_frame = int(impact_frame)
    if impact_frame < pitching_frame:
        raise ValueError(
            f"impact_frame ({impact_frame}) cannot be smaller than pitching_frame ({pitching_frame})"
        )

    return pitching_frame, impact_frame


def compute_error_metric_from_detection_df(
    df: pd.DataFrame,
    pitching_frame: int,
    impact_frame: int,
) -> dict:
    range_start = max(0, pitching_frame - 3)
    range_end = impact_frame
    total_frames = (range_end - range_start) + 1

    if df.empty:
        detected_frames = 0
    else:
        detected_frames = int(
            df.loc[df["frame"].between(range_start, range_end), "frame"]
            .astype(int)
            .drop_duplicates()
            .shape[0]
        )

    detection_percentage = (detected_frames / total_frames) * 100.0 if total_frames > 0 else None
    return {
        "range_start": range_start,
        "range_end": range_end,
        "total_frames_in_range": total_frames,
        "detected_frames_in_range": detected_frames,
        "detection_percentage": round(detection_percentage, 2) if detection_percentage is not None else None,
    }


def compute_error_metric_from_tracknetv4_csv(
    csv_path: Path,
    pitching_frame: int,
    impact_frame: int,
) -> dict:
    range_start = max(0, pitching_frame - 3)
    range_end = impact_frame

    total_frames = 0
    detected_frames = 0

    with open(csv_path, newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            frame = int(row.get("Frame", "0") or 0)
            if not (range_start <= frame <= range_end):
                continue
            total_frames += 1
            detected_frames += int(row.get("Visibility", "0") or 0)

    expected_total_frames = (range_end - range_start) + 1
    if total_frames == 0:
        total_frames = expected_total_frames

    detection_percentage = (detected_frames / total_frames) * 100.0 if total_frames > 0 else None
    return {
        "range_start": range_start,
        "range_end": range_end,
        "total_frames_in_range": total_frames,
        "detected_frames_in_range": detected_frames,
        "detection_percentage": round(detection_percentage, 2) if detection_percentage is not None else None,
    }


def run_tracknetv2_model(video_path: str, model_path: str, output_dir: Path) -> dict:
    video_name = Path(video_path).stem
    output_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    status = "SUCCESS"
    error_message = ""
    detections_df = pd.DataFrame(columns=["frame", "cx", "cy", "method"])
    annotated_video_path = str(output_dir / f"{video_name}_tracknetv2_annotated.mp4")

    try:
        detections_df = run_tracknet_v2(video_path=video_path, model_path=model_path)
        render_tracknetv2_annotated_video(
            video_path=video_path,
            df=detections_df,
            output_path=annotated_video_path,
        )
    except Exception as exc:
        status = "FAILED"
        error_message = str(exc)
        print(f"TrackNetV2 failed for {video_path}: {error_message}")

    elapsed_seconds = time.time() - start_time
    write_tracknetv2_outputs(
        df=detections_df,
        video_path=video_path,
        model_path=model_path,
        per_video_output_dir=str(output_dir),
        elapsed_seconds=elapsed_seconds,
        annotated_video_path=annotated_video_path,
        status=status,
        error_message=error_message,
    )

    return {
        "model": "tracknetv2",
        "status": status,
        "error": error_message or None,
        "output_dir": str(output_dir),
        "csv_path": str(output_dir / f"{video_name}_tracknetv2.csv"),
        "summary_path": str(output_dir / f"{video_name}_summary.json"),
        "detections_df": detections_df,
    }


def write_tracknetv4_support_files(
    video_path: str,
    model_path: str,
    output_dir: Path,
    elapsed_seconds: float,
    status: str,
    error_message: str,
):
    video_name = Path(video_path).stem
    csv_path = output_dir / f"{video_name}_predict.csv"
    annotated_video_path = output_dir / f"{video_name}_predict.mp4"
    summary_path = output_dir / f"{video_name}_summary.json"
    log_path = output_dir / f"{video_name}.log"

    detection_count = 0
    first_detected_frame = None
    last_detected_frame = None
    detection_percentage = None

    if csv_path.is_file():
        visible_frames = []
        total_rows = 0
        with open(csv_path, newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                total_rows += 1
                if int(row.get("Visibility", "0") or 0) == 1:
                    frame_number = int(row.get("Frame", "0") or 0)
                    visible_frames.append(frame_number)

        detection_count = len(visible_frames)
        if visible_frames:
            first_detected_frame = min(visible_frames)
            last_detected_frame = max(visible_frames)
        if total_rows > 0:
            detection_percentage = round((detection_count / total_rows) * 100.0, 2)

    summary = {
        "video": video_path,
        "video_name": video_name,
        "model_path": model_path,
        "output_dir": str(output_dir),
        "status": status,
        "inference_time_seconds": round(elapsed_seconds, 3),
        "annotated_video_path": str(annotated_video_path),
        "csv_path": str(csv_path),
        "detection_count": detection_count,
        "first_detected_frame": first_detected_frame,
        "last_detected_frame": last_detected_frame,
        "detection_percentage": detection_percentage,
        "error": error_message or None,
    }

    with open(summary_path, "w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)

    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write(f"video={video_path}\n")
        log_file.write(f"model_path={model_path}\n")
        log_file.write(f"output_dir={output_dir}\n")
        log_file.write(f"status={status}\n")
        log_file.write(f"annotated_video_path={annotated_video_path}\n")
        log_file.write(f"csv_path={csv_path}\n")
        log_file.write(f"detection_count={detection_count}\n")
        log_file.write(f"inference_time_seconds={elapsed_seconds:.3f}\n")
        if detection_percentage is not None:
            log_file.write(f"detection_percent={detection_percentage:.2f}\n")
        if first_detected_frame is not None:
            log_file.write(f"first_detected_frame={first_detected_frame}\n")
        if last_detected_frame is not None:
            log_file.write(f"last_detected_frame={last_detected_frame}\n")
        if error_message:
            log_file.write(f"error={error_message}\n")


def run_tracknetv4_model(video_path: str, model_path: str, output_dir: Path, queue_length: int) -> dict:
    video_name = Path(video_path).stem
    output_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    status = "SUCCESS"
    error_message = ""

    try:
        run_tracknet_v4(
            video_path=video_path,
            model_path=model_path,
            output_dir=str(output_dir),
            queue_length=queue_length,
        )
    except (Exception, SystemExit) as exc:
        status = "FAILED"
        error_message = str(exc)
        print(f"TrackNetV4 failed for {video_path}: {error_message}")

    elapsed_seconds = time.time() - start_time
    write_tracknetv4_support_files(
        video_path=video_path,
        model_path=model_path,
        output_dir=output_dir,
        elapsed_seconds=elapsed_seconds,
        status=status,
        error_message=error_message,
    )

    return {
        "model": "tracknetv4",
        "status": status,
        "error": error_message or None,
        "output_dir": str(output_dir),
        "csv_path": str(output_dir / f"{video_name}_predict.csv"),
        "summary_path": str(output_dir / f"{video_name}_summary.json"),
    }


def run_tracknetv5_model(video_path: str, model_path: str, output_dir: Path) -> dict:
    video_name = Path(video_path).stem
    output_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    status = "SUCCESS"
    error_message = ""
    detections_df = pd.DataFrame(columns=["frame", "cx", "cy", "method"])
    annotated_video_path = str(output_dir / f"{video_name}_tracknetv5_annotated.mp4")

    try:
        detections_df = run_tracknet_v5(video_path=video_path, model_path=model_path)
        render_tracknetv5_annotated_video(
            video_path=video_path,
            df=detections_df,
            output_path=annotated_video_path,
        )
    except Exception as exc:
        status = "FAILED"
        error_message = str(exc)
        print(f"TrackNetV5 failed for {video_path}: {error_message}")

    elapsed_seconds = time.time() - start_time
    write_tracknetv5_outputs(
        df=detections_df,
        video_path=video_path,
        model_path=model_path,
        per_video_output_dir=str(output_dir),
        elapsed_seconds=elapsed_seconds,
        annotated_video_path=annotated_video_path,
        status=status,
        error_message=error_message,
    )

    return {
        "model": "tracknetv5",
        "status": status,
        "error": error_message or None,
        "output_dir": str(output_dir),
        "csv_path": str(output_dir / f"{video_name}_tracknetv5.csv"),
        "summary_path": str(output_dir / f"{video_name}_summary.json"),
        "detections_df": detections_df,
    }


def compute_and_write_error_metrics(
    combined_dir: Path,
    video_path: str,
    run_results: dict[str, dict],
):
    metadata_json_path = Path(video_path).with_suffix(".json")
    pitching_frame, impact_frame = read_sidecar_frames(metadata_json_path)

    metrics = {
        "video": video_path,
        "metadata_json": str(metadata_json_path),
        "pitching_frame": pitching_frame,
        "impact_frame": impact_frame,
        "range_definition": "[pitching_frame - 3, impact_frame]",
        "models": {},
    }

    for model_name, result in run_results.items():
        if result["status"] != "SUCCESS":
            metrics["models"][model_name] = {
                "status": result["status"],
                "error": result["error"],
                "csv_path": result["csv_path"],
            }
            continue

        if model_name == "tracknetv4":
            metric = compute_error_metric_from_tracknetv4_csv(
                csv_path=Path(result["csv_path"]),
                pitching_frame=pitching_frame,
                impact_frame=impact_frame,
            )
        else:
            metric = compute_error_metric_from_detection_df(
                df=result["detections_df"],
                pitching_frame=pitching_frame,
                impact_frame=impact_frame,
            )

        metric["status"] = result["status"]
        metric["csv_path"] = result["csv_path"]
        metrics["models"][model_name] = metric

    error_metric_path = combined_dir / "error_metric.json"
    with open(error_metric_path, "w", encoding="utf-8") as json_file:
        json.dump(metrics, json_file, indent=2)

    return error_metric_path


def run_all_models_for_video(
    video_path: str,
    combined_dir: Path,
    tracknetv2_model_path: str,
    tracknetv4_model_path: str,
    tracknetv5_model_path: str,
    queue_length: int,
    compute_error_metric: bool,
):
    video_name = Path(video_path).stem
    combined_dir.mkdir(parents=True, exist_ok=True)

    tracknetv2_dir = build_model_output_dir(combined_dir, "tracknetv2", video_name)
    tracknetv4_dir = build_model_output_dir(combined_dir, "tracknetv4", video_name)
    tracknetv5_dir = build_model_output_dir(combined_dir, "tracknetv5", video_name)

    results = {
        "tracknetv2": run_tracknetv2_model(video_path, tracknetv2_model_path, tracknetv2_dir),
        "tracknetv4": run_tracknetv4_model(video_path, tracknetv4_model_path, tracknetv4_dir, queue_length),
        "tracknetv5": run_tracknetv5_model(video_path, tracknetv5_model_path, tracknetv5_dir),
    }

    error_metric_path = None
    if compute_error_metric:
        error_metric_path = compute_and_write_error_metrics(
            combined_dir=combined_dir,
            video_path=video_path,
            run_results=results,
        )

    return results, error_metric_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run TrackNetV2, TrackNetV4, and TrackNetV5 together and optionally compute a shared error metric."
    )
    parser.add_argument(
        "--video_dirs",
        nargs="+",
        default=DEFAULT_VIDEO_DIRS,
        help="Input directories containing .mp4 videos",
    )
    parser.add_argument(
        "--output_root",
        default=DEFAULT_OUTPUT_ROOT,
        help="Root directory where combined_result_<video_name> folders are created",
    )
    parser.add_argument(
        "--videos",
        default=None,
        help="Comma-separated mp4 filenames to run across the input directories",
    )
    parser.add_argument(
        "--tracknetv2_model_path",
        default=DEFAULT_TRACKNETV2_MODEL,
        help="TrackNetV2 model artifact path",
    )
    parser.add_argument(
        "--tracknetv4_model_path",
        default=DEFAULT_TRACKNETV4_MODEL,
        help="TrackNetV4 model artifact path",
    )
    parser.add_argument(
        "--tracknetv5_model_path",
        default=DEFAULT_TRACKNETV5_MODEL,
        help="TrackNetV5 model artifact path",
    )
    parser.add_argument(
        "--queue_length",
        type=int,
        default=5,
        help="TrackNetV4 trajectory queue length",
    )
    parser.add_argument(
        "--compute_error_metric",
        action="store_true",
        help="Read <video_name>.json beside each video and write error_metric.json in the combined result folder",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    videos = collect_videos(args.video_dirs, args.videos)

    if not videos:
        print(f"No .mp4 files found in: {', '.join(args.video_dirs)}")
        return

    print(f"Found {len(videos)} .mp4 file(s)")
    print(f"Input directories: {', '.join(args.video_dirs)}")
    print(f"Output root: {args.output_root}")
    print(f"TrackNetV2 model: {args.tracknetv2_model_path}")
    print(f"TrackNetV4 model: {args.tracknetv4_model_path}")
    print(f"TrackNetV5 model: {args.tracknetv5_model_path}")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"Compute error metric: {args.compute_error_metric}")

    for index, video_path in enumerate(videos, start=1):
        combined_dir = determine_combined_output_dir(video_path, args.video_dirs, args.output_root)
        print(f"\n[{index}/{len(videos)}] Processing video: {video_path}")
        print(f"Combined output dir: {combined_dir}")

        try:
            results, error_metric_path = run_all_models_for_video(
                video_path=video_path,
                combined_dir=combined_dir,
                tracknetv2_model_path=args.tracknetv2_model_path,
                tracknetv4_model_path=args.tracknetv4_model_path,
                tracknetv5_model_path=args.tracknetv5_model_path,
                queue_length=args.queue_length,
                compute_error_metric=args.compute_error_metric,
            )
        except Exception as exc:
            print(f"Combined inference failed for {video_path}: {exc}")
            continue

        for model_name, result in results.items():
            print(f"{model_name}: {result['status']} | {result['output_dir']}")
            if result["error"]:
                print(f"  error: {result['error']}")

        if error_metric_path is not None:
            print(f"error_metric.json: {error_metric_path}")

    print("\nCombined inference completed.")


if __name__ == "__main__":
    main()
