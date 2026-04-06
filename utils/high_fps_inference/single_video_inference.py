import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.high_fps_inference.rtdetr_batch_inference import (
    DEFAULT_CONFIG_PATH as RTDETR_CONFIG_PATH,
    DEFAULT_MODEL_PATH as RTDETR_MODEL_PATH,
    RTDETR_ROOT,
    TORCH_INF_PATH,
)
from utils.high_fps_inference.tracknetv2_batch_inference import (
    DEFAULT_MODEL_PATH as TRACKNETV2_MODEL_PATH,
    render_annotated_video,
    run_tracknet_v2,
)


def sanitize_video_name(video_path: str) -> str:
    stem = Path(video_path).stem.strip()
    sanitized = re.sub(r"\s+", "_", stem)
    sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", sanitized)
    return sanitized or "video"


def ensure_video_exists(video_path: str):
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not video_path.lower().endswith(".mp4"):
        raise ValueError(f"Expected an .mp4 file: {video_path}")


def run_rtdetr_single(
    video_path: str,
    output_root: str,
    model_path: str,
    config_path: str,
    device: str,
):
    video_name = sanitize_video_name(video_path)
    per_video_output_dir = os.path.join(output_root, video_name)
    os.makedirs(per_video_output_dir, exist_ok=True)

    output_video = os.path.join(per_video_output_dir, f"{video_name}_rt_detr.mp4")
    output_json = os.path.join(per_video_output_dir, f"{video_name}_rt_detr.json")
    log_path = os.path.join(per_video_output_dir, f"{video_name}.log")

    command = [
        sys.executable,
        str(TORCH_INF_PATH),
        "-c",
        str(config_path),
        "-r",
        str(model_path),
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

    start_time = time.time()
    status = "SUCCESS"
    error_message = ""

    try:
        subprocess.run(command, cwd=RTDETR_ROOT, check=True)
    except subprocess.CalledProcessError as exc:
        status = "FAILED"
        error_message = f"Command failed with exit code {exc.returncode}"
    except Exception as exc:
        status = "FAILED"
        error_message = str(exc)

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

    return {
        "method": "rt-detr",
        "status": status,
        "output_dir": per_video_output_dir,
        "annotated_video_path": output_video,
        "json_path": output_json,
        "log_path": log_path,
        "inference_time_seconds": round(elapsed_seconds, 3),
        "error": error_message or None,
    }


def write_tracknet_outputs(
    df: pd.DataFrame,
    video_path: str,
    model_path: str,
    per_video_output_dir: str,
    elapsed_seconds: float,
    annotated_video_path: str,
    status: str,
    error_message: str,
):
    video_name = sanitize_video_name(video_path)
    csv_path = os.path.join(per_video_output_dir, f"{video_name}_tracknetv2.csv")
    json_path = os.path.join(per_video_output_dir, f"{video_name}_tracknetv2.json")
    summary_path = os.path.join(per_video_output_dir, f"{video_name}_summary.json")
    log_path = os.path.join(per_video_output_dir, f"{video_name}.log")

    if df.empty:
        pd.DataFrame(columns=["frame", "cx", "cy", "method"]).to_csv(csv_path, index=False)
        with open(json_path, "w", encoding="utf-8") as json_file:
            json.dump([], json_file, indent=2)
        frame_min = None
        frame_max = None
    else:
        df.to_csv(csv_path, index=False)
        with open(json_path, "w", encoding="utf-8") as json_file:
            json.dump(df.to_dict(orient="records"), json_file, indent=2)
        frame_min = int(df["frame"].min())
        frame_max = int(df["frame"].max())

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

    return {
        "csv_path": csv_path,
        "json_path": json_path,
        "summary_path": summary_path,
        "log_path": log_path,
    }


def run_tracknetv2_single(video_path: str, output_root: str, model_path: str):
    video_name = sanitize_video_name(video_path)
    per_video_output_dir = os.path.join(output_root, video_name)
    os.makedirs(per_video_output_dir, exist_ok=True)

    start_time = time.time()
    status = "SUCCESS"
    error_message = ""
    detections_df = pd.DataFrame(columns=["frame", "cx", "cy", "method"])
    annotated_video_path = os.path.join(per_video_output_dir, f"{video_name}_tracknetv2_annotated.mp4")

    try:
        detections_df = run_tracknet_v2(video_path=video_path, model_path=str(model_path))
        render_annotated_video(video_path=video_path, df=detections_df, output_path=annotated_video_path)
    except Exception as exc:
        status = "FAILED"
        error_message = str(exc)

    elapsed_seconds = time.time() - start_time
    output_paths = write_tracknet_outputs(
        df=detections_df,
        video_path=video_path,
        model_path=str(model_path),
        per_video_output_dir=per_video_output_dir,
        elapsed_seconds=elapsed_seconds,
        annotated_video_path=annotated_video_path,
        status=status,
        error_message=error_message,
    )

    return {
        "method": "tracknetv2",
        "status": status,
        "output_dir": per_video_output_dir,
        "annotated_video_path": annotated_video_path,
        "inference_time_seconds": round(elapsed_seconds, 3),
        "error": error_message or None,
        **output_paths,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Run RT-DETR and/or TrackNetV2 on a single .mp4 video")
    parser.add_argument("--video_path", required=True, help="Absolute path to the input .mp4 video")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["rt-detr", "tracknetv2"],
        default=["rt-detr", "tracknetv2"],
        help="Inference methods to run",
    )
    parser.add_argument(
        "--base_output_dir",
        default=None,
        help="Base directory under which rt-detr/ and tracknetv2/ folders will be created. Defaults to the input video's parent directory.",
    )
    parser.add_argument("--device", default="cuda", help="Torch device for RT-DETR, for example cuda or cuda:0")
    parser.add_argument("--rtdetr_model_path", default=str(RTDETR_MODEL_PATH), help="RT-DETR checkpoint path")
    parser.add_argument("--rtdetr_config_path", default=str(RTDETR_CONFIG_PATH), help="RT-DETR config path")
    parser.add_argument("--tracknetv2_model_path", default=str(TRACKNETV2_MODEL_PATH), help="TrackNetV2 model path")
    return parser.parse_args()


def main():
    args = parse_args()
    video_path = os.path.abspath(args.video_path)
    ensure_video_exists(video_path)

    base_output_dir = os.path.abspath(args.base_output_dir) if args.base_output_dir else str(Path(video_path).resolve().parent)
    os.makedirs(base_output_dir, exist_ok=True)

    results = []
    if "rt-detr" in args.methods:
        results.append(
            run_rtdetr_single(
                video_path=video_path,
                output_root=os.path.join(base_output_dir, "rt-detr"),
                model_path=args.rtdetr_model_path,
                config_path=args.rtdetr_config_path,
                device=args.device,
            )
        )

    if "tracknetv2" in args.methods:
        results.append(
            run_tracknetv2_single(
                video_path=video_path,
                output_root=os.path.join(base_output_dir, "tracknetv2"),
                model_path=args.tracknetv2_model_path,
            )
        )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()