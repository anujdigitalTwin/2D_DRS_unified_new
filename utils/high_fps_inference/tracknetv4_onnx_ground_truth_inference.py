import argparse
import csv
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_INPUT_DIR = "/data/TrackNetV4/Ground_Truth"
DEFAULT_OUTPUT_DIR = "/data/TrackNetV4/Ground_Truth_onnx_inference"
DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "AI_models" / "TrackNetV4.onnx")

INPUT_HEIGHT = 288
INPUT_WIDTH = 512


def load_onnx_model(model_path: str, intra_threads: int = 2, inter_threads: int = 2):
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_options.intra_op_num_threads = intra_threads
    sess_options.inter_op_num_threads = inter_threads
    sess_options.enable_mem_pattern = True
    sess_options.enable_mem_reuse = True

    session = ort.InferenceSession(
        model_path,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    dummy_input = np.zeros((1, 9, INPUT_HEIGHT, INPUT_WIDTH), dtype=np.float32)
    session.run([output_name], {input_name: dummy_input})
    return session, input_name, output_name


def find_json_files(input_dir: str):
    matches = []
    for root, _, files in os.walk(input_dir):
        if os.path.basename(root) != "json":
            continue
        for filename in files:
            if filename.lower().endswith(".json"):
                matches.append(os.path.join(root, filename))
    return sorted(matches)


def clip_name_from_json(json_path: str, metadata: dict) -> str:
    video_name = metadata.get("video")
    if video_name:
        return str(video_name)
    return os.path.basename(json_path).split("_20", 1)[0]


def load_delivery(json_path: str):
    with open(json_path, encoding="utf-8") as json_file:
        metadata = json.load(json_file)

    pitching_frame = metadata.get("pitching_frame")
    impact_frame = metadata.get("impact_frame")
    if pitching_frame is None or impact_frame is None:
        return None

    clip_name = clip_name_from_json(json_path, metadata)
    delivery_dir = os.path.dirname(os.path.dirname(json_path))
    video_path = os.path.join(delivery_dir, f"{clip_name}.mp4")
    if not os.path.isfile(video_path):
        return None

    try:
        pitching_frame = int(pitching_frame)
        impact_frame = int(impact_frame)
    except (TypeError, ValueError):
        return None

    start_frame = min(pitching_frame, impact_frame)
    end_frame = max(pitching_frame, impact_frame)
    return {
        "json_path": json_path,
        "video_path": video_path,
        "clip_name": clip_name,
        "pitching_frame": pitching_frame,
        "impact_frame": impact_frame,
        "start_frame": start_frame,
        "end_frame": end_frame,
    }


def discover_deliveries(input_dir: str):
    deliveries = []
    skipped = 0
    for json_path in find_json_files(input_dir):
        delivery = load_delivery(json_path)
        if delivery is None:
            skipped += 1
            continue
        deliveries.append(delivery)
    return deliveries, skipped


def run_model_inference(session, input_name, output_name, frames):
    input_batch = []
    for frame in frames:
        resized_frame = cv2.resize(frame[..., ::-1], (INPUT_WIDTH, INPUT_HEIGHT))
        frame_array = np.transpose(resized_frame, (2, 0, 1))
        input_batch.extend(frame_array[:3])

    input_batch = (
        np.asarray(input_batch)
        .reshape((1, 9, INPUT_HEIGHT, INPUT_WIDTH))
        .astype("float32")
        / 255.0
    )

    start_time = time.time()
    predictions = session.run([output_name], {input_name: input_batch})[0]
    return predictions, time.time() - start_time


def prediction_rows(predictions, frames, start_frame_index, width_ratio, height_ratio):
    binary_predictions = (predictions > 0.5).astype("float32")
    binary_heatmaps = (binary_predictions[0] * 255).astype("uint8")

    rows = []
    for i, _ in enumerate(frames):
        frame_index = start_frame_index + i
        heatmap = binary_heatmaps[i]
        if np.amax(heatmap) <= 0:
            rows.append((frame_index, 0, 0, 0))
            continue

        contours, _ = cv2.findContours(
            heatmap.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            rows.append((frame_index, 0, 0, 0))
            continue

        bounding_boxes = [cv2.boundingRect(contour) for contour in contours]
        x, y, w, h = max(bounding_boxes, key=lambda r: r[2] * r[3])
        cx = int(width_ratio * (x + w / 2.0))
        cy = int(height_ratio * (y + h / 2.0))
        rows.append((frame_index, 1, cx, cy))
    return rows


def draw_predictions(frame, visible, cx, cy, predicted_points_queue):
    if not visible:
        return frame

    predicted_points_queue.appendleft((cx, cy))
    if len(predicted_points_queue) > predicted_points_queue.maxlen:
        predicted_points_queue.pop()

    frame_draw = frame.copy()
    for point in predicted_points_queue:
        if point is not None:
            cv2.circle(frame_draw, point, 4, (0, 255, 0), 2)
    cv2.circle(frame_draw, (cx, cy), 6, (0, 0, 255), -1)
    return frame_draw


def run_tracknet_onnx(
    video_path: str,
    output_dir: str,
    session,
    input_name: str,
    output_name: str,
    queue_length: int = 5,
    write_video: bool = False,
):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    success, frame1 = cap.read()
    success2, frame2 = cap.read()
    success3, frame3 = cap.read()
    if not (success and success2 and success3):
        cap.release()
        raise RuntimeError("Could not read at least 3 frames from video")

    orig_h, orig_w = frame1.shape[:2]
    height_ratio = orig_h / float(INPUT_HEIGHT)
    width_ratio = orig_w / float(INPUT_WIDTH)

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    output_csv_path = os.path.join(output_dir, f"{base_name}_predict.csv")
    output_video_path = os.path.join(output_dir, f"{base_name}_predict.mp4")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
    if fps > 60.0:
        fps = 60.0

    video_writer = None
    if write_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (orig_w, orig_h))

    predicted_points_queue = deque([None] * queue_length, maxlen=queue_length)
    frame_index = 0
    total_inference_time = 0.0
    total_frames_predicted = 0

    with open(output_csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["Frame", "Visibility", "X", "Y"])

        while success and success2 and success3:
            frames = [frame1, frame2, frame3]
            predictions, inference_time = run_model_inference(
                session, input_name, output_name, frames
            )
            total_inference_time += inference_time
            total_frames_predicted += 3

            rows = prediction_rows(
                predictions, frames, frame_index, width_ratio, height_ratio
            )
            writer.writerows(rows)

            if video_writer is not None:
                for frame, (_, visible, cx, cy) in zip(frames, rows):
                    video_writer.write(
                        draw_predictions(frame, visible, cx, cy, predicted_points_queue)
                    )

            frame_index += 3
            success, frame1 = cap.read()
            success2, frame2 = cap.read()
            success3, frame3 = cap.read()

    cap.release()
    if video_writer is not None:
        video_writer.release()

    return {
        "csv_path": output_csv_path,
        "video_path": output_video_path if write_video else "",
        "frames_predicted": total_frames_predicted,
        "inference_time_seconds": total_inference_time,
    }


def compute_window_detection(csv_path: str, start_frame: int, end_frame: int):
    total_frames = 0
    detected_frames = 0
    with open(csv_path, newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            frame = int(row["Frame"])
            if start_frame <= frame <= end_frame:
                total_frames += 1
                detected_frames += int(float(row.get("Visibility", "0") or 0) > 0)

    percentage = (detected_frames / total_frames * 100.0) if total_frames else None
    return total_frames, detected_frames, percentage


def output_dir_for_delivery(output_root: str, input_dir: str, video_path: str):
    relative_video_path = os.path.relpath(video_path, start=input_dir).replace(os.sep, "/")
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.join(output_root, os.path.dirname(relative_video_path), video_name)


def run_batch(
    input_dir: str,
    output_root: str,
    model_path: str,
    queue_length: int,
    write_video: bool,
    limit: int | None = None,
):
    os.makedirs(output_root, exist_ok=True)
    summary_csv_path = os.path.join(output_root, "pitch_to_impact_detection_percentages.csv")

    deliveries, skipped = discover_deliveries(input_dir)
    if limit is not None:
        deliveries = deliveries[:limit]

    print(f"Input root: {input_dir}")
    print(f"Output root: {output_root}")
    print(f"ONNX model: {model_path}")
    print(f"Eligible deliveries: {len(deliveries)}")
    print(f"Skipped JSON/video entries: {skipped}")
    print(f"Summary CSV: {summary_csv_path}")

    if not deliveries:
        return

    session, input_name, output_name = load_onnx_model(model_path)
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as summary_file:
        writer = csv.writer(summary_file)
        writer.writerow(
            [
                "relative_video_path",
                "json_path",
                "pitching_frame",
                "impact_frame",
                "window_start_frame",
                "window_end_frame",
                "window_total_frames",
                "detected_frames",
                "detection_percentage",
                "status",
                "error",
                "prediction_csv",
                "inference_time_seconds",
            ]
        )

        for delivery in tqdm(deliveries, desc="TrackNetV4 ONNX", unit="video"):
            video_path = delivery["video_path"]
            per_video_output_dir = output_dir_for_delivery(output_root, input_dir, video_path)
            relative_video_path = os.path.relpath(video_path, start=input_dir).replace(os.sep, "/")
            log_path = os.path.join(per_video_output_dir, f"{delivery['clip_name']}.log")
            os.makedirs(per_video_output_dir, exist_ok=True)

            status = "SUCCESS"
            error = ""
            csv_path = ""
            inference_time = 0.0
            total_frames = 0
            detected_frames = 0
            percentage = None

            try:
                result = run_tracknet_onnx(
                    video_path=video_path,
                    output_dir=per_video_output_dir,
                    session=session,
                    input_name=input_name,
                    output_name=output_name,
                    queue_length=queue_length,
                    write_video=write_video,
                )
                csv_path = result["csv_path"]
                inference_time = result["inference_time_seconds"]
                total_frames, detected_frames, percentage = compute_window_detection(
                    csv_path,
                    delivery["start_frame"],
                    delivery["end_frame"],
                )
            except (Exception, SystemExit) as exc:
                status = "FAILED"
                error = str(exc)

            with open(log_path, "w", encoding="utf-8") as log_file:
                log_file.write(f"video={video_path}\n")
                log_file.write(f"json={delivery['json_path']}\n")
                log_file.write(f"model_path={model_path}\n")
                log_file.write(f"pitching_frame={delivery['pitching_frame']}\n")
                log_file.write(f"impact_frame={delivery['impact_frame']}\n")
                log_file.write(f"window_start_frame={delivery['start_frame']}\n")
                log_file.write(f"window_end_frame={delivery['end_frame']}\n")
                log_file.write(f"status={status}\n")
                log_file.write(f"window_total_frames={total_frames}\n")
                log_file.write(f"detected_frames={detected_frames}\n")
                if percentage is not None:
                    log_file.write(f"detection_percent={percentage:.2f}\n")
                log_file.write(f"inference_time_seconds={inference_time:.3f}\n")
                if error:
                    log_file.write(f"error={error}\n")

            writer.writerow(
                [
                    relative_video_path,
                    delivery["json_path"],
                    delivery["pitching_frame"],
                    delivery["impact_frame"],
                    delivery["start_frame"],
                    delivery["end_frame"],
                    total_frames,
                    detected_frames,
                    f"{percentage:.2f}" if percentage is not None else "",
                    status,
                    error,
                    csv_path,
                    f"{inference_time:.3f}",
                ]
            )
            summary_file.flush()

    print(f"Batch complete. Summary CSV: {summary_csv_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run TrackNetV4 ONNX inference on Ground_Truth clips with pitching and impact frames."
    )
    parser.add_argument("--input_dir", default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output_root", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--queue_length", type=int, default=5)
    parser.add_argument("--write_video", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Optional dry-run limit")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_batch(
        input_dir=args.input_dir,
        output_root=args.output_root,
        model_path=args.model_path,
        queue_length=args.queue_length,
        write_video=args.write_video,
        limit=args.limit,
    )
