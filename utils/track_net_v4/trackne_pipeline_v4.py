"""
TrackNetV4 inference script.

- Input : MP4/AVI video
- Model : model_8.keras (trained TrackNetV4)
- Output:
    1) CSV with ball positions in original frame coordinates
       Format: Frame,Visibility,X,Y
    2) Annotated video (same resolution as input) with trajectory

Usage:
    python tracknetv4.py \
        --video_path input.mp4 \
        --model_path model_8.keras \
        --output_dir outputs \
        --queue_length 5
"""

import os
import sys
import time
import argparse
from collections import deque

import cv2
import numpy as np
from keras.models import load_model
from utils.track_net_v4.ReshapeMotionInput import ReshapeMotionInput    
from utils.track_net_v4.TransposeLayer import TransposeLayer


# Import your custom TrackNetV4 layers / model
from utils.track_net_v4.TrackNetV4 import MotionPromptLayer, FusionLayerTypeA, FusionLayerTypeB

# Model input size (must match what you trained with)
INPUT_HEIGHT = 288
INPUT_WIDTH = 512
BATCH_SIZE = 1


def run_model_inference(model, frames):
    """
    Pre-processes 3 frames and runs inference on the model.

    Args:
        model: Loaded TrackNetV4 model.
        frames (list[np.ndarray]): [frame1, frame2, frame3] in BGR.

    Returns:
        predictions: np.ndarray of shape (1, 3, H, W)
        inference_time (float): time in seconds.
    """
    if len(frames) != 3:
        raise ValueError("Exactly 3 frames are required for inference.")

    # Prepare (1, H, W, 9) input, CHANNELS-LAST
    stacked_channels = []
    for frame in frames:
        # Resize to model size
        resized = cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT))
        # BGR -> RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        stacked_channels.append(rgb)

    # (H, W, 3) * 3 -> (H, W, 9)c
    input_hwc9 = np.concatenate(stacked_channels, axis=2)

    # Add batch dimension, normalize
    input_batch = input_hwc9.reshape((1, INPUT_HEIGHT, INPUT_WIDTH, 9)).astype("float32") / 255.0
    # Fix shape: convert to (1, 9, 288, 512) for TrackNet
    input_batch = np.transpose(input_batch, (0, 3, 1, 2))

    start = time.time()
    predictions = model.predict(input_batch, batch_size=BATCH_SIZE, verbose=0)
    end = time.time()

    return predictions, (end - start)



def post_process_predictions(
    predictions,
    frames,
    start_frame_index,
    video_writer,
    csv_output_path,
    width_ratio,
    height_ratio,
    predicted_points_queue,
):
    """
    Post-process model predictions:
    - Find ball center via largest contour on thresholded heatmap.
    - Draw ball + trail on frame.
    - Write annotated frames to video.
    - Log positions into CSV in original frame coords.

    Args:
        predictions: np.ndarray, model output (1, 3, H, W)
        frames: list of original frames [frame1, frame2, frame3]
        start_frame_index: index of the first frame in this triplet
        video_writer: cv2.VideoWriter
        csv_output_path: path to CSV
        width_ratio: original_width  / INPUT_WIDTH
        height_ratio: original_height / INPUT_HEIGHT
        predicted_points_queue: deque for drawing trajectory
    """
    # predictions shape: (1, 3, H, W)
    heatmaps = predictions[0]  # (3, H, W)
    # Binarize heatmaps
    binary_heatmaps = (heatmaps > 0.5).astype("float32") * 255.0
    binary_heatmaps = binary_heatmaps.astype("uint8")

    for i, frame in enumerate(frames):
        frame_index = start_frame_index + i
        heatmap = binary_heatmaps[i]  # (H, W)

        # If no activation, mark invisible
        if np.max(heatmap) <= 0:
            with open(csv_output_path, "a") as f:
                f.write(f"{frame_index},0,0,0\n")
            video_writer.write(frame)
            continue

        # Find contours on the heatmap
        contours, _ = cv2.findContours(
            heatmap.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            with open(csv_output_path, "a") as f:
                f.write(f"{frame_index},0,0,0\n")
            video_writer.write(frame)
            continue

        # Largest contour = ball region
        bboxes = [cv2.boundingRect(c) for c in contours]
        x, y, w, h = max(bboxes, key=lambda r: r[2] * r[3])

        # Center in model (resized) coordinates
        cx_model = x + w / 2.0
        cy_model = y + h / 2.0

        # Convert to original frame coordinates
        cx = int(cx_model * width_ratio)
        cy = int(cy_model * height_ratio)

        # Update trajectory queue
        predicted_points_queue.appendleft((cx, cy))
        if len(predicted_points_queue) > predicted_points_queue.maxlen:
            predicted_points_queue.pop()

        # Draw trail + current point
        frame_draw = frame.copy()
        for pt in predicted_points_queue:
            if pt is not None:
                cv2.circle(frame_draw, pt, 4, (0, 255, 0), 2)
        cv2.circle(frame_draw, (cx, cy), 6, (0, 0, 255), -1)

        # Write annotated frame
        video_writer.write(frame_draw)

        # Log to CSV: visible = 1
        with open(csv_output_path, "a") as f:
            f.write(f"{frame_index},1,{cx},{cy}\n")


def run_tracknet(video_path, model_path, output_dir, queue_length=5):
    os.makedirs(output_dir, exist_ok=True)

    print(f"📌 Using Model → {model_path}")
    print(f"📌 Using Video → {video_path}")
    # -----------------------------------------
    # MANUAL INPUT SETTINGS
    # # -----------------------------------------
    # video_path = "001.mp4"          # << Set your input video name here
    # model_path = "model_8.keras"    # << Your trained model file
    # output_dir = "outputs"          # << Folder to save exported CSV + video
    # queue_length = 5                # << Length of ball trail line
    # -----------------------------------------

    # os.makedirs(output_dir, exist_ok=True)


    # os.makedirs(output_dir, exist_ok=True)

    model = load_model(
        model_path,
        custom_objects={
            "TransposeLayer": TransposeLayer,
            "ReshapeMotionInput": ReshapeMotionInput,
            "MotionPromptLayer": MotionPromptLayer,
            "FusionLayerTypeA": FusionLayerTypeA,
            "FusionLayerTypeB": FusionLayerTypeB,
        },
        compile=False
    )
    print("Model loaded.")

    # ---- Open video ----
    cap = cv2.VideoCapture(video_path)
    success, frame1 = cap.read()
    success2, frame2 = cap.read()
    success3, frame3 = cap.read()

    if not (success and success2 and success3):
        print("Error: Could not read at least 3 frames from video.")
        sys.exit(1)

    # Original frame size
    orig_h, orig_w = frame1.shape[0], frame1.shape[1]
    height_ratio = orig_h / float(INPUT_HEIGHT)
    width_ratio = orig_w / float(INPUT_WIDTH)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0  # fallback
    if fps > 60.0:
        print(f"High source FPS detected ({fps:.3f}); using 60.0 FPS for output writer.")
        fps = 60.0

    # Video writer (same size as original video)
    if video_path.lower().endswith(".avi"):
        fourcc = cv2.VideoWriter_fourcc(*"DIVX")
    else:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    output_video_path = os.path.join(output_dir, f"{base_name}_predict.mp4")
    output_csv_path = os.path.join(output_dir, f"{base_name}_predict.csv")

    video_writer = cv2.VideoWriter(
        output_video_path, fourcc, fps, (orig_w, orig_h)
    )

    # Init CSV
    with open(output_csv_path, "w") as f:
        f.write("Frame,Visibility,X,Y\n")

    # Trajectory buffer
    predicted_points_queue = deque([None] * queue_length, maxlen=queue_length)

    frame_index = 0
    total_inference_time = 0.0
    total_frames_predicted = 0
    script_start = time.time()

    print("Starting prediction...")

    while success and success2 and success3:
        frames = [frame1, frame2, frame3]
        predictions, inf_time = run_model_inference(model, frames)

        post_process_predictions(
            predictions,
            frames,
            frame_index,
            video_writer,
            output_csv_path,
            width_ratio,
            height_ratio,
            predicted_points_queue,
        )

        total_inference_time += inf_time
        total_frames_predicted += 3
        frame_index += 3

        # Read next triplet
        success, frame1 = cap.read()
        success2, frame2 = cap.read()
        success3, frame3 = cap.read()

    cap.release()
    video_writer.release()
    script_end = time.time()

    if total_inference_time > 0:
        fps_model = total_frames_predicted / total_inference_time
        print(f"Total model inference time: {total_inference_time:.2f} s")
        print(f"Model inference speed   : {fps_model:.2f} frames/s")

    print(f"Total script runtime: {script_end - script_start:.2f} s")
    print(f"Output video saved to: {output_video_path}")
    print(f"CSV saved to        : {output_csv_path}")
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--queue_length", type=int, default=5)

    args = parser.parse_args()
    run_tracknet(args.video_path, args.model_path, args.output_dir, args.queue_length)
