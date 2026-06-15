import os
import sys
import cv2
import numpy as np
import pandas as pd
import time
import queue
import onnxruntime as ort

from dotenv import load_dotenv,find_dotenv
print("Looking for .env file at:", find_dotenv())
load_dotenv()

# Constants
BATCH_SIZE = 1
INPUT_HEIGHT = 288
INPUT_WIDTH = 512


# -------------------------
# 🔥 LOAD ONNX MODEL
# -------------------------
# def pre_load_model_onnx():
#     model_path = os.path.join("AI_models", "TrackNetV4.onnx")

#     sess_options = ort.SessionOptions()
#     sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

#     session = ort.InferenceSession(
#         model_path,
#         sess_options,
#         providers=["CPUExecutionProvider"]  # change to CUDAExecutionProvider if needed
#     )

#     print("✅ ONNX model loaded:", model_path)

#     # Get input/output names
#     input_name = session.get_inputs()[0].name
#     output_name = session.get_outputs()[0].name

#     # Warmup
#     try:
#         dummy_input = np.zeros((1, 9, 288, 512), dtype=np.float32)
#         session.run([output_name], {input_name: dummy_input})
#     except Exception as e:
#         print(f"[WARNING] Warmup failed: {e}")

#     return session, input_name, output_name
def pre_load_model_onnx():
    # model_path = os.path.join("AI_models", "TrackNetV4.onnx")
    model_path = os.path.join(os.getenv("BALL_TRACKING_MODEL_PATH", "AI_models/ball-tracking"), "ball-tracking.onnx")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"ONNX model not found at: {model_path}")
    # ----------------------------
    # 1. Session optimization options
    # ----------------------------
    sess_options = ort.SessionOptions()

    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # Important for GPU + video models
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_options.intra_op_num_threads = 2
    sess_options.inter_op_num_threads = 2

    # Memory optimization (reduces fragmentation)
    sess_options.enable_mem_pattern = True
    sess_options.enable_mem_reuse = True

    # ----------------------------
    # 2. GPU Execution Providers
    # ----------------------------
    providers = [
        ("CUDAExecutionProvider", {
            "device_id": 0,
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "do_copy_in_default_stream": True,
        }),
        "CPUExecutionProvider"
    ]

    # If TensorRT is available, it will be used automatically if inserted first:
    # providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]

    # ----------------------------
    # 3. Create session
    # ----------------------------
    session = ort.InferenceSession(
        model_path,
        sess_options=sess_options,
        providers=providers
    )

    print("🚀 ONNX model loaded (GPU optimized):", model_path)
    print("🧠 Active providers:", session.get_providers())

    # ----------------------------
    # 4. Input / Output names
    # ----------------------------
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # ----------------------------
    # 5. Warmup (lightweight + stable)
    # ----------------------------
    try:
        # Use minimal batch warmup to avoid VRAM spike
        dummy_input = np.zeros((1, 9, 288, 512), dtype=np.float32)

        # Run multiple small warmups instead of one heavy spike
        for _ in range(2):
            _ = session.run([output_name], {input_name: dummy_input})

        print("🔥 ONNX warmup completed")

    except Exception as e:
        print(f"[WARNING] Warmup failed: {e}")

    return session, input_name, output_name


# -------------------------
# 🔥 INFERENCE
# -------------------------
def run_model_inference(session, input_name, output_name, frames):
    input_batch = []

    for frame in frames:
        resized_frame = cv2.resize(frame[..., ::-1], (INPUT_WIDTH, INPUT_HEIGHT))
        frame_array = np.transpose(resized_frame, (2, 0, 1))
        input_batch.extend(frame_array[:3])

    input_batch = np.asarray(input_batch).reshape((1, 9, INPUT_HEIGHT, INPUT_WIDTH)).astype('float32') / 255

    inference_start_time = time.time()

    predictions = session.run(
        [output_name],
        {input_name: input_batch}
    )[0]

    inference_end_time = time.time()
    inference_time = inference_end_time - inference_start_time

    return predictions, inference_time


# -------------------------
# 🔥 POST PROCESS (UNCHANGED)
# -------------------------
def post_process_predictions(self, predictions, frame1, frame2, frame3, frame_count, width_ratio, height_ratio, predicted_points_queue, show_frame):

    binary_predictions = (predictions > 0.5).astype('float32')
    binary_heatmaps = (binary_predictions[0] * 255).astype('uint8')

    for i, current_frame in enumerate([frame1, frame2, frame3]):

        if np.amax(binary_heatmaps[i]) <= 0:
            continue
        else:
            contours, _ = cv2.findContours(binary_heatmaps[i].copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            bounding_boxes = [cv2.boundingRect(contour) for contour in contours]
            largest_bounding_box = max(bounding_boxes, key=lambda r: r[2] * r[3])

            predicted_x_center = int(width_ratio * (largest_bounding_box[0] + largest_bounding_box[2] / 2))
            predicted_y_center = int(height_ratio * (largest_bounding_box[1] + largest_bounding_box[3] / 2))

            predicted_points_queue.appendleft((predicted_x_center, predicted_y_center))
            predicted_points_queue.pop()

            new_row = pd.DataFrame({
                'frame': [frame_count + 1],
                'cx': [predicted_x_center],
                'cy': [predicted_y_center],
                'method': ['TrackNet']
            })

            self.ball_detections_df = pd.concat(
                [self.ball_detections_df, new_row],
                ignore_index=True
            )

        frame_count += 1

    return True


# -------------------------
# 🔥 MAIN PIPELINE
# -------------------------
def collect_data_tracknet_v4_modified_onnx(self, session=None, input_name=None, output_name=None):

    if session is None:
        session, input_name, output_name = pre_load_model_onnx()
    else:
        print("✅ Using preloaded ONNX model")

    video_path = self.masked_video if self.masked_video else self.input_video_path

    queue_length = 8
    show_frame = False

    self.ball_detections_df = pd.DataFrame(columns=['frame', 'cx', 'cy', 'method'])
    predicted_points_queue = queue.deque([None] * queue_length)

    video_capture = cv2.VideoCapture(video_path)

    success, frame1 = video_capture.read()
    success, frame2 = video_capture.read()
    success, frame3 = video_capture.read()

    height_ratio = frame1.shape[0] / INPUT_HEIGHT
    width_ratio = frame1.shape[1] / INPUT_WIDTH

    frame_count = 0
    total_inference_time = 0.0
    start_time = time.time()

    while success:
        frames = [frame1, frame2, frame3]

        predictions, inference_time = run_model_inference(
            session, input_name, output_name, frames
        )

        continue_processing = post_process_predictions(
            self, predictions, frame1, frame2, frame3,
            frame_count, width_ratio, height_ratio,
            predicted_points_queue, show_frame
        )

        if not continue_processing:
            break

        total_inference_time += inference_time
        frame_count += 3

        success, frame1 = video_capture.read()
        success, frame2 = video_capture.read()
        success, frame3 = video_capture.read()

    end_time = time.time()

    if total_inference_time > 0:
        inference_speed = frame_count / total_inference_time
        print(f'Total inference time: {total_inference_time:.2f}s')
        print(f'Inference speed: {inference_speed:.2f} FPS')

    print(f'Total runtime: {end_time - start_time:.2f}s')
    print('✅ Prediction complete')