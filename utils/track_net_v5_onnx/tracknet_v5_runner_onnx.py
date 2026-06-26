import os
import cv2
import time
import queue
import numpy as np
import pandas as pd
import onnxruntime as ort

from utils.track_net_v5.datasets_factory.transforms.tracknet_transforms import (
    Resize,
    ConcatChannels
)

# Load environment variables from .env
from dotenv import load_dotenv,find_dotenv
print("Looking for .env file at:", find_dotenv())
load_dotenv()

# =========================================================
# CONSTANTS
# =========================================================
INPUT_HEIGHT = 288
INPUT_WIDTH = 512
INPUT_CHANNELS = 9


# =========================================================
# ONNX MODEL LOADER
# =========================================================
def pre_load_model_v5_onnx():

    # model_path = os.path.join(
    #     "AI_models",
    #     "TrackNetV5.onnx"
    # )
    model_path = os.path.join(os.getenv("BALL_TRACKING_MODEL_PATH", "AI_models/ball-tracking"), "ball-tracking.onnx")

    if not os.path.exists(model_path):

        raise FileNotFoundError(
            f"❌ Model not found: {model_path}"
        )

    # -----------------------------------------------------
    # Session options
    # -----------------------------------------------------
    sess_options = ort.SessionOptions()

    sess_options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    sess_options.execution_mode = (
        ort.ExecutionMode.ORT_SEQUENTIAL
    )

    sess_options.intra_op_num_threads = 2
    sess_options.inter_op_num_threads = 2

    sess_options.enable_mem_pattern = True
    sess_options.enable_mem_reuse = True

    # -----------------------------------------------------
    # Providers
    # -----------------------------------------------------
    available_providers = ort.get_available_providers()

    providers = []

    if "CUDAExecutionProvider" in available_providers:

        providers.append((
            "CUDAExecutionProvider",
            {
                "device_id": 0,
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
                "do_copy_in_default_stream": True,
            }
        ))

    providers.append("CPUExecutionProvider")

    # -----------------------------------------------------
    # Create ONNX session
    # -----------------------------------------------------
    session = ort.InferenceSession(
        model_path,
        sess_options=sess_options,
        providers=providers
    )

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    print("\n" + "=" * 60)
    print("🚀 TrackNetV5 ONNX Model Loaded")
    print("=" * 60)

    print(f"📦 Model Path      : {model_path}")
    print(f"🧠 Providers       : {session.get_providers()}")
    print(f"📥 Input Name      : {input_name}")
    print(f"📤 Output Name     : {output_name}")
    print(f"📐 Input Shape     : {session.get_inputs()[0].shape}")
    print(f"📐 Output Shape    : {session.get_outputs()[0].shape}")

    # -----------------------------------------------------
    # Warmup
    # -----------------------------------------------------
    try:

        dummy_input = np.zeros(
            (
                1,
                INPUT_CHANNELS,
                INPUT_HEIGHT,
                INPUT_WIDTH
            ),
            dtype=np.float32
        )

        for _ in range(2):

            session.run(
                [output_name],
                {input_name: dummy_input}
            )

        print("🔥 Warmup Completed")

    except Exception as e:

        print(f"[WARNING] Warmup failed: {e}")

    print("=" * 60 + "\n")

    return (
        session,
        input_name,
        output_name
    )


# =========================================================
# TRACKNET V5 ONNX PIPELINE
# =========================================================
def collect_data_tracknet_v5_onnx(
    self,
    draw_bboxes=False,
    session=None,
    input_name=None,
    output_name=None
):

    # -----------------------------------------------------
    # Load ONNX model
    # -----------------------------------------------------
    if session is None:

        (
            session,
            input_name,
            output_name
        ) = pre_load_model_v5_onnx()

    else:

        print("✅ Using preloaded ONNX model")

    # -----------------------------------------------------
    # Helper: Heatmap -> coordinates
    # -----------------------------------------------------
    def _heatmap_to_coords(
        heatmap: np.ndarray,
        threshold: int = 127
    ):

        if heatmap.dtype != np.uint8:

            heatmap = heatmap.astype(np.uint8)

        _, binary_map = cv2.threshold(
            heatmap,
            threshold,
            255,
            cv2.THRESH_BINARY
        )

        contours, _ = cv2.findContours(
            binary_map,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return None

        largest_contour = max(
            contours,
            key=cv2.contourArea
        )

        M = cv2.moments(largest_contour)

        if M["m00"] <= 0:
            return None

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        mask = np.zeros(
            heatmap.shape,
            dtype=np.uint8
        )

        cv2.drawContours(
            mask,
            [largest_contour],
            -1,
            255,
            -1
        )

        _, max_val, _, _ = cv2.minMaxLoc(
            heatmap,
            mask=mask
        )

        confidence = round(
            max_val / 255.0,
            4
        )

        return cx, cy, confidence

    # -----------------------------------------------------
    # Video setup
    # -----------------------------------------------------
    video_path = (
        self.masked_video
        if self.masked_video
        else self.input_video_path
    )

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        raise Exception(
            f"❌ Cannot open video: {video_path}"
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    video_height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    video_width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    # -----------------------------------------------------
    # Dataframe
    # -----------------------------------------------------
    self.ball_detections_df = pd.DataFrame(
        columns=['frame', 'cx', 'cy', 'method']
    )

    # -----------------------------------------------------
    # TrackNetV5 transforms
    # -----------------------------------------------------
    resizer = Resize(
        keys=['path_prev', 'path', 'path_next'],
        size=(INPUT_HEIGHT, INPUT_WIDTH)
    )

    concatenator = ConcatChannels(
        keys=['path_prev', 'path', 'path_next'],
        output_key='image'
    )

    print("\n🚀 Running TrackNetV5 ONNX inference...\n")

    # -----------------------------------------------------
    # Runtime stats
    # -----------------------------------------------------
    frame_idx_counter = 0

    total_inference_time = 0.0

    start_time = time.time()

    # =====================================================
    # MAIN LOOP
    # =====================================================
    while cap.isOpened():

        ret1, frame1 = cap.read()
        ret2, frame2 = cap.read()
        ret3, frame3 = cap.read()

        if not ret1 or not ret2 or not ret3:
            break

        # -------------------------------------------------
        # RGB conversion
        # -------------------------------------------------
        frame1_rgb = cv2.cvtColor(
            frame1,
            cv2.COLOR_BGR2RGB
        )

        frame2_rgb = cv2.cvtColor(
            frame2,
            cv2.COLOR_BGR2RGB
        )

        frame3_rgb = cv2.cvtColor(
            frame3,
            cv2.COLOR_BGR2RGB
        )

        # -------------------------------------------------
        # TrackNetV5 preprocessing
        # -------------------------------------------------
        data_dict = {
            'path_prev': frame1_rgb,
            'path': frame2_rgb,
            'path_next': frame3_rgb
        }

        data_dict = resizer(data_dict)

        data_dict = concatenator(data_dict)

        image_np = data_dict['image']

        image_tensor = (
            image_np
            .transpose(2, 0, 1)
            .astype(np.float32)
            / 255.0
        )

        image_tensor = np.expand_dims(
            image_tensor,
            axis=0
        )

        # -------------------------------------------------
        # ONNX inference
        # -------------------------------------------------
        inference_start = time.time()

        heatmap_preds = session.run(
            [output_name],
            {input_name: image_tensor}
        )[0]

        inference_end = time.time()

        total_inference_time += (
            inference_end - inference_start
        )

        heatmaps_np = heatmap_preds.squeeze(0)

        # -------------------------------------------------
        # Postprocess
        # -------------------------------------------------
        for i in range(3):

            current_frame_idx = (
                frame_idx_counter + i
            )

            if current_frame_idx >= total_frames:
                continue

            heatmap_uint8 = (
                heatmaps_np[i] * 255
            ).astype(np.uint8)

            coords = _heatmap_to_coords(
                heatmap_uint8
            )

            if coords is None:
                continue

            cx, cy, conf = coords

            # ---------------------------------------------
            # Scale back to original resolution
            # ---------------------------------------------
            cx = int(
                cx * video_width / INPUT_WIDTH
            )

            cy = int(
                cy * video_height / INPUT_HEIGHT
            )

            if cx == 0 and cy == 0:
                continue

            new_row = pd.DataFrame({
                'frame': [current_frame_idx],
                'cx': [cx],
                'cy': [cy],
                'method': ['TrackNetV5_ONNX']
            })

            self.ball_detections_df = pd.concat(
                [
                    self.ball_detections_df,
                    new_row
                ],
                ignore_index=True
            )

        frame_idx_counter += 3

    # =====================================================
    # CLEANUP
    # =====================================================
    cap.release()

    total_runtime = (
        time.time() - start_time
    )

    fps = (
        total_frames / total_runtime
        if total_runtime > 0 else 0
    )

    inference_fps = (
        total_frames / total_inference_time
        if total_inference_time > 0 else 0
    )

    print("\n" + "=" * 60)
    print("✅ TrackNetV5 ONNX Completed")
    print("=" * 60)

    print(f"🎞️ Total Frames      : {total_frames}")
    print(f"⚡ Inference FPS     : {inference_fps:.2f}")
    print(f"🚀 Pipeline FPS      : {fps:.2f}")
    print(f"🎯 Total Detections  : {len(self.ball_detections_df)}")
    print(f"⏱️ Total Runtime      : {total_runtime:.2f}s")

    print("=" * 60 + "\n")

    return total_frames