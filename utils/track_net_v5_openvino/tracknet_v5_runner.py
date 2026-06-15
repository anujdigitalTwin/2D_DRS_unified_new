def collect_data_tracknet_v5_openvino(self, draw_bboxes=False):
    import cv2
    import numpy as np
    import pandas as pd
    import os
    import tqdm
    import time
    from openvino import Core

    from utils.track_net_v5_openvino.datasets_factory.transforms.tracknet_transforms import Resize, ConcatChannels
    # Load environment variables from .env
    from dotenv import load_dotenv,find_dotenv
    print("Looking for .env file at:", find_dotenv())
    load_dotenv()
    def _heatmap_to_coords(heatmap: np.ndarray, threshold: int = 127):
        if heatmap.dtype != np.uint8:
            heatmap = heatmap.astype(np.uint8)

        _, binary_map = cv2.threshold(heatmap, threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            M = cv2.moments(largest_contour)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                
                mask = np.zeros(heatmap.shape, dtype=np.uint8)
                cv2.drawContours(mask, [largest_contour], -1, 255, -1)
                
                _, max_val, _, _ = cv2.minMaxLoc(heatmap, mask=mask)
                
                conf = round(max_val / 255.0, 4)
                
                return cx, cy, conf

        return None

    # -----------------------------
    # Load model
    # -----------------------------
    # model_path = os.path.join("AI_models", "TrackNetV5.pth")

    # MODEL_CONFIG = dict(
    #     type='TrackNetV5',
    #     backbone=dict(type='TrackNetV2Backbone', in_channels=13),
    #     neck=dict(type='TrackNetV2Neck'),
    #     head=dict(type='R_STRHead', in_channels=64, out_channels=3)
    # )

    # model = build_model(MODEL_CONFIG)

    # ckpt = torch.load(model_path, map_location="cpu")
    # state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    # state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    # model.load_state_dict(state_dict)
    # model.to(device).eval()

    # model_path = os.path.join(
    #     "AI_models",
    #     "openvino_model",
    #     "TrackNetV5.xml"
    # )
    model_path = os.path.join(os.getenv("BALL_TRACKING_MODEL_PATH", "AI_models/ball-tracking"), "ball-tracking.xml")
    weights_path = model_path.replace(".xml", ".bin")

    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"OpenVINO model XML not found: {model_path}")
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"OpenVINO model weights file not found: {weights_path}\n"
            "Please ensure the IR export produced both .xml and .bin files."
        )

    # --------------------------------------------------------
    # 1. Initialize OpenVINO Runtime
    # --------------------------------------------------------

    core = Core()

    # --------------------------------------------------------
    # 2. Read model
    # --------------------------------------------------------

    model = core.read_model(model=model_path, weights=weights_path)

    # --------------------------------------------------------
    # 3. Compile model for CPU
    # --------------------------------------------------------

    compiled_model = core.compile_model(
        model=model,
        device_name="CPU",
        config={
            "PERFORMANCE_HINT": "LATENCY"
        }
    )

    print("🚀 OpenVINO model loaded:", model_path)

    print("✅ TrackNetV5 model loaded")

    # -----------------------------
    # Video setup
    # -----------------------------
    cap = cv2.VideoCapture(self.input_video_path)
    if not cap.isOpened():
        raise Exception(f"❌ Cannot open video: {self.input_video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    input_size = (288, 512)
    self.ball_detections_df = pd.DataFrame(columns=['frame', 'cx', 'cy', 'method'])
    resizer = Resize(keys=['path_prev', 'path', 'path_next'], size=input_size)
    concatenator = ConcatChannels(
        keys=['path_prev', 'path', 'path_next'],
        output_key='image'
    )
    print("🚀 Running TrackNetV5 inference...")
    frame_idx_counter = 0
    iteration_count = 1

    total_inference_time = 0.0
    start_time = time.time()
    while cap.isOpened():
        ret1, frame1 = cap.read()
        ret2, frame2 = cap.read()
        ret3, frame3 = cap.read()

        if not ret1 or not ret2 or not ret3:
            break

        frame1_rgb = cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB)
        frame2_rgb = cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)
        frame3_rgb = cv2.cvtColor(frame3, cv2.COLOR_BGR2RGB)
        
        data_dict = {'path_prev': frame1_rgb, 'path': frame2_rgb, 'path_next': frame3_rgb}
        data_dict = resizer(data_dict)
        data_dict = concatenator(data_dict)
    
        image_np = data_dict['image']
        input_batch = image_np.transpose(2, 0, 1)[None, ...].astype(np.float32) / 255.0

        heatmap_preds = compiled_model([input_batch])[0]
        heatmaps_np = heatmap_preds.squeeze(0)

        for i in range(3):
            current_frame_idx = frame_idx_counter + i
            if current_frame_idx >= total_frames:
                continue

            single_heatmap_np = heatmaps_np[i] # 形状 (H, W)
            heatmap_uint8 = (single_heatmap_np * 255).astype(np.uint8)

            coords = _heatmap_to_coords(
                heatmap_uint8 
            )
    
            if coords is not None:
                cx, cy, conf = coords 

                # Scale back to original resolution
                cx = int(cx * video_width / 512)
                cy = int(cy * video_height / 288)

                if cx != 0 or cy != 0:
                    current_positions = [(cx, cy)]

                    new_row = pd.DataFrame({
                        'frame': [current_frame_idx],
                        'cx': [cx],
                        'cy': [cy],
                        'method': ['TrackNetV5']
                    })

                    self.ball_detections_df = pd.concat(
                        [self.ball_detections_df, new_row],
                        ignore_index=True
                    )
        frame_idx_counter += 3
        iteration_count += 1
    cap.release()
    end_time = time.time()

    # Output timing information
    total_inference_time = end_time - start_time
    if total_inference_time > 0:
        inference_speed = total_frames / total_inference_time
        print(f'Total model inference time: {total_inference_time:.2f} seconds')
        print(f'Model inference speed: {inference_speed:.2f} frames/sec')

    print(f'Total script runtime: {end_time - start_time:.2f} seconds')
    print('Prediction complete.')
    print(f"✅ TrackNetV5 done. Detections: {len(self.ball_detections_df)}")

    return total_frames