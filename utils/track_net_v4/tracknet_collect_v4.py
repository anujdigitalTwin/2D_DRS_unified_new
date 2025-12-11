import os
import cv2
import pandas as pd
from collections import deque
from tensorflow.keras.models import load_model
from utils.track_net_v4.ReshapeMotionInput import ReshapeMotionInput
from utils.track_net_v4.TransposeLayer import TransposeLayer
from utils.track_net_v4.TrackNetV4 import MotionPromptLayer, FusionLayerTypeA, FusionLayerTypeB
from utils.track_net_v4.trackne_pipeline_v4 import run_model_inference, post_process_predictions,INPUT_WIDTH, INPUT_HEIGHT  # adjust if needed    
def collect_data_tracknet_v4(self, draw_bboxes=False):
        """
        First pass: Collects all data (frames, positions, flags) without trajectory drawing.
        Assumes stumps are detected once.
        """
        cap = cv2.VideoCapture(self.input_video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print("Total Frames:",total_frames)
        self.positions_per_frame = [None] * total_frames
        self.frames = []
        frame_number = 0
        self.ball_detections_df = pd.DataFrame(columns=['frame', 'cx', 'cy', 'method'])
        self.has_ball_below_stump = False
        current_positions = []

        # ---- TrackNet Settings ----

        tracknet_frames = []  # holds 3 frames
        predicted_points_queue = deque([None] * 5, maxlen=5)

        # ---- Detect stump once ----
        stump_img = cv2.imread(self.stump_img_path)
        _ = self.detect_and_draw_boxes_with_overlay(stump_img, stump_img, draw=True)

        if len(self.DETECTED_BOXES) == 2:
            self.selected_stump = min(self.DETECTED_BOXES, key=lambda stump: stump[1])

        cropped_images, _ = self.detect_and_crop(stump_img, class_name='stumps')

        # ---- Scaling for TrackNet Output ----
        # Match original resolution with TrackNet inference resolution
        test_frame = cv2.imread(self.input_video_path) if isinstance(self.input_video_path, str) else None
        ret_tmp, tmp_frame = cap.read()
        orig_h, orig_w = tmp_frame.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        width_ratio = orig_w / float(INPUT_WIDTH)
        height_ratio = orig_h / float(INPUT_HEIGHT)

        # ---- Main tracking loop ----
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            self.frames.append(frame.copy())
            tracknet_frames.append(frame)

            current_positions = None  # reset each frame

            # ---- Run inference when 3-frame block available ----
            if len(tracknet_frames) == 3:

                try:
                    print("🔵 Loading TrackNet V4 model...")

                    tracknet_model_path = os.path.join("utils", "track_net_v4", "model_1.keras")

                    if not os.path.exists(tracknet_model_path):
                        raise FileNotFoundError("❌ TrackNet V4 model file missing: " + tracknet_model_path)

                    tracknet_model = load_model(
                        tracknet_model_path,
                        custom_objects={
                            "TransposeLayer": TransposeLayer,
                            "ReshapeMotionInput": ReshapeMotionInput,
                            "MotionPromptLayer": MotionPromptLayer,
                            "FusionLayerTypeA": FusionLayerTypeA,
                            "FusionLayerTypeB": FusionLayerTypeB,
                        },
                        compile=False
                    )
                    predictions, inference_time = run_model_inference(tracknet_model, tracknet_frames)

                    heatmaps = predictions[0]  # (3,H,W) output from TrackNet
                    heatmap = (heatmaps[2] > 0.5).astype("uint8") * 255  # last frame confidence map

                    contours, _ = cv2.findContours(heatmap.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                    if contours:
                        x, y, w, h = max([cv2.boundingRect(c) for c in contours], key=lambda r: r[2]*r[3])
                        cx_model = x + w / 2
                        cy_model = y + h / 2

                        cx = int(cx_model * width_ratio)
                        cy = int(cy_model * height_ratio)

                        current_positions = [(cx, cy)]

                        # Save detection
                        new_row = pd.DataFrame({
                            'frame': [frame_number + 1],
                            'cx': [cx],
                            'cy': [cy],
                            'method': ['TrackNet']
                        })
                        self.ball_detections_df = pd.concat([self.ball_detections_df, new_row], ignore_index=True)

                    else:
                        current_positions = None

                except Exception as e:
                    print("TrackNet Error:", e)
                    current_positions = None

                # Remove first frame to continue sliding window
                tracknet_frames.pop(0)

            # -------------------------------------

            self.positions_per_frame[frame_number] = current_positions

            # Update below stump detection
            if self.selected_stump and current_positions:
                if current_positions[0][1] > self.selected_stump[1]:
                    self.has_ball_below_stump = True

            frame_number += 1

        cap.release()
        return total_frames