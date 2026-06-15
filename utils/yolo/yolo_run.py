import cv2
import pandas as pd
import os
from ultralytics import YOLO
from dotenv import load_dotenv,find_dotenv
print("Looking for .env file at:", find_dotenv())
load_dotenv()
def collect_data_yolo(self, draw_bboxes=False):
    # yolo_model_path = os.path.join("AI_models", "ball_segmentation.pt")
    yolo_model_path = os.path.join(os.getenv("BALL_TRACKING_MODEL_PATH", "AI_models/ball-tracking"), "ball-tracking.pt")
    ball_detection_model = YOLO(yolo_model_path).to(self.device)
    print("Ball detection Model is:", ball_detection_model.info())
    cap = cv2.VideoCapture(self.masked_video if self.masked_video else self.input_video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # print("Total Frames:",total_frames)
    self.positions_per_frame = [None] * self.total_frames
    # self.frames = []
    frame_number = 0
    # self.ball_detections_df = pd.DataFrame(columns=['frame', 'cx', 'cy', 'method'])
    # self.has_ball_below_stump = False
    # current_positions = []


    # # Detect stumps once (no drawing)
    # stump_img = cv2.imread(self.stump_img_path)
    # _ = self.detect_and_draw_boxes_with_overlay(stump_img, stump_img, draw=True)
    # if len(self.DETECTED_BOXES) == 2:
    #     self.selected_stump = min(self.DETECTED_BOXES, key=lambda stump: stump[1])

    # cropped_images, _ = self.detect_and_crop(cv2.imread(self.stump_img_path), class_name='stumps')

    while cap.isOpened():
        # for frame in self.frames:
        ret, frame = cap.read()
        if not ret:
            break

        # self.frames.append(frame.copy())
        current_positions = []

        # Ball detection
        results = ball_detection_model(frame)
            
        # Optional: Draw ball bboxes during collection (set draw_bboxes=True if needed for debugging)
        for result in results:
            boxes = result.boxes
            masks = result.masks

            # Skip if no boxes detected
            if boxes is None or len(boxes) == 0:
                continue

            # Confidence tensor (shape: [N])
            confidences = boxes.conf

            # Index of highest confidence detection
            best_idx = int(confidences.argmax())

            # Extract best box
            best_box = boxes[best_idx]
            best_conf = float(confidences[best_idx])

            # Draw only the best detection
            frame = self._draw_ball_bbox_and_conf(
                frame,
                best_box,
                masks[best_idx] if masks is not None else None,
                best_conf,
                draw_bboxes=draw_bboxes
            )

            # Bounding box coordinates
            x1, y1, x2, y2 = map(int, best_box.xyxy[0])
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            current_positions.append((center_x, center_y))
            # boxes = result.boxes
                # masks = result.masks
                # confidences = result.boxes.conf
                # frame = self._draw_ball_bbox_and_conf(frame, boxes, masks, confidences, draw_bboxes=draw_bboxes)
                
                # for i, box in enumerate(boxes):
                #     x1, y1, x2, y2 = map(int, box.xyxy[0])
                #     center_x = (x1 + x2) // 2
                #     center_y = (y1 + y2) // 2
                #     current_positions.append((center_x, center_y))

                    # Collect to DF
            new_row = pd.DataFrame({'frame': [frame_number + 1], 'cx': [center_x], 'cy': [center_y], 'method': ['YOLO']})
            self.ball_detections_df = pd.concat([self.ball_detections_df, new_row], ignore_index=False)

            self.positions_per_frame[frame_number] = current_positions if current_positions else None

            # Update BELOW_STUMP flag (cumulative)
            # if self.selected_stump and current_positions:
            #     if current_positions[0][1] > self.selected_stump[1]:
            #         self.has_ball_below_stump = True

            frame_number += 1
        

    cap.release()
    # return self.total_frames