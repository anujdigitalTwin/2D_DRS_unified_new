import cv2
import pandas as pd
from utils.track_net_v2.predict import run_tracknet  # adjust if needed

def collect_data_tracknet_v2(model, draw_bboxes=False):
    """
    TrackNet V2 implementation of data collection.
    """
    # cap = cv2.VideoCapture(model.input_video_path)
    # total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # print("Total Frames:", model.total_frames)

    model.positions_per_frame = [None] * model.total_frames
    # model.frames = []
    frame_number = 0

    model.has_ball_below_stump = False

    # ---- STUMP DETECTION ----
    # stump_img = cv2.imread(model.stump_img_path)
    # _ = model.detect_and_draw_boxes_with_overlay(stump_img, stump_img, draw=True)

    # if len(model.DETECTED_BOXES) == 2:
    #     model.selected_stump = min(model.DETECTED_BOXES, key=lambda s: s[1])

    # model.detect_and_crop(stump_img, class_name='stumps')

    # ---- READ FRAMES ONLY ----
    # while cap.isOpened():
    #     ret, frame = cap.read()
    #     if not ret:
    #         break

    #     # model.frames.append(frame.copy())
    #     model.positions_per_frame[frame_number] = None
    #     frame_number += 1

    # cap.release()

    # ---- TrackNet inference ----
    model.ball_detections_df = run_tracknet(model.input_video_path)
    print(f"TrackNet V2 detections:\n", model.ball_detections_df)
    print("📌 Frames loaded successfully — TrackNet v2 has provided ball detections.")

    # return model.total_frames
