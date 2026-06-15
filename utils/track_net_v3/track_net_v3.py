# from utils.LBWDetection import LBWDetectionModel
# from utils.track_net_v3.tracknet_csv import load_tracknet_v3_csv
from utils.track_net_v3.Tracknetv3 import read_video_frames, resize_frames, write_video, build_tracknet_from_checkpoint, build_inpaint_from_checkpoint, run_tracknet_inference, run_inpaintnet, draw_on_frames
# from utils.LBWDetection import LBWDetectionModel
# import utils.track_net_v3.modelfinal as models
# import cv2
import os
import pandas as pd
import torch
import numpy as np
from dotenv import load_dotenv,find_dotenv
print("Looking for .env file at:", find_dotenv())
load_dotenv()

def collect_data_tracknet_v3(model, draw_bboxes=False):
    """
    TrackNet V3 data collection (CSV mode).
    Only loads frames and then fills detections from CSV.
    """
    # Model input resolution (common for TrackNet repos)
    MODEL_W = 512
    MODEL_H = 288

    # Working detection resolution (user requested 1280x720)
    DETECT_W = 1280
    DETECT_H = 720

    HEATMAP_VIS_TH = 0.01  # threshold for heatmap visibility

    # TRACKNET_V3_SCRIPT = os.path.join("utils", "track_net_v3", "Tracknetv3.py")
    # TRACKNET_MODEL = os.path.join("AI_models", "TrackNet_best.pt")
    # TRACKNET_MODEL_inpaint = os.path.join("AI_models", "InpaintNet_best.pt")
    TRACKNET_MODEL = os.path.join(os.getenv("BALL_TRACKING_MODEL_PATH", "AI_models/ball-tracking"), "ball-tracking.pt")
    TRACKNET_MODEL_inpaint = os.path.join(os.getenv("BALL_TRACKING_MODEL_PATH", "AI_models/ball-tracking"), "inpaint-tracking.pt")
    # os.makedirs(OUTPUT_DIR, exist_ok=True)
    # video_file = os.path.abspath(self.input_video_path)
    video_base = os.path.splitext(os.path.basename(model.input_video_path))[0]
    # tracknet_csv_path = os.path.join(model.output_dir, f"{video_base}_ball.csv")
    # detections = pd.DataFrame(columns=['frame', 'cx', 'cy', 'method'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # os.makedirs(model.output_dir, exist_ok=True)

    # 1) Read original frames and fps
    print("Reading video frames...")
    orig_frames, fps = read_video_frames(model.masked_video if model.masked_video else model.input_video_path)
    orig_h, orig_w = orig_frames[0].shape[:2]
    print(f"Original video size: {orig_w}x{orig_h}, {len(orig_frames)} frames, fps={fps}")

    # 2) Resize to detection size (1280x720) — mandatory as user requested
    print(f"Resizing frames to detection size: {DETECT_W}x{DETECT_H}")
    detect_frames = resize_frames(orig_frames, DETECT_W, DETECT_H)

    # Save working 720p video
    working_720p = os.path.join(model.output_dir, "working_720p.mp4")
    write_video(detect_frames, working_720p, fps, (DETECT_W, DETECT_H))
    print(f"Wrote 720p working video to {working_720p}")

    # 3) Resize to model input
    print(f"Resizing detection frames to model input: {MODEL_W}x{MODEL_H}")
    model_frames = resize_frames(detect_frames, MODEL_W, MODEL_H)

    # 4) Load models
    print("Loading TrackNet checkpoint...")
    tracknet, seq_len, bg_mode = build_tracknet_from_checkpoint(TRACKNET_MODEL, device)

    inpaintnet = None
    seq_len_inpaint = seq_len
    if TRACKNET_MODEL_inpaint is not None:
        print("Loading InpaintNet checkpoint...")
        inpaintnet, seq_len_inpaint = build_inpaint_from_checkpoint(TRACKNET_MODEL_inpaint, device)

    # 5) Run TrackNet inference on model-sized frames
    print("Running TrackNet inference...")
    raw_pred = run_tracknet_inference(tracknet, model_frames, seq_len, bg_mode, device, batch_size=8)

    # 6) Scale coordinates from model size (MODEL_W x MODEL_H) -> ORIGINAL frame size (orig_w x orig_h)
    # Note: frames were resized: original -> detect (1280x720) -> model (512x288)
    # raw_pred coordinates are in model resolution (MODEL_W x MODEL_H). We scale directly to ORIGINAL size via two-step scale:
    # first scale model->detect, then detect->original
    sx_model_to_detect = DETECT_W / float(MODEL_W)
    sy_model_to_detect = DETECT_H / float(MODEL_H)
    sx_detect_to_orig = orig_w / float(DETECT_W)
    sy_detect_to_orig = orig_h / float(DETECT_H)
    sx = sx_model_to_detect * sx_detect_to_orig
    sy = sy_model_to_detect * sy_detect_to_orig

    scaled_pred = {'Frame': [], 'X': [], 'Y': [], 'Visibility': []}
    for i in range(len(raw_pred['Frame'])):
        frame_idx = int(raw_pred['Frame'][i])
        x_mod = raw_pred['X'][i]
        y_mod = raw_pred['Y'][i]
        v = int(raw_pred['Visibility'][i])
        # scale: model coords -> detect -> original
        x_orig = int(np.clip(round(x_mod * sx), 0, orig_w - 1))
        y_orig = int(np.clip(round(y_mod * sy), 0, orig_h - 1))
        # print(f"Frame {frame_idx}: Model({x_mod},{y_mod}) -> Orig({x_orig},{y_orig}), Vis={v}")
        scaled_pred['Frame'].append(frame_idx)   # 0-based frame index
        scaled_pred['X'].append(x_orig)
        scaled_pred['Y'].append(y_orig)
        scaled_pred['Visibility'].append(v)
    # print(scaled_pred)
    # 7) Run InpaintNet (optional) on scaled coordinates (works in original pixel space)
    if inpaintnet is not None:
        print("Running InpaintNet to fill missing detections...")
        scaled_pred = run_inpaintnet(inpaintnet, scaled_pred, seq_len_inpaint, device, (orig_w, orig_h))
    vis_frames = [f.copy() for f in orig_frames]
    vis_frames = draw_on_frames(vis_frames, scaled_pred, color=(0,0,255), radius=4)
    out_vid = os.path.join(model.output_dir, f"pred.mp4")
    write_video(vis_frames, out_vid, fps, (orig_w, orig_h))
    print(f"Wrote visualization video to {out_vid}")
    # print(scaled_pred)
    df = pd.DataFrame(scaled_pred)

    model.ball_detections_df = (
        df[df['Visibility'] == 1]
        .rename(columns={'Frame': 'frame', 'X': 'cx', 'Y': 'cy'})
        [['frame', 'cx', 'cy']]
    )

    model.ball_detections_df['method'] = 'YOLO'
    # print(model.ball_detections_df)
    # return len(model.ball_detections_df)

    # Run the actual TrackNetV3 script
    # print({(model.input_video_path)})

    # cmd = f'python "{TRACKNET_V3_SCRIPT}" --video "{model.input_video_path}" --tracknet "{TRACKNET_MODEL}" --inpaint {TRACKNET_MODEL_inpaint} --output_dir "{model.output_dir}"'

    # print("▶ Running:", cmd)
    # os.system(cmd)

    # # Check if CSV generated
    # if not os.path.exists(tracknet_csv_path):
    #     raise FileNotFoundError(
    #         f"❌ TrackNet V3 FAILED to generate CSV at {tracknet_csv_path}"
    #     )

    # print(f"✅ TrackNetV3 CSV Created: {tracknet_csv_path}")

    # cap = cv2.VideoCapture(model.input_video_path)
    # total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # print("TrackNetV3: Total Frames =", total_frames)

    # model.positions_per_frame = [None] * total_frames
    # model.frames = []
    # model.ball_detections_df = None
    # model.original_frames = []

    # # --- STUMP DETECTION ---
    # # stump_img = cv2.imread(model.stump_img_path)
    # # _ = model.detect_and_draw_boxes_with_overlay(stump_img, stump_img, draw=True)

    # # if len(model.DETECTED_BOXES) == 2:
    # #     model.selected_stump = min(model.DETECTED_BOXES, key=lambda s: s[1])

    # # model.detect_and_crop(stump_img, class_name='stumps')

    # # ---- Load all frames ----
    # while True:
    #     ret, frame = cap.read()
    #     if not ret:
    #         break
    #     model.frames.append(frame.copy())

    # cap.release()

    # # ---- Load CSV detections ----
    # det_df, pos_list, orig_frames = load_tracknet_v3_csv(
    #     tracknet_csv_path,
    #     total_frames
    # )

    # model.ball_detections_df = det_df
    # model.positions_per_frame = pos_list
    # model.original_frames = orig_frames

    # print("TrackNetV3: CSV → Model populated successfully")

    # return total_frames
