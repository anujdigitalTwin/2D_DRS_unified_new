from utils.track_net_v3.tracknet_csv import load_tracknet_v3_csv
import cv2


def collect_data_tracknet_v3(model, draw_bboxes=False):
    """
    TrackNet V3 data collection (CSV mode).
    Only loads frames and then fills detections from CSV.
    """

    cap = cv2.VideoCapture(model.input_video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print("TrackNetV3: Total Frames =", total_frames)

    model.positions_per_frame = [None] * total_frames
    model.frames = []
    model.ball_detections_df = None
    model.original_frames = []

    # --- STUMP DETECTION ---
    stump_img = cv2.imread(model.stump_img_path)
    _ = model.detect_and_draw_boxes_with_overlay(stump_img, stump_img, draw=True)

    if len(model.DETECTED_BOXES) == 2:
        model.selected_stump = min(model.DETECTED_BOXES, key=lambda s: s[1])

    model.detect_and_crop(stump_img, class_name='stumps')

    # ---- Load all frames ----
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        model.frames.append(frame.copy())

    cap.release()

    # ---- Load CSV detections ----
    det_df, pos_list, orig_frames = load_tracknet_v3_csv(
        model.tracknet_csv_path,
        total_frames
    )

    model.ball_detections_df = det_df
    model.positions_per_frame = pos_list
    model.original_frames = orig_frames

    print("TrackNetV3: CSV → Model populated successfully")

    return total_frames
