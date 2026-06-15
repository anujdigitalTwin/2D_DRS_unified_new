
import os
import cv2
import torch
import pandas as pd
from dotenv import load_dotenv,find_dotenv
print("Looking for .env file at:", find_dotenv())
load_dotenv()

from utils.track_net_v2.new_utils import (
    get_model,
    get_object_center,
    get_frame_unit,
    HEIGHT,
    WIDTH,
)

# Default model path (project root)
# DEFAULT_TRACKNET_V2_MODEL = os.path.join("AI_models", "TrackNetV2.pt")
DEFAULT_TRACKNET_V2_MODEL = os.path.join(os.getenv("BALL_TRACKING_MODEL_PATH", "AI_models/ball-tracking"), "ball-tracking.pt")

def collect_data_tracknet_v2(self, draw_bboxes=False):
    """
    TrackNet v2 runner (IN-MEMORY)

    ✔ No subprocess
    ✔ No CSV
    ✔ No video saved
    ✔ Compatible with LBWDetectionModel
    """

    print("\n🎯 Running TrackNet v2 (IN-MEMORY MODE)")

    # --------------------------------------------------
    # Resolve paths
    # --------------------------------------------------
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    # video_file = os.path.abspath(self.input_video_path)
    video_file = os.path.abspath(self.masked_video if self.masked_video else self.input_video_path)
    # model_file = getattr(
    #     self,
    #     "tracknet_model_path",
    #     os.path.join(project_root, "AI_models", "TrackNetV2.pt"),
    # )
    model_file = os.path.join(os.getenv("BALL_TRACKING_MODEL_PATH", "AI_models/ball-tracking"), "ball-tracking.pt")
    model_file = os.path.abspath(model_file)

    if not os.path.exists(video_file):
        raise FileNotFoundError(f"❌ Video not found: {video_file}")

    if not os.path.exists(model_file):
        raise FileNotFoundError(f"❌ TrackNet model not found: {model_file}")

    # --------------------------------------------------
    # Device
    # --------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"⚡ Device: {device}")

    # --------------------------------------------------
    # Load model
    # --------------------------------------------------
    checkpoint = torch.load(model_file, map_location=device)

    if "param_dict" not in checkpoint:
        raise ValueError("❌ Invalid TrackNet model (missing param_dict)")

    param_dict = checkpoint["param_dict"]
    model_name = param_dict["model_name"]
    num_frame = param_dict["num_frame"]
    input_type = param_dict["input_type"]

    model = get_model(model_name, num_frame, input_type).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"✅ Model loaded: {model_name} | frames={num_frame}")

    # --------------------------------------------------
    # Video setup
    # --------------------------------------------------
    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        raise RuntimeError(f"❌ Cannot open video: {video_file}")

    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ratio = video_height / HEIGHT

    print(f"📹 Video: {video_width}x{video_height} | Frames={total_frames}")

    # --------------------------------------------------
    # Inference loop
    # --------------------------------------------------
    detections = []
    frame_index = 0

    while True:
        frames = []

        for _ in range(num_frame):
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
            frame_index += 1

        if len(frames) != num_frame:
            break

        x = get_frame_unit(frames, num_frame).to(device)

        with torch.no_grad():
            y_pred = model(x).cpu().numpy()

        masks = (y_pred > 0.5).astype("uint8") * 255
        masks = masks.reshape(num_frame, HEIGHT, WIDTH)

        for i, mask in enumerate(masks):
            cx, cy = get_object_center(mask)
            cx, cy = int(cx * ratio), int(cy * ratio)

            abs_frame = frame_index - (num_frame - i)

            if cx > 0 or cy > 0:
                detections.append(
                    (abs_frame, cx, cy, "TrackNetV2")
                )

    cap.release()

    # --------------------------------------------------
    # Convert to DataFrame (LBW expects this)
    # --------------------------------------------------
    if detections:
        df = pd.DataFrame(
            detections,
            columns=["frame", "cx", "cy", "method"],
        )
        df = df.sort_values("frame").reset_index(drop=True)
    else:
        df = pd.DataFrame(columns=["frame", "cx", "cy", "method"])

    print(f"✅ TrackNet detections: {len(df)}")

    # --------------------------------------------------
    # IMPORTANT: assign to LBWDetectionModel
    # --------------------------------------------------
    self.ball_detections_df = df

    print("📌 TrackNet v2 data injected into LBW pipeline\n")

    return
