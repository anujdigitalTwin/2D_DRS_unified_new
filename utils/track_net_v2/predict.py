import os
import cv2
import torch
import pandas as pd
from utils.track_net_v2.new_utils import*

DEFAULT_TRACKNET_V2  = os.path.join("AI_models", "TrackNetV2.pt")

def run_tracknet(video_file: str, model_file= DEFAULT_TRACKNET_V2):

    print("\n==============================")
    print("🎯 TrackNet Ball Tracking Started")
    print("==============================\n")

    # -------------------- MODEL VALIDATION --------------------
    # Check if model file exists
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"❌ Model file not found: {model_file}")
    
    # Check file size (should be reasonable for a model)
    file_size = os.path.getsize(model_file)
    print(f"📦 Model file size: {file_size:,} bytes")
    
    # Valid PyTorch models are usually > 10MB
    if file_size < 10000000:  # Less than 10MB
        print("⚠️ Warning: Model file seems small, may be incomplete")
    
    # -------------------- GPU CHECK --------------------
    if not torch.cuda.is_available():
        print("⚠️ GPU not available, using CPU (will be slower)")
        device = "cpu"
    else:
        device = "cuda"
        print("⚡ Using GPU for TrackNet Inference...\n")

    # -------------------- LOAD MODEL (with error handling) --------------------
    try:
        checkpoint = torch.load(model_file, map_location=device)
        print("✅ Model file loaded successfully")
    except Exception as e:
        raise RuntimeError(f"❌ Failed to load model file: {e}\n"
                          "This usually means the model file is corrupted.\n"
                          "Please check if the file downloaded completely.")

    if "param_dict" not in checkpoint:
        raise ValueError("❌ Model file is NOT a valid TrackNet checkpoint (missing 'param_dict').")

    param_dict = checkpoint["param_dict"]
    model_name = param_dict["model_name"]
    num_frame = param_dict["num_frame"]
    input_type = param_dict["input_type"]

    print(f"📦 Model Loaded: {model_name} | Frames/block: {num_frame}")

    model = get_model(model_name, num_frame, input_type).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # -------------------- VIDEO SETUP --------------------
    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        raise FileNotFoundError(f"❌ Video not found: {video_file}")

    # Get video properties
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📹 Video Info:")
    print(f"   Resolution: {video_width}x{video_height}")
    print(f"   FPS: {fps}")
    print(f"   Total frames: {total_frames}")
    
    ratio = video_height / HEIGHT

    detections = []
    frame_count = 0

    print("\n🚀 Running inference...")
    
    # Progress tracking
    processed_frames = 0

    while True:
        frames = []

        # Collect required number of frames
        for _ in range(num_frame):
            ret, frame = cap.read()
            if not ret:
                break

            frames.append(frame)
            frame_count += 1

        if len(frames) != num_frame:
            print(f"\n📊 Processed {processed_frames} frames out of {total_frames}")
            break  # End of video

        # Prepare model input
        x = get_frame_unit(frames, num_frame).to(device)

        with torch.no_grad():
            y_pred = model(x).cpu().numpy()

        masks = (y_pred > 0.5).astype("uint8") * 255
        masks = masks.reshape(num_frame, HEIGHT, WIDTH)

        # Extract ball positions
        for i, mask in enumerate(masks):
            cx, cy = get_object_center(mask)
            
            # Scale coordinates back to original video resolution
            cx, cy = int(cx * ratio), int(cy * ratio)

            abs_frame_number = frame_count - (num_frame - i)
            detections.append((abs_frame_number, cx, cy,'TrackNetV2'))
            
            # Optional: Add visibility flag
            visibility = 1 if cx > 0 or cy > 0 else 0
            if cx == 0 and cy == 0:
                # No detection
                pass
            
        processed_frames += num_frame
        
        # Show progress every 100 frames
        if processed_frames % 100 == 0:
            print(f"   Processed {processed_frames}/{total_frames} frames...")

    cap.release()
    
    # Create DataFrame with proper data types
    if detections:
        df = pd.DataFrame(detections, columns=['frame', 'cx', 'cy', 'method'])

        ##################################################

        # 🔥 Remove rows where ball was NOT detected (cx=0 and cy=0)
        df = df[(df['cx'] != 0) | (df['cy'] != 0)]

        # Optional: re-assign sequential frame numbers (helps visualization)
        df = df.reset_index(drop=True)

        #################################################
        
        # Sort by frame number
        df = df.sort_values("frame").reset_index(drop=True)
        
        # Add frame numbers for any missing frames (if any)
        if len(df) > 0:
            expected_frames = list(range(1, total_frames + 1))
            detected_frames = df["frame"].tolist()
            
            # Find missing frames
            missing_frames = [f for f in expected_frames if f not in detected_frames]
            if missing_frames:
                print(f"⚠️  Note: No detections for {len(missing_frames)} frames")
    else:
        df = pd.DataFrame(columns=['frame', 'cx', 'cy', 'method'])
        print("⚠️  No ball detections found in the video!")

    print("\n✅ TrackNet Detection Completed!")
    print(f"📊 Total detections: {len(df)}")
    print(f"📈 Detection rate: {len(df)/total_frames:.2%}" if total_frames > 0 else "")

    return df