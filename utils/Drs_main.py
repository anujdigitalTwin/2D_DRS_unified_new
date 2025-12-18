import os
import math
import cv2
import json
import tempfile
import pandas as pd
import numpy as np
from moviepy.editor import VideoFileClip, ImageClip, CompositeVideoClip, vfx
from datetime import datetime
from dotenv import load_dotenv
# ----------------------------
# CONFIGURATION
# -----------------------------




###############################
# RUN_STATE = {"logged": set()}

# def log_once(message: str):
#     if message not in RUN_STATE["logged"]:
#         print(message)
#         RUN_STATE["logged"].add(message)
###############################

def safe_write(out, frame):
    """Ensure frame is 3-channel before writing to video."""
    if frame is None:
        return
    if len(frame.shape) == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    out.write(frame)

# --- Base directory (your project root)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)


# data folder → utils/data
DATA_DIR = os.path.join(BASE_DIR, "data")
load_dotenv()

# MODEL_VERSION = os.getenv("MODEL_VERSION", "yolo")
# print(f"🔧 MODEL_VERSION = {MODEL_VERSION}")

# OUTPUT_DIR = os.path.join(ROOT_DIR, "output")
# INPUT_DIR = os.path.join(ROOT_DIR, "input")

# ✅ NOW create run-specific folder
# from datetime import datetime
# timestamp = datetime.now().strftime("%d-%m_%H-%M-%S")
# folder_name = f"{MODEL_VERSION}_{timestamp}"

# output_dir = os.path.join(OUTPUT_DIR, folder_name)
# os.makedirs(output_dir, exist_ok=True)

IMAGES_DIR = os.path.join(ROOT_DIR, "images")
ASSETS_DIR = IMAGES_DIR
SPONSOR_LOGO = os.path.join(ASSETS_DIR, "sponsor.png")

LINE_COLOR_1 = (85, 45, 0)
LINE_COLOR_0 = (85, 45, 255)
BALL_COLOR = (0, 0, 0)
# LINE_THICKNESS = 16

BALL_RADIUS = 10
ALPHA = 0.75
FREEZE_DURATION = 1

HOLD_DURATION = 50  # frames to hold last frame
LINE_ALPHA = 0.5  # line overlay transparency

# -----------------------------
# PART 1: TRAJECTORY GENERATION (to temp file)
# -----------------------------
def generate_trajectory_video_to_memory(video_path, stump_img_path, result, decision, review):
    (
        output_image_path,
        output_video_path,
        PITCH_FRAME,
        IMPACT_FRAME,
        HITTING_FRAME,
        FULL_TOSS_FLAG,
        seaming,
        PITCHING_RESULT,
        IMPACT_RESULT,
        HITTING_RESULT,
        DETECTED_BOXES,
        FINAL_TRAJECTORY_POINTS
    ) = result

    #  # ✅ Fix undefined variable issue
    pitching = PITCHING_RESULT
    impact = IMPACT_RESULT
    hitting = HITTING_RESULT
    LINE_THICKNESS = DETECTED_BOXES[0][0]//50  # Dynamic thickness based on video width
    print(f"📝 FINAL_TRAJECTORY_POINTS is : {FINAL_TRAJECTORY_POINTS}")
        # --- Load ball image ---
    ball_img = cv2.imread(os.path.join(IMAGES_DIR, "ball.png"), cv2.IMREAD_UNCHANGED)
    if ball_img is None:
        raise FileNotFoundError("⚠️ ball.png not found in IMAGES_DIR")

    # --- Proper scaling based on stump width ---
    # Compute scaling based on stump geometry
    stump_width = min(DETECTED_BOXES, key=lambda stump: stump[1])[2] -  min(DETECTED_BOXES, key=lambda stump: stump[1])[0]
    ball_target_width = stump_width * 0.45  # tune between 0.35–0.45
    scale = ball_target_width / ball_img.shape[1]

    ball_img = cv2.resize(ball_img, (0, 0), fx=scale, fy=scale)
    bh, bw = ball_img.shape[:2]
        

    
    def put_ball(frame, x, y, shadow_opacity=0.4):
        x, y = int(x), int(y)
        bh, bw = ball_img.shape[:2]

        x1, y1 = x - bw // 2, y - bh // 2
        x2, y2 = x1 + bw, y1 + bh

        # Skip if ball goes out of frame
        if x1 < 0 or y1 < 0 or x2 > frame.shape[1] or y2 > frame.shape[0]:
            return

        roi = frame[y1:y2, x1:x2]

        # ✅ Use alpha blending (handles transparent PNG correctly)
        if ball_img.shape[2] == 4:
            # Extract alpha channel
            alpha_ball = ball_img[:, :, 3] / 255.0
            alpha_frame = 1.0 - alpha_ball

            # -------------------------------
            # 🟤 Add soft shadow below the ball
            # -------------------------------
            shadow_offset = (4, 4)  # pixels (x, y)
            shadow_blur = 7
            # shadow_opacity = 0.4

            # Create shadow mask from alpha
            shadow_mask = (alpha_ball * 255).astype(np.uint8)
            shadow = cv2.cvtColor(shadow_mask, cv2.COLOR_GRAY2BGR)
            shadow = cv2.GaussianBlur(shadow, (shadow_blur, shadow_blur), 0)

            # Shift shadow
            M = np.float32([[1, 0, shadow_offset[0]], [0, 1, shadow_offset[1]]])
            shadow = cv2.warpAffine(shadow, M, (bw, bh))

            # Dark shadow color
            dark_shadow = np.zeros_like(shadow)
            dark_shadow[:] = (0, 0, 0)

            # Blend shadow with region of interest
            alpha_shadow = (shadow[:, :, 0] / 255.0) * shadow_opacity
            for c in range(3):
                roi[:, :, c] = (alpha_shadow * dark_shadow[:, :, c] + (1 - alpha_shadow) * roi[:, :, c])

            # -------------------------------
            # ⚪ Apply brightened and glowing ball
            # -------------------------------
            bright_ball = cv2.convertScaleAbs(ball_img[:, :, :3], alpha=1, beta=8)
            glow = cv2.GaussianBlur(bright_ball, (3, 3), 0)
            bright_ball = cv2.addWeighted(bright_ball, 1.0, glow, 0.2, 0)

            # Blend ball over frame
            for c in range(3):
                roi[:, :, c] = (alpha_ball * bright_ball[:, :, c] + alpha_frame * roi[:, :, c])
        else:
            # Non-transparent case
            bright_ball = cv2.convertScaleAbs(ball_img[:, :, :3], alpha=1.3, beta=25)
            roi[:] = bright_ball

        frame[y1:y2, x1:x2] = roi

   


    # Build JSON structure
    data = {
        "video": os.path.basename(output_video_path),
        "overlays": [
            {"category": "Pitching", "image_index": PITCHING_RESULT, "start_frame": PITCH_FRAME},
            {"category": "Impact",   "image_index": IMPACT_RESULT, "start_frame": IMPACT_FRAME},
            {"category": "Hitting",  "image_index": HITTING_RESULT, "start_frame": HITTING_FRAME},
            {"category": "Decision", "image_index": decision, "start_frame": 0},
            {"category": "PlayerReview",   "image_index": review, "start_frame": 0} 
        ]   
    }
    # Load JSON to extract frame info
    # with open(json_path, "r") as f:
    #     data = json.load(f)
    overlays = {item["category"]: item for item in data["overlays"]}
    pitching_frame = overlays["Pitching"]["start_frame"]
    impact_frame = overlays["Impact"]["start_frame"]
    print(f"📊 Frames → Pitching: {pitching_frame}, Impact: {impact_frame}")

    # Load CSV + Video
    # df = pd.read_csv(csv_path)
    df = FINAL_TRAJECTORY_POINTS
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"🎬 Input Video: {width}x{height}px @ {fps} FPS")

    # Load overlay image
    overlay_img = cv2.imread(stump_img_path)
    if overlay_img is None:
        raise FileNotFoundError("⚠️ Overlay image not found.")
    overlay_img = cv2.resize(overlay_img, (width, height))


    ###### Stump Line overlay Generation ######
    # box_a, box_b = DETECTED_BOXES
    box_a, box_b = max(DETECTED_BOXES, key=lambda stump: stump[1]),min(DETECTED_BOXES, key=lambda stump: stump[1])  # near and far stumps
    x1a, y1a, x2a, y2a = box_a
    x1b, y1b, x2b, y2b = box_b
    # FIXED: Ensure 'a' near (higher avg y), 'b' far (lower avg y)
    avg_y_a = (y1a + y2a) / 2.0
    avg_y_b = (y1b + y2b) / 2.0
    if avg_y_a > avg_y_b:
        # Swap for near/far
        x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b = x1b, y1b, x2b, y2b, x1a, y1a, x2a, y2a
    pts = np.array([[x2b, y2b], [x2a, y2a], [x1a, y2a], [x1b, y2b]], np.int32).reshape((-1, 1, 2))
    IN_LINE = [[x2b, y2b], [x2a, y2a], [x1a, y2a], [x1b, y2b]]
    h, w = overlay_img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    y_idx, x_idx = np.where(mask == 255)
    if len(y_idx) > 0:
        positions = np.column_stack((x_idx, y_idx)).astype(np.float32)
        # Near edge mid: bottom mid of near stumps
        near_mid = np.array([(x1a + x2a) / 2.0, y2a], dtype=np.float32)
        # Far edge mid: bottom mid of far stumps
        far_mid = np.array([(x1b + x2b) / 2.0, y2b], dtype=np.float32)
        V = far_mid - near_mid
        length = np.linalg.norm(V)
        if length > 0:
            V_unit = V / length
            dists = np.dot(positions - near_mid, V_unit)
            normalized = np.clip(dists / length, 0, 1)
            # FIXED: Gradient: full (1.0) at 0% to 0 at 25% (linear), 0 beyond
            varying_opacity = np.clip(1.0 - (normalized / 0.25), 0, 1)
            blend_factors = 0.75 * varying_opacity  # Base 0.75 scaled to fade
        else:
            blend_factors = np.full(len(y_idx), 0.75)
        # FIXED: Per-pixel blend yellow with varying factor
        annotated_float = overlay_img[y_idx[:, np.newaxis], x_idx[:, np.newaxis], :].astype(np.float32)
        yellow = np.array([0, 255, 255], dtype=np.float32)
        yellow_exp = yellow[np.newaxis, np.newaxis, :] * blend_factors[:, np.newaxis, np.newaxis]
        img_contrib = annotated_float * (1 - blend_factors[:, np.newaxis, np.newaxis])
        blended = img_contrib + yellow_exp
        blended = np.clip(blended, 0, 255).astype(np.uint8)
        # Set back to image
        overlay_img[y_idx[:, np.newaxis], x_idx[:, np.newaxis], :] = blended
    ###########################################


    print("🚀 Generating trajectory overlay video...")
    # Temporary file for trajectory output
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_path = temp_file.name
    temp_file.close()

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_path, fourcc, fps, (width, height))
    print(f"💾 Temporary trajectory video path: {temp_path}")
    # Extract trajectory points
    trajectory_points = []
    for _, row in df.iterrows():
        cx, cy, flag, fnum = float(row['cx']), float(row['cy']), int(row['predicted']), int(row['frame'])
        if cx <= 1 and cy <= 1:
            cx, cy = int(cx * width), int(cy * height)
        else:
            cx, cy = int(cx), int(cy)
        trajectory_points.append((fnum, cx, cy, flag))

    # Get pitching & impact coords
    pitch_row = df[df['frame'] == pitching_frame]
    impact_row = df[df['frame'] == impact_frame]
    
    if not pitch_row.empty and not impact_row.empty:
        px, py = float(pitch_row.iloc[0]['cx']), float(pitch_row.iloc[0]['cy'])
        ix, iy = float(impact_row.iloc[0]['cx']), float(impact_row.iloc[0]['cy'])
        if px <= 1 and py <= 1:
            px, py = int(px * width), int(py * height)
        if ix <= 1 and iy <= 1:
            ix, iy = int(ix * width), int(iy * height)
    else:
        px, py, ix, iy = 0, 0, 0, 0


    frame_index = 0
    freeze_done = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index < impact_frame or (frame_index == impact_frame and pitching != 2):
            row = df[df['frame'] == frame_index]
            if not row.empty:
                cx, cy = float(row.iloc[0]['cx']), float(row.iloc[0]['cy'])
                if cx <= 1 and cy <= 1:
                    cx, cy = int(cx * width), int(cy * height)
                else:
                    cx, cy = int(cx), int(cy)
                # 
                
            out.write(frame)

        # ✅ Freeze moment when ball reaches impact frame
        if frame_index == impact_frame - 1:
            freeze_frame = frame.copy()
            print("⏸️ Freezing frame at impact moment...")
            # Always show pitching point
            # cv2.circle(freeze_frame, (int(px), int(py)), 10, (0, 0, 255), -1)
            put_ball(freeze_frame, px, py)
            
            # Show impact point only if pitching is NOT outside leg
            if pitching != 2:
                put_ball(freeze_frame, ix, iy)
                # cv2.circle(freeze_frame, (int(ix), int(iy)), 10, (0, 0, 255), -1)

            # Blend stump overlay with freeze frame
            freeze_with_overlay = cv2.addWeighted(overlay_img, 0.7, freeze_frame, 0.3, 0)

            for _ in range(int(FREEZE_DURATION * fps)):
                safe_write(out, freeze_with_overlay)

            freeze_done = True
            break

        frame_index += 1


    # ✅ After freeze, draw only what's required (no duplicate dots)
    hold_last_frame = None
    if freeze_done:
        overlay = freeze_with_overlay.copy()
        
        if pitching == 2:
            # Pitching outside leg — no trajectory
            print("🏏 Pitching outside leg — showing only Pitching point.")
            out.write(overlay)

        elif impact == 1:
            # Impact outside — show both pitching + impact only (no trajectory)
            print("🏏 Impact outside — showing Pitching and Impact points only.")
            out.write(overlay)

        elif impact == 0:
            # Impact inline — full valid trajectory
            print("🎯 Valid impact — drawing full trajectory.")
            
            for i in range(1, len(trajectory_points)):
                fnum1, x1, y1, f1 = trajectory_points[i - 1]
                fnum2, x2, y2, f2 = trajectory_points[i]
                color = LINE_COLOR_0 if f2 == 0 else LINE_COLOR_1  # 🆕 Based on predicted flag (L1=0, L2=1)

                cv2.line(overlay, (x1, y1), (x2, y2), color, LINE_THICKNESS, cv2.LINE_AA)
                if f2 == 1:  # 🆕 Optional: Slight alpha boost only for L2 segments during animation
                    frame_out = cv2.addWeighted(overlay, LINE_ALPHA + 0.1, freeze_with_overlay, 1 - LINE_ALPHA - 0.1, 0)
                else:    
                    frame_out = cv2.addWeighted(overlay, LINE_ALPHA, freeze_with_overlay, 1 - LINE_ALPHA, 0)
                put_ball(frame_out, x2, y2, 0.0)
                # cv2.circle(frame_out, (x2, y2), BALL_RADIUS, BALL_COLOR, -1)
                # frame_out = cv2.GaussianBlur(frame_out, (5, 5), 0) ############# Optional blur for trajectory
                if fnum2 >= pitching_frame:
                    put_ball(frame_out, px, py)
                if fnum2 >= impact_frame:
                    put_ball(frame_out, ix, iy, 0.0)
                hold_last_frame = frame_out  # Temporary: will be overridden below for correct layering
                out.write(frame_out)
            
            # 🆕 NEW: Recreate final frame with reverse drawing order (L2 first/under, L1 last/on top)
            # This ensures L2 is always behind L1 in overlaps for the hold frames
            final_overlay = freeze_with_overlay.copy()
            # Get last point for final ball position
            last_fnum, last_x, last_y, last_flag = trajectory_points[-1]
            # Draw lines in reverse: start from end (L2 segments first), end at start (L1 on top)
            for i in range(len(trajectory_points) - 1, 0, -1):
                fnum1, x1, y1, f1 = trajectory_points[i - 1]
                fnum2, x2, y2, f2 = trajectory_points[i]
                color = LINE_COLOR_0 if f2 == 0 else LINE_COLOR_1  # 🆕 Same flag-based coloring
                cv2.line(final_overlay, (x1, y1), (x2, y2), color, LINE_THICKNESS, cv2.LINE_AA)
            # Blend once for final (use LINE_ALPHA for consistency with L1)
            final_frame_out = cv2.addWeighted(final_overlay, LINE_ALPHA, freeze_with_overlay, 1 - LINE_ALPHA, 0)
            # Add balls to final frame (pitching with shadow, impact/last without)
            if pitching_frame > 0:  # Assuming valid pitching point
                put_ball(final_frame_out, px, py)
            put_ball(final_frame_out, ix, iy, 0.0)
            put_ball(final_frame_out, last_x, last_y, 0.0)
            hold_last_frame = final_frame_out
            
                # out.write(frame_out)
    
        else:
            print("⚠️ Unknown condition — no trajectory drawn.")
    for i in range(HOLD_DURATION):
        safe_write(out, hold_last_frame)
    cap.release()
    out.release()
    print(f"✅ Trajectory overlay completed (in memory temp: {temp_path})")
    return temp_path,video_path



# -----------------------------
# PART 2: DRS LOGIC (MoviePy)
# -----------------------------
def process_drs_decision(result, input_video_path, og_video_path, decision, review, output_dir):
    (
        output_image_path,
        output_video_path,
        PITCH_FRAME,
        IMPACT_FRAME,
        HITTING_FRAME,
        FULL_TOSS_FLAG,
        seaming,
        PITCHING_RESULT,
        IMPACT_RESULT,
        HITTING_RESULT,
        DETECTED_BOXES,
        FINAL_TRAJECTORY_POINTS
    ) = result
    # print(result)
    # Build JSON structure
    data = {
        "video": os.path.basename(output_video_path),
        "overlays": [
            {"category": "Pitching", "image_index": PITCHING_RESULT, "start_frame": PITCH_FRAME},
            {"category": "Impact",   "image_index": IMPACT_RESULT, "start_frame": IMPACT_FRAME},
            {"category": "Hitting",  "image_index": HITTING_RESULT, "start_frame": HITTING_FRAME  + IMPACT_FRAME + int(FREEZE_DURATION * VideoFileClip(input_video_path).fps) },     # Re-adjusted for correct visuazlization
            {"category": "Decision", "image_index": decision, "start_frame": 0},
            {"category": "PlayerReview","image_index": review, "start_frame": 0} 
        ]   
    }
    # print(data)
    # with open(json_path, "r") as f:
    #     data = json.load(f)
    

    data["video"] = input_video_path
    video = VideoFileClip(input_video_path)
    fps = video.fps
    video_duration = round(video.duration, 2)
    clips = [video]

    def frame_to_time(frame):
        return round(frame / fps, 3)
    
    def clamp_time(t, duration, margin=0.1):
        return min(max(t, 0), duration - margin)
    

    overlays = {item["category"]: item for item in data["overlays"]}
    pitching = overlays["Pitching"]["image_index"]
    pitching_frame = overlays["Pitching"]["start_frame"]
    impact = overlays["Impact"]["image_index"]
    impact_frame = overlays["Impact"]["start_frame"]
    hitting = overlays["Hitting"]["image_index"]
    hitting_frame = overlays["Hitting"]["start_frame"]
    umpire = overlays["Decision"]["image_index"]
    player_review = overlays["PlayerReview"]["image_index"]

    # print(overlays)
    def decision(pitching, impact, hitting):
        if pitching == 2:
            return True
        if pitching in [0, 1]:
            if not impact:
                if not hitting:
                    return False
        return True

    def review_status(final_decision_bool, umpire_index):
        umpire_bool = True if umpire_index == 1 else False
        return "review retained.png" if final_decision_bool != umpire_bool else "review lost.png"

    DECISION_OFFSET_FRAMES = 2
    REVIEW_OFFSET_FRAMES = 2
    final_decision_bool = decision(pitching, impact, hitting)
    final_decision_img = "DRS decision not out.png" if final_decision_bool else "DRS decision out.png"
    review_result_img = review_status(final_decision_bool, umpire)




    # ------------------------------------------------------

    frame_w, frame_h = video.size
    # ref_w, ref_h = 700, 750  # baseline video

    # # Smaller base multiplier for gentler scaling
    # scale_factor = 0.035 * math.sqrt((frame_w * frame_h) / (ref_w * ref_h))

    # # Clamp values (prevent too tiny or too large overlays)
    # scale_factor = max(0.02, min(scale_factor, 0.15))

    # print(f"Video: {frame_w}x{frame_h} → scale_factor = {scale_factor:.4f}")

    # scale_factor = ((frame_w / max(frame_w, frame_h)) + (frame_h / max(frame_w, frame_h))) / 20.0


    scale_factor = (frame_w / 1920) * 0.10   # Good baseline for cricket broadcast
    scale_factor = max(0.05, min(scale_factor, 0.20))
    # box_a, box_b = DETECTED_BOXES  # near and far stumps
    # x1a, y1a, x2a, y2a = box_a
    # x1b, y1b, x2b, y2b = box_b
    # print("box_a", "box_b", box_a, box_b)

    box_a, box_b = max(DETECTED_BOXES, key=lambda stump: stump[1]),min(DETECTED_BOXES, key=lambda stump: stump[1])  # near and far stumps
    x1a, y1a, x2a, y2a = box_a
    x1b, y1b, x2b, y2b = box_b


    # Compute stump centers
    near_center_x = int((x1a + x2a) / 2)
    near_center_y = int((y1a + y2a) / 2)
    far_center_x  = int((x1b + x2b) / 2)
    far_center_y  = int((y1b + y2b) / 2)

    # Use near stump as reference for left-side overlays
    base_x = int(x1a - (x2a - x1a) * 2.0)   # a bit to the left of near stump group
    base_y = int(y2a - (y2a - y1a) * 0.5)   # vertically mid-to-low
    spacing = int((y2a - y1a) * 0.35)       # spacing relative to stump height
    left_shift = int((x2b - x1b))*2

    # Optional: dynamic horizontal offset (based on stump distance)
    x_offset_dynamic = int(abs(far_center_x - near_center_x) * 0.1)
 

    # ✅ Position map directly from detected stump geometry
    position_map = {
        "PlayerReview": (int(frame_w * 0.70), int(frame_h * 0.30)),
        "Decision":     (int(frame_w * 0.05), int(frame_h * 0.15)),
        "Pitching":     (int(frame_w * 0.05), int(frame_h * 0.60)),
        "Impact":       (int(frame_w * 0.05), int(frame_h * 0.45)),
        "Hitting":      (int(frame_w * 0.05), int(frame_h * 0.30)),
        "FinalDecision":(int(frame_w * 0.70), int(frame_h * 0.40)),
        "ReviewResult": (int(frame_w * 0.70), int(frame_h * 0.55)),
    }

    # def safe_image_clip(image_path, start, end_time, position, scale=0.1):
    #     if not os.path.exists(image_path):
    #         print(f"⚠️ Missing overlay: {image_path}")
    #         return None
    #     clip = ImageClip(image_path).set_start(start).set_end(end_time).set_pos(position)
    #     clip = clip.resize(scale)
    #     return clip

    def safe_image_clip(image_path, start, end_time, position, scale_factor):
        """Loads overlay image, scales it based on video resolution, and positions it."""
        if not os.path.exists(image_path):
            print(f"⚠️ Missing overlay: {image_path}")
            return None

        clip = ImageClip(image_path).set_start(start).set_end(end_time)

        # ---- AUTO SCALE based on video resolution ----
        # Ensures overlays are proportional to video size
        new_width = max(50, int(clip.w * scale_factor))   # Prevent too small icons
        clip = clip.resize(width=new_width)

        # ---- AUTO POSITION ----
        clip = clip.set_pos(position)

        return clip

    overlay_files = {
        "PlayerReview": ["batting review.png", "bowling review.png"],
        "Decision": ["original decision out.png", "original decision not-out.png"],
        "Pitching": ["pitching_outside_off.png", "Pitching-inline.png", "pitching_outside_leg.png"],
        "Impact": ["impact-inline.png", "impact_outside.png", "impact_umpirecall.png"],
        "Hitting": ["wicket hitting.png", "wicket missing.png", "wicket_umpirecall.png"],
        "final decision": ["DRS decision out.png", "DRS decision not out.png"],
        "review result": ["review lost.png", "review retained.png"]
    }

        # --- Sponsor Overlay ---
    if os.path.exists(SPONSOR_LOGO):
        sponsor_clip = (
            ImageClip(SPONSOR_LOGO)
            .set_start(0)
            .set_duration(video_duration)
            .set_pos(("right", "top"))
            .resize(scale_factor*2)
            .margin(right=30, top=30, opacity=0)
        )
        clips.append(sponsor_clip)
        print("🧢 Sponsor logo overlay added.")
    else:
        print(f"⚠️ Sponsor logo not found: {SPONSOR_LOGO}")


    def add_overlay(category, filename, start_time, scale):
        image_path = os.path.join(ASSETS_DIR, filename)
        clip = safe_image_clip(image_path, start=start_time, end_time=video_duration, position=position_map[category], scale_factor=scale)
        if clip:
            clips.append(clip)
    

    # Add overlays
    # print(result)

    add_overlay("PlayerReview", overlay_files["PlayerReview"][player_review],frame_to_time(overlays["PlayerReview"]["start_frame"]), scale_factor)
    add_overlay("Decision", overlay_files["Decision"][umpire],frame_to_time(overlays["Decision"]["start_frame"]), scale_factor)

    if FULL_TOSS_FLAG is True:
        print("🏏 Full toss detected — skipping Pitching overlay.")
        add_overlay("Impact", overlay_files["Impact"][impact], clamp_time(frame_to_time(impact_frame),video_duration), scale_factor)
        add_overlay("Hitting", overlay_files["Hitting"][hitting], clamp_time(frame_to_time(hitting_frame),video_duration), scale_factor)
        add_overlay("FinalDecision", final_decision_img,clamp_time(frame_to_time(hitting_frame + DECISION_OFFSET_FRAMES),video_duration), scale_factor)
        add_overlay("ReviewResult", review_result_img, clamp_time(frame_to_time(hitting_frame + REVIEW_OFFSET_FRAMES),video_duration), scale_factor)

    else:
        add_overlay("Pitching", overlay_files["Pitching"][pitching],frame_to_time(pitching_frame), scale_factor)
        if pitching != 2:
            if impact == 0:
                # add_overlay("Impact", overlay_files["Impact"][impact],frame_to_time(impact_frame), scale_factor)
                 # add_overlay("Hitting", overlay_files["Hitting"][hitting], frame_to_time(hitting_frame),scale_factor)
                add_overlay("Impact", overlay_files["Impact"][impact], clamp_time(frame_to_time(impact_frame), video_duration), scale_factor)
                add_overlay("Hitting", overlay_files["Hitting"][hitting], clamp_time(frame_to_time(hitting_frame), video_duration), scale_factor)
            elif impact == 1:
                # add_overlay("Impact", overlay_files["Impact"][impact], frame_to_time(impact_frame), scale_factor)
                add_overlay("Impact", overlay_files["Impact"][impact], clamp_time(frame_to_time(impact_frame), video_duration), scale_factor)
        elif pitching == 2:
            print("🏏 No valid pitch — skipping Impact and Hitting overlays.")     
        # add_overlay("FinalDecision", final_decision_img, frame_to_time(hitting_frame + DECISION_OFFSET_FRAMES), scale_factor)
        #add_overlay("ReviewResult", review_result_img, frame_to_time(hitting_frame + REVIEW_OFFSET_FRAMES), scale_factor)
        add_overlay("FinalDecision", final_decision_img, clamp_time(frame_to_time(hitting_frame + DECISION_OFFSET_FRAMES), video_duration), scale_factor)
        add_overlay("ReviewResult", review_result_img, clamp_time(frame_to_time(hitting_frame + REVIEW_OFFSET_FRAMES), video_duration), scale_factor)

    # Final render
    final = CompositeVideoClip([clip for clip in clips if clip])
    slow_clip = final.fx(vfx.speedx, factor=0.5)
    # filename = os.path.basename(og_video_path)
    # output_path = os.path.join(OUTPUT_DIR, "final_" + filename)

    # slow_clip.write_videofile(output_path, codec="libx264", audio_codec="aac", fps=10)


    # print(f"✅ Final DRS video created → {output_path}")
    # return output_path
    

    # Use value from .env OR fallback

    # read model version directly and fallback to "unknown"
    # model_version = os.getenv("MODEL_VERSION", "unknown")

    # Extract base filename (e.g., 002.mp4)
    filename = os.path.basename(og_video_path)
    final_name = f"final_{filename}"
    

    # # Create timestamp WITHOUT YEAR → DD-MM_HH-MM-SS
    # timestamp = datetime.now().strftime("%d-%m_%H-%M-%S")



    #     # Create subfolder name
    # folder_name = f"{model_version}_{timestamp}"

    # # Full output folder path → utils/data/<model_version>_<timestamp>/
    # output_dir = os.path.join(OUTPUT_DIR, folder_name)

    #     # Create folder safely
    # os.makedirs(output_dir, exist_ok=True)


    # # Build final name
    # final_name = f"{model_version}_{timestamp}_final_{filename}"

    # Full output video path
    output_path = os.path.join(output_dir, final_name)
    # output_path = os.path.join(output_dir, final_name)
    # Render output video
    slow_clip.write_videofile(output_path, codec="libx264", audio_codec="aac", fps=10)

    print(f"✅ Final DRS video created → {output_path}")
    return output_path
