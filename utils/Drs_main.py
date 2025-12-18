import os
import math
import cv2
import tempfile
import pandas as pd
import numpy as np
from moviepy.editor import VideoFileClip, ImageClip, CompositeVideoClip, vfx
from datetime import datetime
from dotenv import load_dotenv
from scipy.signal import savgol_filter

# ----------------------------
# CONFIGURATION
# ----------------------------

def safe_write(out, frame):
    if frame is None:
        return
    if len(frame.shape) == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    out.write(frame)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

# load_dotenv()
# MODEL_VERSION = os.getenv("MODEL_VERSION", "yolo")

# OUTPUT_DIR = os.path.join(ROOT_DIR, "output")

# from datetime import datetime
# timestamp = datetime.now().strftime("%d-%m_%H-%M-%S")
# folder_name = f"{MODEL_VERSION}_{timestamp}"
# output_dir = os.path.join(OUTPUT_DIR, folder_name)
# os.makedirs(output_dir, exist_ok=True)
IMAGES_DIR = os.path.join(ROOT_DIR, "images")
ASSETS_DIR = os.path.join(ROOT_DIR, "images")
SPONSOR_LOGO = os.path.join(ASSETS_DIR, "sponsor.png")

LINE_COLOR_0 = (85, 45, 255)
LINE_COLOR_1 = (85, 45, 0)

FREEZE_DURATION = 1
HOLD_DURATION = 50

# ----------------------------
# TRAJECTORY HELPERS
# ----------------------------

def smooth_trajectory(points, window=9, poly=3):
    if len(points) < window:
        return points
    if window % 2 == 0:
        window += 1
    xs = savgol_filter([p[1] for p in points], window, poly)
    ys = savgol_filter([p[2] for p in points], window, poly)
    return [(p[0], int(xs[i]), int(ys[i]), p[3]) for i, p in enumerate(points)]

def densify_trajectory(points, factor=4):
    dense = []
    for i in range(len(points) - 1):
        f1, x1, y1, fl1 = points[i]
        f2, x2, y2, fl2 = points[i + 1]
        for t in np.linspace(0, 1, factor, endpoint=False):
            dense.append((f1,
                          int(x1 * (1 - t) + x2 * t),
                          int(y1 * (1 - t) + y2 * t),
                          fl2))
    dense.append(points[-1])
    return dense

def lerp_color(c1, c2, t):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))
#Stump overlay application
def apply_inline_stump_plane(overlay_img, detected_boxes):
    # Expect exactly 2 stump boxes
    box_a, box_b = detected_boxes
    x1a, y1a, x2a, y2a = box_a
    x1b, y1b, x2b, y2b = box_b

    # Ensure near (a) and far (b) ordering using Y
    avg_y_a = (y1a + y2a) / 2.0
    avg_y_b = (y1b + y2b) / 2.0
    if avg_y_a > avg_y_b:
        x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b = x1b, y1b, x2b, y2b, x1a, y1a, x2a, y2a

    pts = np.array([
        [x2b, y2b],
        [x2a, y2a],
        [x1a, y2a],
        [x1b, y2b]
    ], np.int32).reshape((-1, 1, 2))

    h, w = overlay_img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    y_idx, x_idx = np.where(mask == 255)
    if len(y_idx) == 0:
        return overlay_img

    positions = np.column_stack((x_idx, y_idx)).astype(np.float32)

    near_mid = np.array([(x1a + x2a) / 2.0, y2a], dtype=np.float32)
    far_mid  = np.array([(x1b + x2b) / 2.0, y2b], dtype=np.float32)

    V = far_mid - near_mid
    length = np.linalg.norm(V)
    if length == 0:
        return overlay_img

    V_unit = V / length
    dists = np.dot(positions - near_mid, V_unit)
    normalized = np.clip(dists / length, 0, 1)

    varying_opacity = np.clip(1.0 - (normalized / 0.25), 0, 1)
    blend_factors = 0.75 * varying_opacity

    base_pixels = overlay_img[y_idx, x_idx].astype(np.float32)
    yellow = np.array([0, 255, 255], dtype=np.float32)

    blended = base_pixels * (1 - blend_factors[:, None]) + yellow * blend_factors[:, None]
    overlay_img[y_idx, x_idx] = np.clip(blended, 0, 255).astype(np.uint8)

    return overlay_img

# ----------------------------
# PART 1: TRAJECTORY VIDEO
# ----------------------------

def generate_trajectory_video_to_memory(video_path, stump_img_path, result, decision, review):
    (
        _, _, PITCH_FRAME, IMPACT_FRAME, _, _,
        _, PITCHING_RESULT, IMPACT_RESULT, _,
        DETECTED_BOXES, FINAL_TRAJECTORY_POINTS
    ) = result
    
    NO_TRAJECTORY = (PITCHING_RESULT == 2 or IMPACT_RESULT == 1)

    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    out = cv2.VideoWriter(
        temp_file.name,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    # Load stump overlay
    stump_overlay = cv2.imread(stump_img_path)
    stump_overlay = cv2.resize(stump_overlay, (width, height))
    stump_overlay = apply_inline_stump_plane(stump_overlay, DETECTED_BOXES)

    # Load ball
    ball_img = cv2.imread(os.path.join(IMAGES_DIR, "ball.png"), cv2.IMREAD_UNCHANGED)
    stump_width = abs(DETECTED_BOXES[0][2] - DETECTED_BOXES[0][0])
    scale = (stump_width * 0.45) / ball_img.shape[1]
    ball_img = cv2.resize(ball_img, (0, 0), fx=scale, fy=scale)

    def put_ball(frame, x, y):
        bh, bw = ball_img.shape[:2]
        x, y = int(x), int(y)
        x1, y1 = x - bw // 2, y - bh // 2
        x2, y2 = x1 + bw, y1 + bh
        if x1 < 0 or y1 < 0 or x2 > frame.shape[1] or y2 > frame.shape[0]:
            return
        roi = frame[y1:y2, x1:x2]
        alpha = ball_img[:, :, 3] / 255.0
        for c in range(3):
            roi[:, :, c] = alpha * ball_img[:, :, c] + (1 - alpha) * roi[:, :, c]
        frame[y1:y2, x1:x2] = roi

    # Build trajectory
    df = FINAL_TRAJECTORY_POINTS
    trajectory = []
    for _, row in df.iterrows():
        cx, cy = float(row["cx"]), float(row["cy"])
        if cx <= 1 and cy <= 1:
            cx, cy = int(cx * width), int(cy * height)
        trajectory.append((int(row["frame"]), cx, cy, int(row["predicted"])))

    trajectory = densify_trajectory(smooth_trajectory(trajectory))

    pitch = df[df["frame"] == PITCH_FRAME].iloc[0]
    impact = df[df["frame"] == IMPACT_FRAME].iloc[0]
    px, py = int(pitch["cx"] * width), int(pitch["cy"] * height)
    ix, iy = int(impact["cx"] * width), int(impact["cy"] * height)

    # Read until freeze
    frame_idx = 0
    freeze_frame = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
        if frame_idx == IMPACT_FRAME - 1:
            freeze_frame = frame.copy()
            break
        frame_idx += 1

    # ✅ STUMP BLENDED ONCE
    freeze_frame = cv2.addWeighted(stump_overlay, 0.7, freeze_frame, 0.3, 0)
    BASE_FRAME = freeze_frame.copy()

    put_ball(BASE_FRAME, px, py)
    put_ball(BASE_FRAME, ix, iy)

    for _ in range(int(FREEZE_DURATION * fps)):
        safe_write(out, BASE_FRAME)

    # Draw trajectory
    # ----------------------------
# Draw trajectory (DRS RULE APPLIED)
# ----------------------------
    canvas = BASE_FRAME.copy()
    LINE_THICKNESS = max(6, width // 80)

    if NO_TRAJECTORY:
        print("🚫 Pitching outside leg AND impact outside — NO TRAJECTORY DRAWN")

        # Hold freeze frame only
        for _ in range(HOLD_DURATION):
            out.write(canvas)

    else:
        TRAJECTORY_DRAW_TIME = 0.6  # seconds
        draw_frames = max(1, int(fps * TRAJECTORY_DRAW_TIME))
        segments_per_frame = math.ceil(len(trajectory) / draw_frames)

        i = 1
        while i < len(trajectory):
            for _ in range(segments_per_frame):
                if i >= len(trajectory):
                    break

                _, x1, y1, _ = trajectory[i - 1]
                _, x2, y2, flag = trajectory[i]

                t = i / (len(trajectory) - 1)
                color = lerp_color(
                    (200, 220, 255),
                    LINE_COLOR_0 if flag == 0 else LINE_COLOR_1,
                    t
                )
                thickness = int(LINE_THICKNESS * (1.6 - 0.9 * t))

                cv2.line(canvas, (x1, y1), (x2, y2),
                        color, thickness, cv2.LINE_AA)
                i += 1

            frame_out = canvas.copy()
            put_ball(frame_out, x2, y2)
            put_ball(frame_out, px, py)
            put_ball(frame_out, ix, iy)
            out.write(frame_out)

        for _ in range(HOLD_DURATION):
            out.write(canvas)

    cap.release()
    out.release()
    return temp_file.name, video_path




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
    scale_factor = (frame_w / 1920) * 0.10   # Good baseline for cricket broadcast
    scale_factor = max(0.05, min(scale_factor, 0.20))
 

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


    # Extract base filename (e.g., 002.mp4)
    filename = os.path.basename(og_video_path)
    final_name = f"final_{filename}"
    

    # Full output video path
    output_path = os.path.join(output_dir, final_name)
    # output_path = os.path.join(output_dir, final_name)
    # Render output video
    slow_clip.write_videofile(output_path, codec="libx264", audio_codec="aac", fps=10)

    print(f"✅ Final DRS video created → {output_path}")
    return output_path
