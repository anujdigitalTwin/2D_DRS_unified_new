import os
import math
import cv2
import json
import tempfile
import pandas as pd
import numpy as np
from moviepy.editor import VideoFileClip, ImageClip, CompositeVideoClip, vfx
import logging
import traceback

logging.basicConfig(
    level=logging.INFO, # Set the minimum level to log (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),  # Output logs to the console (stderr by default)
        # logging.FileHandler("app.log") # Uncomment to also log to a file
    ]
)

# Get a logger for the current module
logger = logging.getLogger(__name__)

def handle_exception_and_logging(func):
    def wrapper(*args, **kwargs):
        try:
            res = func(*args, **kwargs)
            logger.info(f"Function {func.__name__} executed successfully.")
            return res
        except Exception as e:
            logger.error(f"Error in function {func.__name__}: {str(e)}")
            traceback_str = ''.join(traceback.format_tb(e.__traceback__))
            logger.error(f"Traceback:\n{traceback_str}")
            raise
    return wrapper
# -----------------------------
# CONFIGURATION
# -----------------------------

import os
def safe_write(out, frame):
    """Ensure frame is 3-channel before writing to video."""
    if frame is None:
        return
    if len(frame.shape) == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    out.write(frame)

def lerp_color(c1, c2, t):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))

# --- Base directory (your project root)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

OUTPUT_DIR = os.path.join(ROOT_DIR, "output")
INPUT_DIR = os.path.join(ROOT_DIR, "input")

IMAGES_DIR = os.path.join(ROOT_DIR, "images")
ASSETS_DIR = IMAGES_DIR
SPONSOR_LOGO = os.path.join(ASSETS_DIR, "sponsor.png")

LINE_COLOR_1 = (185, 45, 0) # blue line 
LINE_COLOR_0 = (0, 0, 185) # red line
BALL_COLOR = (0, 0, 0)
# LINE_THICKNESS = 16

BALL_RADIUS = 10
ALPHA = 0.75
FREEZE_DURATION = 1

HOLD_DURATION = 50  # frames to hold last frame
LINE_ALPHA = 1  # line overlay transparency

# -----------------------------
# PART 1: TRAJECTORY GENERATION (to temp file)
# -----------------------------
@handle_exception_and_logging
def generate_trajectory_video_to_memory(video_path, stump_img_path, result, decision):#,review):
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

    FULL_TOSS_FLAG = FULL_TOSS_FLAG or PITCHING_RESULT == -1

    pitching = PITCHING_RESULT
    impact = IMPACT_RESULT

    # -------------------------------
    # Load video
    # -------------------------------
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # -------------------------------
    # Load ball image
    # -------------------------------
    ball_img = cv2.imread(os.path.join(IMAGES_DIR, "ball.png"), cv2.IMREAD_UNCHANGED)
    if ball_img is None:
        raise FileNotFoundError("⚠️ ball.png not found")

    stump_width = min(DETECTED_BOXES, key=lambda s: s[1])[2] - min(DETECTED_BOXES, key=lambda s: s[1])[0]
    scale = (stump_width * 0.45) / ball_img.shape[1]
    ball_img = cv2.resize(ball_img, (0, 0), fx=scale, fy=scale)
    bh, bw = ball_img.shape[:2]
    BASE_LINE_THICKNESS = int(bw * 0.35)

    # -------------------------------
    # Ball drawing helper
    # -------------------------------
    def put_ball(frame, x, y):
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

    # -------------------------------
    # Load trajectory dataframe
    # -------------------------------
    df = FINAL_TRAJECTORY_POINTS

    trajectory_points = []
    for _, row in df.iterrows():
        fnum = int(row["frame"])
        cx, cy = float(row["cx"]), float(row["cy"])
        flag = int(row["predicted"])

        if cx <= 1 and cy <= 1:
            cx, cy = int(cx * width), int(cy * height)

        trajectory_points.append((fnum, cx, cy, flag))

    # -------------------------------
    # Split trajectory by frames
    # -------------------------------
    pitching_frame = PITCH_FRAME
    impact_frame = IMPACT_FRAME

    trajectory_pre_pitch = [p for p in trajectory_points if pitching_frame and p[0] <= pitching_frame]
    trajectory_till_impact = [p for p in trajectory_points if  impact_frame and p[0] <= impact_frame]

    px, py = trajectory_pre_pitch[-1][1:3] if trajectory_pre_pitch else (0, 0)
    ix, iy = trajectory_till_impact[-1][1:3] if trajectory_till_impact else (0, 0)

    # -------------------------------
    # Load stump overlay image
    # -------------------------------
    overlay_img = cv2.imread(stump_img_path)
    if overlay_img is None:
        raise FileNotFoundError("⚠️ Overlay image not found")
    overlay_img = cv2.resize(overlay_img, (width, height))

    # =====================================================
    # STUMP LINE OVERLAY GENERATION (INTEGRATED)
    # =====================================================
    box_a = max(DETECTED_BOXES, key=lambda stump: stump[1])
    box_b = min(DETECTED_BOXES, key=lambda stump: stump[1])

    x1a, y1a, x2a, y2a = box_a
    x1b, y1b, x2b, y2b = box_b

    avg_y_a = (y1a + y2a) / 2.0
    avg_y_b = (y1b + y2b) / 2.0
    if avg_y_a > avg_y_b:
        x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b = (
            x1b, y1b, x2b, y2b,
            x1a, y1a, x2a, y2a
        )

    pts = np.array(
        [[x2b, y2b], [x2a, y2a], [x1a, y2a], [x1b, y2b]],
        np.int32
    ).reshape((-1, 1, 2))

    h, w = overlay_img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    y_idx, x_idx = np.where(mask == 255)

    if len(y_idx) > 0:
        positions = np.column_stack((x_idx, y_idx)).astype(np.float32)

        near_mid = np.array([(x1a + x2a) / 2.0, y2a], dtype=np.float32)
        far_mid = np.array([(x1b + x2b) / 2.0, y2b], dtype=np.float32)

        V = far_mid - near_mid
        length = np.linalg.norm(V)

        if length > 0:
            V_unit = V / length
            dists = np.dot(positions - near_mid, V_unit)
            normalized = np.clip(dists / length, 0, 1)
            varying_opacity = np.clip(1.0 - (normalized / 0.5), 0, 1)
            blend_factors = 0.75 * varying_opacity
        else:
            blend_factors = np.full(len(y_idx), 0.75)

        annotated = overlay_img[y_idx, x_idx].astype(np.float32)
        yellow = np.array([150, 150, 150], dtype=np.float32)

        blended = annotated * (1 - blend_factors[:, None]) + yellow * blend_factors[:, None]
        overlay_img[y_idx, x_idx] = np.clip(blended, 0, 255).astype(np.uint8)
    # =====================================================

    # -------------------------------
    # Video writer
    # -------------------------------
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    out = cv2.VideoWriter(
        temp_file.name,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    # -------------------------------
    # Freeze at impact frame
    # -------------------------------
    frame_index = 0
    freeze_frame = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index == impact_frame:
            freeze_frame = frame.copy()
            put_ball(freeze_frame, px, py)

            if pitching != 2:
                put_ball(freeze_frame, ix, iy)

            freeze_frame = cv2.addWeighted(overlay_img, 0.7, freeze_frame, 0.3, 0)

            for _ in range(int(FREEZE_DURATION * fps)):
                out.write(freeze_frame)
            break

        out.write(frame)
        frame_index += 1

    if freeze_frame is None:
        cap.release()
        out.release()
        return None, video_path

    # -------------------------------
    # Select active trajectory
    # -------------------------------
    if pitching == 2:
        active_trajectory = trajectory_pre_pitch
    elif pitching != 2 and impact == 1:
        active_trajectory = trajectory_till_impact
    elif pitching != 2 and impact == 2  and decision == 1:
        active_trajectory = trajectory_till_impact
    else:
        active_trajectory = trajectory_points

    # -------------------------------
    # Draw trajectory
    # -------------------------------
    overlay = freeze_frame.copy()
    hold_last_frame = overlay.copy()

    if len(active_trajectory) >= 2:
        for i in range(1, len(active_trajectory)):
            _, x1, y1, _ = active_trajectory[i - 1]
            fnum2, x2, y2, flag = active_trajectory[i]

            x1, y1 = int(x1), int(y1)
            x2, y2 = int(x2), int(y2)

            t = min(1.0, i / len(active_trajectory))
            color = lerp_color(
                (200, 220, 255),
                LINE_COLOR_0 if flag == 0 else LINE_COLOR_1,
                t
            )

            thickness = max(2, int(BASE_LINE_THICKNESS*1.5))# * (0.6 + 0.9 * t)))

            cv2.line(overlay, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

            frame_out = cv2.addWeighted(
                overlay, LINE_ALPHA,
                freeze_frame, 1 - LINE_ALPHA,
                0
            )

            put_ball(frame_out, x2, y2)
            if pitching_frame and fnum2 >= pitching_frame:
                put_ball(frame_out, px, py)
            if impact_frame and fnum2 >= impact_frame:
                put_ball(frame_out, ix, iy)

            hold_last_frame = frame_out
            out.write(frame_out)

    # -------------------------------
    # Hold final frame
    # -------------------------------
    for _ in range(HOLD_DURATION):
        out.write(hold_last_frame)

    cap.release()
    out.release()

    print(f"✅ Trajectory overlay completed → {temp_file.name}")
    return temp_file.name, video_path

# -----------------------------
# PART 2: DRS LOGIC (MoviePy)
# -----------------------------
@handle_exception_and_logging
def process_drs_decision(result, input_video_path, og_video_path, decision, output_dir):#,review):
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
            
            # {"category": "PlayerReview","image_index": review, "start_frame": 0} # Adjust as needed
        ]   
    }
    # print(data)
    # with open(json_path, "r") as f:
    #     data = json.load(f)
    FULL_TOSS_FLAG = FULL_TOSS_FLAG or PITCHING_RESULT == -1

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
    
    # player_review = overlays["PlayerReview"]["image_index"] # Uncomment if using PlayerReview

    # print(overlays)
    # def decision(pitching, impact, hitting, FULL_TOSS_FLAG=False):
    #     if not FULL_TOSS_FLAG:
    #         if pitching == 2:        # outside leg
    #             return True         # NOT OUT
    #     if pitching in [0, 1]:
    #         if not impact:
    #             if not hitting:
    #                 return False
    #     return True
    def decision(pitching, impact, hitting, FULL_TOSS_FLAG=False):

        # ------------------------------------------------
        # FULL TOSS CASE
        # ------------------------------------------------
        if FULL_TOSS_FLAG:

            # Umpire's call
            if impact == 2:
                return None

            # Impact inline
            if impact == 0:

                # Hitting umpire's call
                if hitting == 2:
                    return None   # OUT
                
                # Ball hitting wickets
                if hitting == 0:
                    return False   # OUT

            return True   # NOT OUT


        # ------------------------------------------------
        # NORMAL BALL
        # ------------------------------------------------

        # Outside leg
        if pitching == 2:
            return True   # NOT OUT

        # Valid pitching
        if pitching in [0, 1]:

            # Umpire's call
            if impact == 2:
                return None

            # Impact inline
            if impact == 0:

                
                # Hitting umpire's call
                if hitting == 2:
                    return None  
                
                # Ball hitting wickets
                if hitting == 0:
                    return False   # OUT
                
        return True   # NOT OUT
    

    def review_status(final_decision_bool, umpire_index, impact, hitting):

        umpire_bool = True if umpire_index == 1 else False

        # ✅ Umpire's call → review retained
        if impact == 2 or hitting == 2:
            print("Umpire's call → review retained regardless of final decision.")
            return ["review retained.png", False]

        print(
            f"Umpire call: {'NOT OUT' if umpire_bool else 'OUT'} | "
            f"Final decision: {'NOT OUT' if final_decision_bool else 'OUT'}"
        )

        # Decision overturned
        if final_decision_bool != umpire_bool:
            return ["review retained.png", False]

        # Umpire decision stands
        return ["review lost.png", True]



    # ---------------------------------------------------
    # OFFSETS
    # ---------------------------------------------------

    DECISION_OFFSET_FRAMES = 2
    REVIEW_OFFSET_FRAMES = 2
    Hitting_OFFSET_frame = 2



    # ---------------------------------------------------
    # STEP 1: FINAL DECISION LOGIC
    # ---------------------------------------------------

    if impact == 2 or hitting == 2:

        # Umpire call → decision sticks with umpire
        final_decision_bool = (umpire == 1)

    else:

        final_decision_bool = decision(
            pitching,
            impact,
            hitting,
            FULL_TOSS_FLAG
        )



    # ---------------------------------------------------
    # STEP 2: DECISION IMAGE
    # ---------------------------------------------------

    final_decision_img = (
        "DRS decision not out.png"
        if final_decision_bool
        else
        "DRS decision out.png"
    )



    # ---------------------------------------------------
    # STEP 3: REVIEW RESULT
    # ---------------------------------------------------

    review_result_img, review_lapse_flag = review_status(
        final_decision_bool,
        umpire,
        impact,
        hitting
    )



    # ---------------------------------------------------
    # DEBUG PRINTS
    # ---------------------------------------------------

    print("Pitching:", pitching)
    print("Impact:", impact)
    print("Hitting:", hitting)
    print("Full Toss:", FULL_TOSS_FLAG)

    print("Final decision:", final_decision_bool)
    print("Decision image:", final_decision_img)
    print("Review image:", review_result_img)
    print("Review lapse flag:", review_lapse_flag)



    # def review_status(final_decision_bool, umpire_index, impact):
    #     umpire_bool = True if umpire_index == 1 else False
    #     # ✅ Check FIRST
    #     if impact == 2:
    #         print("Umpire's call on impact → review retained regardless of final decision.")
    #         return ["review retained.png", False]
    #     print(f"Umpire call: {'NOT OUT' if umpire_bool else 'OUT'} | Final decision: {'NOT OUT' if final_decision_bool else 'OUT'}")
    #     return ["review retained.png",False] if final_decision_bool != umpire_bool else ["review lost.png",True]

    # DECISION_OFFSET_FRAMES = 2
    # REVIEW_OFFSET_FRAMES = 2
    # Hitting_OFFSET_frame = 2

    # # final_decision_bool = decision(pitching, impact, hitting)
    # # final_decision_img = "DRS decision not out.png" if final_decision_bool else "DRS decision out.png"
    # # review_result_img, review_lapse_flag = review_status(final_decision_bool, umpire, impact)

    # # ✅ Step 1: Final decision logic
    # if impact == 2:
    #     # Umpire call → decision sticks with umpire
    #     final_decision_bool = (umpire == 1)   # 1 = NOT OUT, 0 = OUT
    # else:
    #     final_decision_bool = decision(pitching, impact, hitting, FULL_TOSS_FLAG)


    # # ✅ Step 2: Decision image
    # final_decision_img = "DRS decision not out.png" if final_decision_bool else "DRS decision out.png"


    # # ✅ Step 3: Review result
    # review_result_img, review_lapse_flag = review_status(final_decision_bool, umpire, impact)



    # print("Review lapse flag:", review_lapse_flag)
    # ------------------------------------------------------

    frame_w, frame_h = video.size
    scale_factor = (frame_w / 1920) * 0.10   # Good baseline for cricket broadcast
    scale_factor = max(0.05, min(scale_factor, 0.20))



    # ✅ Position map directly from detected stump geometry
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

    def safe_image_clip(image_path, start, end_time, position, scale=0.1):
        if not os.path.exists(image_path):
            print(f"⚠️ Missing overlay: {image_path}")
            return None
        clip = ImageClip(image_path).set_start(start).set_end(end_time).set_pos(position)
        clip = clip.resize(scale)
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


    def reviewer_from_umpire(umpire):
        """
        0 → batting review
        1 → bowling review
        """
        return 0 if umpire == 0 else 1

    # Automatically decide who reviews (NO OBS DEPENDENCY)
    player_review = reviewer_from_umpire(umpire)

##################################################################

    # if player_review != expected_review:
    #     print(
    #         f"⚠️ REVIEW MISMATCH | "
    #         f"Umpire={'OUT' if umpire == 0 else 'NOT OUT'}, "
    #         f"Expected={'BATSMAN' if expected_review == 0 else 'BOWLER'}, "
    #         # f"OBS={'BATSMAN' if player_review == 0 else 'BOWLER'}"
    # )

####################################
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
        clip = safe_image_clip(image_path, start=start_time, end_time=video_duration, position=position_map[category], scale=scale)
        if clip:
            clips.append(clip)
    

    # Add overlays
    # print(result)

    # add_overlay("PlayerReview", overlay_files["PlayerReview"][player_review],frame_to_time(overlays["PlayerReview"]["start_frame"]), scale_factor)




    add_overlay("PlayerReview", overlay_files["PlayerReview"][player_review], start_time=0,scale=scale_factor)

    add_overlay("Decision", overlay_files["Decision"][umpire],frame_to_time(overlays["Decision"]["start_frame"]), scale_factor)

    if FULL_TOSS_FLAG is True:
        print(":cricket_bat_and_ball: Full toss detected — skipping Pitching overlay.")
        if impact == 0:
            add_overlay("Impact", overlay_files["Impact"][impact], clamp_time(frame_to_time(impact_frame), video_duration), scale_factor)
            add_overlay("Hitting", overlay_files["Hitting"][hitting], clamp_time(frame_to_time(hitting_frame), video_duration), scale_factor)
            add_overlay("FinalDecision", final_decision_img, clamp_time(frame_to_time(hitting_frame + DECISION_OFFSET_FRAMES), video_duration), scale_factor)
            add_overlay("ReviewResult", review_result_img, clamp_time(frame_to_time(hitting_frame + REVIEW_OFFSET_FRAMES), video_duration), scale_factor)

        elif impact == 1:
            add_overlay("Impact", overlay_files["Impact"][impact], clamp_time(frame_to_time(impact_frame), video_duration), scale_factor)
            add_overlay("FinalDecision", final_decision_img, clamp_time(frame_to_time(hitting_frame + DECISION_OFFSET_FRAMES), video_duration), scale_factor)
            add_overlay("ReviewResult", review_result_img, clamp_time(frame_to_time(hitting_frame + REVIEW_OFFSET_FRAMES), video_duration), scale_factor)

        ################################################# umpire's call scenario for impact
        elif impact == 2:
            add_overlay("Impact", overlay_files["Impact"][impact], clamp_time(frame_to_time(impact_frame), video_duration), scale_factor)
            if umpire == 0:
                add_overlay("Hitting", overlay_files["Hitting"][hitting], clamp_time(frame_to_time(hitting_frame), video_duration), scale_factor)
                add_overlay("FinalDecision", final_decision_img, clamp_time(frame_to_time(hitting_frame + DECISION_OFFSET_FRAMES), video_duration), scale_factor)
                add_overlay("ReviewResult", review_result_img, clamp_time(frame_to_time(hitting_frame + REVIEW_OFFSET_FRAMES), video_duration), scale_factor)

            if umpire == 1:

                add_overlay("ReviewResult", review_result_img, clamp_time(frame_to_time(hitting_frame + REVIEW_OFFSET_FRAMES), video_duration), scale_factor)

    else:
        add_overlay("Pitching", overlay_files["Pitching"][pitching],frame_to_time(pitching_frame), scale_factor)
        if pitching != 2:
            if impact == 0:
                # add_overlay("Impact", overlay_files["Impact"][impact],frame_to_time(impact_frame), scale_factor)
                # add_overlay("Hitting", overlay_files["Hitting"][hitting], frame_to_time(hitting_frame),scale_factor)
                add_overlay("Impact", overlay_files["Impact"][impact], clamp_time(frame_to_time(impact_frame), video_duration), scale_factor)
                add_overlay("Hitting", overlay_files["Hitting"][hitting], clamp_time(frame_to_time(hitting_frame), video_duration), scale_factor)
                add_overlay("FinalDecision", final_decision_img, clamp_time(frame_to_time(hitting_frame + DECISION_OFFSET_FRAMES), video_duration), scale_factor)
                add_overlay("ReviewResult", review_result_img, clamp_time(frame_to_time(hitting_frame + REVIEW_OFFSET_FRAMES), video_duration), scale_factor)

            ################################################# umpire's call scenario for impact #############################################################################
            elif impact == 2:
                add_overlay("Impact", overlay_files["Impact"][impact], clamp_time(frame_to_time(impact_frame), video_duration), scale_factor)
                if umpire == 0:
                    add_overlay("Hitting", overlay_files["Hitting"][hitting], clamp_time(frame_to_time(hitting_frame), video_duration), scale_factor)
                    add_overlay("FinalDecision", final_decision_img, clamp_time(frame_to_time(hitting_frame + DECISION_OFFSET_FRAMES), video_duration), scale_factor)
                    add_overlay("ReviewResult", review_result_img, clamp_time(frame_to_time(hitting_frame + REVIEW_OFFSET_FRAMES), video_duration), scale_factor)
                if umpire == 1:
                    add_overlay("ReviewResult", review_result_img, clamp_time(frame_to_time(hitting_frame + REVIEW_OFFSET_FRAMES), video_duration), scale_factor)

            #################################################################################################################################################################
            elif impact == 1:
                # add_overlay("Impact", overlay_files["Impact"][impact], frame_to_time(impact_frame), scale_factor)
                add_overlay("Impact", overlay_files["Impact"][impact], clamp_time(frame_to_time(impact_frame), video_duration), scale_factor)
                add_overlay("FinalDecision", final_decision_img, clamp_time(frame_to_time(hitting_frame + DECISION_OFFSET_FRAMES), video_duration), scale_factor)
                add_overlay("ReviewResult", review_result_img, clamp_time(frame_to_time(hitting_frame + REVIEW_OFFSET_FRAMES), video_duration), scale_factor)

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
    return output_path, review_lapse_flag

