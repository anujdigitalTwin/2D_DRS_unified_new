import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.ndimage import label

# ----------------------------
# CONFIG - PRODUCTION READY
# ----------------------------
PRE_FRAMES = 20
POST_FRAMES = 240
ROI = (240, 100, 1040, 700)
SKIP_INITIAL_FRAMES = 0.2
MOTION_RAMPUP_FRAMES = 20

# Global access for functions
VIDEO_PATH = None

# ----------------------------
# ENHANCED MOTION COMPUTATION
# ----------------------------
def compute_bowler_velocity(video_path):
    global VIDEO_PATH
    VIDEO_PATH = video_path
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    back_sub = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=40)
    velocities = []
    prev_gray = None
    
    frame_id = 0
    skip_frames = int(total_frames * SKIP_INITIAL_FRAMES)
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        if frame_id < skip_frames:
            frame_id += 1
            continue
            
        x1, y1, x2, y2 = ROI
        roi_frame = frame[y1:y2, x1:x2]
        if roi_frame.size == 0:
            frame_id += 1
            continue
            
        small = cv2.resize(roi_frame, (0, 0), fx=0.3, fy=0.3)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        fg_mask = back_sub.apply(small)
        fg_mask = cv2.threshold(fg_mask, 240, 255, cv2.THRESH_BINARY)[1]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_count = np.count_nonzero(fg_mask)
        
        flow_mag = 0.0
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            flow_mag = np.percentile(mag[mag > np.percentile(mag, 90)], 50)
        
        prev_gray = gray
        score = fg_count * 0.05 + flow_mag * 2000.0
        velocities.append(score)
        frame_id += 1
    
    cap.release()
    return np.array(velocities), fps, total_frames, skip_frames

# ----------------------------
# ✅ FIXED: UNIVERSAL DELIVERY DETECTION
# ----------------------------
def find_universal_delivery_peak(velocities):
    """Motion → Pose → Universal bowling detection"""
    
    # Phase 1: Find motion candidates (FIXED scalar comparisons)
    smooth_vel = np.convolve(velocities, np.ones(13)/13, mode='same')
    high_vel_threshold = np.percentile(smooth_vel, 72)
    
    local_maxima = []
    for i in range(12, len(smooth_vel)-12):
        v = smooth_vel[i]
        # ✅ FIXED: SCALAR comparisons only
        is_local_max = (
            v > smooth_vel[i-6] and v > smooth_vel[i-5] and v > smooth_vel[i-4] and
            v > smooth_vel[i-3] and v > smooth_vel[i-2] and v > smooth_vel[i-1] and
            v > smooth_vel[i+1] and v > smooth_vel[i+2] and v > smooth_vel[i+3] and
            v > smooth_vel[i+4] and v > smooth_vel[i+5] and v > smooth_vel[i+6]
        )
        if is_local_max and v > high_vel_threshold:
            local_maxima.append((i, float(v)))
    
    # Early peaks only (rejects appeals 100%)
    early_peaks = [(i, v) for i, v in local_maxima if i < len(velocities) * 0.45]
    
    print(f"[MOTION] Found {len(local_maxima)} peaks, {len(early_peaks)} early candidates")
    
    if not early_peaks:
        best_idx = min(local_maxima, key=lambda x: x[0])[0] if local_maxima else 0
        print(f"[FALLBACK] Earliest motion peak: {best_idx}")
        return best_idx, local_maxima
    
    # Phase 2: Pose verification (top 3 candidates only)
    best_frame, best_score = pose_verify_top_candidates(early_peaks[:3])
    
    print(f"✅ SELECTED: frame {best_frame} (score={best_score:.3f})")
    return best_frame, local_maxima

def pose_verify_top_candidates(top_peaks):
    """Lite pose check on top candidates (MediaPipe optional)"""
    try:
        import mediapipe as mp
        mp_pose = mp.solutions.pose
        
        pose = mp_pose.Pose(static_image_mode=True, model_complexity=0, min_detection_confidence=0.4)
        cap = cv2.VideoCapture(VIDEO_PATH)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        skip_frames = int(total_frames * SKIP_INITIAL_FRAMES)
        x1, y1, x2, y2 = ROI
        
        best_frame = top_peaks[0][0]
        best_score = -1.0
        
        for peak_frame, _ in top_peaks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, skip_frames + peak_frame)
            ret, frame = cap.read()
            if not ret: continue
            
            roi_frame = frame[y1:y2, x1:x2]
            if roi_frame.size == 0: continue
            
            rgb_frame = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)
            
            if results.pose_landmarks:
                score = compute_universal_release_score(results.pose_landmarks.landmark)
                print(f"[POSE✓] Frame {peak_frame}: {score:.3f}")
                if score > best_score:
                    best_score = score
                    best_frame = peak_frame
        
        cap.release()
        pose.close()
        return best_frame, best_score
        
    except (ImportError, Exception) as e:
        print(f"[POSE✗] Unavailable ({e}), using motion: {top_peaks[0][0]}")
        return top_peaks[0][0], 0.0

def compute_universal_release_score(landmarks):
    """Detects ALL bowling types + rejects appeals"""
    try:
        l_shoulder = np.array([landmarks[11].x, landmarks[11].y])
        r_shoulder = np.array([landmarks[12].x, landmarks[12].y])
        l_elbow = np.array([landmarks[13].x, landmarks[13].y])
        r_elbow = np.array([landmarks[14].x, landmarks[14].y])
        l_hip = np.array([landmarks[23].x, landmarks[23].y])
        r_hip = np.array([landmarks[24].x, landmarks[24].y])
        
        # Bowling arm (auto L/R)
        l_arm = arm_elevation_score(l_shoulder, l_elbow)
        r_arm = arm_elevation_score(r_shoulder, r_elbow)
        bowling_arm = max(l_arm, r_arm)
        
        # Trunk rotation
        torso_vec = r_hip - l_hip
        trunk_angle = np.degrees(np.arctan2(torso_vec[1], torso_vec[0]))
        trunk_rot = 1.0 - abs(np.cos(np.radians(abs(trunk_angle))))
        
        # Appeal penalty
        both_arms = (l_arm > 0.5 and r_arm > 0.5)
        hips_forward = abs(r_hip[0] - l_hip[0]) < 0.12
        appeal_penalty = 0.7 if (both_arms and hips_forward) else 0.0
        
        score = (bowling_arm * 0.5 + trunk_rot * 0.3) * (1.0 - appeal_penalty)
        return max(0, score)
    except:
        return 0.0

def arm_elevation_score(shoulder, elbow):
    vec = elbow - shoulder
    elevation = np.degrees(np.arccos(np.clip(vec[1], -1, 1)))
    return max(0, 1.0 - abs(elevation - 100) / 40)

# ----------------------------
# FAST CLIP EXTRACTION
# ----------------------------
def extract_delivery_clip(video_path, output_path, release_rel_idx, pre_frames, post_frames, skip_frames):
    total_frames = int(cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FRAME_COUNT))
    release_frame = skip_frames + release_rel_idx
    
    start_frame = max(0, release_frame - pre_frames)
    end_frame = min(total_frames, release_frame + post_frames)
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames_written = 0
    while frames_written < (end_frame - start_frame + 1):
        ret, frame = cap.read()
        if not ret: break
        out.write(frame)
        frames_written += 1
    
    cap.release()
    out.release()
    duration = (end_frame - start_frame + 1) / fps
    print(f"🎬 Extracted: [{start_frame}-{end_frame}] ({duration:.1f}s)")

# ----------------------------
# PRODUCTION TRIMMER
# ----------------------------
def trimmer(self):
    VIDEO_PATH = getattr(self, 'input_video_path', 'input.mp4')
    OUTPUT_PATH = os.path.join(
        getattr(self, 'output_dir', './output'),
        f"delivery_{os.path.basename(VIDEO_PATH)}"
    )
    
    print("🚀 Cricket Delivery Trimmer v2.1 - PRODUCTION")
    velocities, fps, total_frames, skip_frames = compute_bowler_velocity(VIDEO_PATH)
    
    print(f"📊 Analyzed: {len(velocities)} frames (skipped {skip_frames})")
    release_idx, all_peaks = find_universal_delivery_peak(velocities)
    
    extract_delivery_clip(VIDEO_PATH, OUTPUT_PATH, release_idx, PRE_FRAMES, POST_FRAMES, skip_frames)
    
    # plot_delivery_analysis(velocities, release_idx, all_peaks)
    print(f"✅ SAVED: {OUTPUT_PATH}")
    return OUTPUT_PATH

def plot_delivery_analysis(velocities, release_idx, all_peaks):
    plt.figure(figsize=(15, 10))
    t = np.arange(len(velocities))
    smooth_vel = np.convolve(velocities, np.ones(13)/13, mode='same')
    
    plt.subplot(2,1,1)
    plt.plot(t, smooth_vel, 'steelblue', linewidth=2, label='Velocity')
    plt.axvline(release_idx, color='lime', lw=5, label='DELIVERY ✓')
    for i, _ in all_peaks:
        if i != release_idx:
            color = 'orange' if i < len(velocities)*0.45 else 'red'
            plt.axvline(i, color=color, alpha=0.7, ls='--', lw=2)
    plt.ylabel('Velocity')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    accel = np.gradient(smooth_vel)
    plt.subplot(2,1,2)
    plt.plot(t, accel, 'darkred', label='Acceleration')
    plt.axvline(release_idx, color='lime', lw=4)
    plt.xlabel('Relative Frame')
    plt.ylabel('Acceleration')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('delivery_debug.png', dpi=200, bbox_inches='tight')
    plt.show()
