import os
import json
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import traceback
import torch
import cv2
import numpy as np
import tempfile
from ultralytics import YOLO
import shutil
import math
import pandas as pd
from scipy.signal import savgol_filter, find_peaks
from scipy.interpolate import CubicSpline  # FIXED: Added for section-wise spline smoothing
import warnings
from utils.track_net_v2.track_net_v2 import collect_data_tracknet_v2
from utils.track_net_v3.track_net_v3 import collect_data_tracknet_v3
from utils.track_net_v3.tracknet_csv import load_tracknet_v3_csv
from utils.track_net_v4.tracknet_collect_v4 import collect_data_tracknet_v4
from utils.yolo.yolo_run import collect_data_yolo
from datetime import datetime

warnings.filterwarnings('ignore')


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))  # go to project root
OUTPUT_DIR = os.path.join(ROOT_DIR, "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

from dotenv import load_dotenv
load_dotenv()

MODEL_VERSION = os.getenv("MODEL_VERSION", "yolo")  # default 


def mad(x):
    """ Median absolute deviation (robust σ-estimator). """
    return np.median(np.abs(x - np.median(x)))

def robust_scale(data, method='mad', constant=1.4826):
    """
    Robust scale estimator wrapper (MAD, IQR, Qn, Sn).
    Requires statsmodels for 'qn' and 'sn'.
    """
    data = np.asarray(data)
    if len(data) < 2:
        return 0.0
    if method.lower() == 'mad':
        median = np.median(data)
        return constant * np.median(np.abs(data - median))
    elif method.lower() == 'iqr':
        q75, q25 = np.percentile(data, [75, 25])
        return 1.35 * (q75 - q25)
    else:
        try:
            from statsmodels.robust.scale import qn, sn
            if method.lower() == 'qn':
                return 2.2219 * qn(data)
            elif method.lower() == 'sn':
                return (np.pi / 2) * 1.1926 * sn(data)
        except ImportError:
            warnings.warn("statsmodels not installed; default to MAD")
            return mad(data)
    return mad(data)  # Fallback

def detect_pitch_and_impact(df, min_decrease_frames=1, vel_win=5, prom_mult=1.0, scale_method='mad', use_second_candidate=False):
    """
    Detects pitching (apex) and impact (first or second sudden change post-pitch; first overall for full toss).
    df: DataFrame with 'frame', 'cx', 'cy', 'method' (filtered for 'YOLO').
    Returns: dict with 'pitching_frame', 'impact_frame', 'is_full_toss', 'dynamic_threshold'.
    """
    # Filter for YOLO and no NaNs (already done in pipeline, but reinforce)
    df = df[df['method'] == 'YOLO'].dropna(subset=['cx', 'cy']).copy()

    # Filter out constant regions
    df['cx_diff'] = df['cx'].diff()
    df['cy_diff'] = df['cy'].diff()
    df = df[ ~( (df['cx_diff'] == 0) & (df['cy_diff'] == 0) ) ].dropna(subset=['cx_diff', 'cy_diff'])
    df = df.drop(['cx_diff', 'cy_diff'], axis=1)

    if df.empty:
        return {'pitching_frame': None, 'impact_frame': None, 'is_full_toss': False, 'dynamic_threshold': 0.0}

    frames = df['frame'].values
    cx = df['cx'].values
    cy = df['cy'].values

    # Smooth data
    # window_length = min(vel_win, len(cx) // 2 * 2 + 1)
    # if window_length < 5:
    #     window_length = 5
    n = len(cx)
    # For very short tracks, use smaller window
    if n <= 7:
        window_length = 3
    elif n <= 15:
        window_length = 5
    elif n <= 25:
        window_length = 7
    else:
        window_length = 9  # good for longer, smooth sequences
    # Ensure odd and <= n
    if window_length >= n:
        window_length = n if n % 2 == 1 else n - 1
    cx_smooth = savgol_filter(cx, window_length=window_length, polyorder=2)
    cy_smooth = savgol_filter(cy, window_length=window_length, polyorder=2)



    # Pitching detection
    peaks, _ = find_peaks(cy_smooth, height=np.percentile(cy_smooth, 80), distance=2)
    pitching_frame = None
    pitch_idx = 0
    for peak_idx in peaks:
        if peak_idx + min_decrease_frames < len(cy_smooth):
            slice_vals = cy_smooth[peak_idx: peak_idx + min_decrease_frames + 1]
            decrease_check = np.all(slice_vals[1:] < slice_vals[:-1])
            if decrease_check:
                pitching_frame = int(frames[peak_idx])
                pitch_idx = peak_idx
                break

    is_full_toss = False
    if pitching_frame is None:
        max_idx = np.argmax(cy_smooth)
        if max_idx + 1 < len(cy_smooth) and cy_smooth[max_idx + 1] < cy_smooth[max_idx]:
            pitching_frame = int(frames[max_idx])
            pitch_idx = max_idx
        else:
            pitch_idx = 0
            is_full_toss = True

    # Impact detection
    raw_disp = np.sqrt(np.diff(cx_smooth)**2 + np.diff(cy_smooth)**2)
    scale_est = robust_scale(raw_disp, method=scale_method)
    dynamic_threshold = np.median(raw_disp) + prom_mult * scale_est

    candidates = np.where(raw_disp > dynamic_threshold)[0] + 1
    post_candidates = [c for c in candidates if int(frames[c]) > (pitching_frame or 0)]

    impact_frame = pitching_frame
    if is_full_toss:
        if len(candidates) > 0:
            impact_frame = int(frames[candidates[0]])
    else:
        if use_second_candidate and len(post_candidates) >= 2:
            impact_frame = int(frames[post_candidates[1]])
        else:
            if len(post_candidates) >= 1:
                impact_frame = int(frames[post_candidates[0]])

    # Optional polynomial validation (as before)
    if pitch_idx > 2:
        try:
            pre_frames = frames[:pitch_idx]
            pre_cy = cy_smooth[:pitch_idx]
            if len(pre_frames) > 2:
                p_y = np.polyfit(pre_frames, pre_cy, 2)
                y_fit = np.polyval(p_y, pre_frames)
                residuals_y = np.abs(pre_cy - y_fit)
        except:
            pass

    return {
        'pitching_frame': pitching_frame,
        'impact_frame': impact_frame,
        'is_full_toss': is_full_toss,
        'dynamic_threshold': dynamic_threshold
    }
def remove_outliers_hybrid(df, xcol='cx', ycol='cy', frame_col='frame',
                        distance_factor=3.0, zscore_thresh=2.5):
    """
    Robust hybrid outlier removal:
    - distance-based (frame-to-frame) + residual z-score on a spline fit
    - handles NaNs, duplicate frames, tiny datasets
    - falls back to linear interpolation when CubicSpline isn't possible
    Returns: (df_filled, is_outlier_series)
    """
    df = df.copy().sort_values(frame_col).reset_index(drop=True)

    # If too few rows, nothing to do
    if len(df) < 2:
        df['is_outlier'] = False
        return df, df['is_outlier']

    # Ensure numeric columns and fill trivial NaNs (ffill then fill with 0 as last resort)
    df[xcol] = pd.to_numeric(df[xcol], errors='coerce')
    df[ycol] = pd.to_numeric(df[ycol], errors='coerce')
    df[frame_col] = pd.to_numeric(df[frame_col], errors='coerce').astype(int)

    # Fill internal NaNs only where reasonable (don't invent data far away)
    df[xcol] = df[xcol].fillna(method='ffill').fillna(method='bfill')
    df[ycol] = df[ycol].fillna(method='ffill').fillna(method='bfill')

    # If still NaNs (all NaNs), bail out gracefully
    if df[xcol].isna().all() or df[ycol].isna().all():
        df['is_outlier'] = False
        return df, df['is_outlier']

    # --- STEP 1: Distance-based outlier detection ---
    dx = df[xcol].diff().fillna(0).to_numpy(dtype=float)
    dy = df[ycol].diff().fillna(0).to_numpy(dtype=float)
    dist = np.sqrt(dx**2 + dy**2)

    median_d = np.nanmedian(dist)
    if np.isnan(median_d) or median_d == 0:
        median_d = 1.0
    dist_thresh = distance_factor * median_d

    too_far_prev = dist > dist_thresh
    # next comparison: last element has no "next"
    too_far_next = np.roll(dist, -1) > dist_thresh
    too_far_next[-1] = False

    df['is_outlier'] = (too_far_prev | too_far_next)

    # --- Helper: safe spline / interp evaluator ---
    def safe_fit_eval(frames_pts, cx_pts, cy_pts, frames_eval):
        """
        Try CubicSpline when possible (>=3 unique frames). Otherwise fallback to linear interp
        or constant fill. Returns (cx_eval, cy_eval) as numpy arrays aligned to frames_eval.
        frames_* are numeric 1D arrays.
        """
        frames_pts = np.asarray(frames_pts, dtype=float)
        cx_pts = np.asarray(cx_pts, dtype=float)
        cy_pts = np.asarray(cy_pts, dtype=float)
        frames_eval = np.asarray(frames_eval, dtype=float)

        # drop duplicates in frames_pts while preserving first occurrence
        if len(frames_pts) > 1:
            uniq_mask = np.ones_like(frames_pts, dtype=bool)
            # Use pandas for simplicity
            tmp = pd.DataFrame({'f': frames_pts, 'cx': cx_pts, 'cy': cy_pts})
            tmp = tmp.drop_duplicates(subset='f', keep='first').sort_values('f')
            frames_pts = tmp['f'].to_numpy(dtype=float)
            cx_pts = tmp['cx'].to_numpy(dtype=float)
            cy_pts = tmp['cy'].to_numpy(dtype=float)

        if len(frames_pts) >= 3 and np.all(np.diff(frames_pts) > 0):
            try:
                sx = CubicSpline(frames_pts, cx_pts)
                sy = CubicSpline(frames_pts, cy_pts)
                return sx(frames_eval), sy(frames_eval)
            except Exception:
                # fallback to linear interpolation below
                pass

        # Linear interp fallback when at least 2 unique points
        if len(frames_pts) >= 2:
            cx_eval = np.interp(frames_eval, frames_pts, cx_pts)
            cy_eval = np.interp(frames_eval, frames_pts, cy_pts)
            return cx_eval, cy_eval

        # If only a single known point, fill constant
        if len(frames_pts) == 1:
            cx_eval = np.full_like(frames_eval, cx_pts[0], dtype=float)
            cy_eval = np.full_like(frames_eval, cy_pts[0], dtype=float)
            return cx_eval, cy_eval

        # No known points: return zeros
        return np.zeros_like(frames_eval, dtype=float), np.zeros_like(frames_eval, dtype=float)

    # --- STEP 2: Fit spline to inliers (safe) ---
    inlier_mask = ~df['is_outlier']
    inliers = df.loc[inlier_mask, [frame_col, xcol, ycol]].dropna().drop_duplicates(subset=frame_col).sort_values(frame_col)
    frames_full = df[frame_col].to_numpy(dtype=float)

    if len(inliers) >= 1:
        # Use safe_fit_eval so we don't call CubicSpline on invalid x
        cx_pred_all, cy_pred_all = safe_fit_eval(inliers[frame_col].to_numpy(),
                                                inliers[xcol].to_numpy(),
                                                inliers[ycol].to_numpy(),
                                                frames_full)
    else:
        # No valid inliers: fallback to using all points for interpolation
        cx_pred_all, cy_pred_all = safe_fit_eval(df[frame_col].to_numpy(),
                                                df[xcol].to_numpy(),
                                                df[ycol].to_numpy(),
                                                frames_full)

    # --- STEP 3: Compute residuals (Z-score based) using numpy arrays ---
    resid = np.sqrt((df[xcol].to_numpy(dtype=float) - cx_pred_all)**2 +
                    (df[ycol].to_numpy(dtype=float) - cy_pred_all)**2)
    resid_z = (resid - np.nanmean(resid)) / (np.nanstd(resid) + 1e-6)

    # --- STEP 4: Combine distance + z-score criteria ---
    z_outliers = np.abs(resid_z) > zscore_thresh
    df['is_outlier'] = df['is_outlier'] | z_outliers

    # --- STEP 5: Refit spline to final inliers and replace outliers (safe) ---
    final_inliers = df.loc[~df['is_outlier'], [frame_col, xcol, ycol]].dropna().drop_duplicates(subset=frame_col).sort_values(frame_col)

    if len(final_inliers) >= 1:
        cx_final_all, cy_final_all = safe_fit_eval(final_inliers[frame_col].to_numpy(),
                                                final_inliers[xcol].to_numpy(),
                                                final_inliers[ycol].to_numpy(),
                                                frames_full)
    else:
        # fallback to previous prediction
        cx_final_all, cy_final_all = cx_pred_all, cy_pred_all

    # Replace only the flagged outliers in df with final fitted values
    outlier_idx = df['is_outlier'].to_numpy()
    # assign back as floats
    df.loc[outlier_idx, xcol] = cx_final_all[outlier_idx].astype('float32')
    df.loc[outlier_idx, ycol] = cy_final_all[outlier_idx].astype('float32')

    # Ensure columns numeric types
    df[xcol] = pd.to_numeric(df[xcol], errors='coerce').fillna(method='ffill').fillna(0).astype(float)
    df[ycol] = pd.to_numeric(df[ycol], errors='coerce').fillna(method='ffill').fillna(0).astype(float)

    return df, df['is_outlier']

class LBWDetectionModel:
    def __init__(self,
                 input_video_path=None,
                 stump_img_path=None,
                 output_dir="output",
                 yolo_model_path_stump =None,
                 yolo_model_path = None,
                 tracknet_model_path =None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
        if yolo_model_path_stump is None:
            yolo_model_path_stump = os.path.join("AI_models", "stump_detection.pt")

        if yolo_model_path is None:
            yolo_model_path = os.path.join("AI_models", "ball_segmentation.pt")

        if tracknet_model_path is None:
            tracknet_model_path = os.path.join("AI_models", "model_1.keras")

        print("➡ Using Stump Model:", yolo_model_path_stump)
        print("➡ Using TrackNet Model:", tracknet_model_path)
        # Load models
        self.ball_detection_model = YOLO(yolo_model_path).to(self.device)
        print("Ball detection Model is:", self.ball_detection_model.info())
        self.stump_detection_model = YOLO(yolo_model_path_stump).to(self.device)
        print("Stump detection Model is:", self.stump_detection_model.info())
        self.stump_img_path = None
        self.input_video_path = None
        self.output_video_path = 'output_video.mp4'
        self.oops_message_img = 'oops_message.jpeg'
        # Create random file name for output image
        name = "output_image" + str(np.random.randint(0, 1000)) + ".jpg"
        self.output_image_path = name
        
        self.COORDINATES = {}  # format {'x1': 0, 'y1': 0, 'x2': 0, 'y2': 0}
        self.DETECTED_BOXES = []
        self.CROPS = []
        self.TEMP_DIR = None
        self.BELOW_STUMP = False
        self.PITCH_BOUNCE = False
        self.PIXEL_VALUES = []
        self.IN_LINE = []
        self.PITCH_POINT = None
        self.PITCH_FRAME = 0
        self.PITCHING_RESULT = -1

        self.IMPACT_POINT = None
        self.IMPACT_FRAME = 0
        self.IMPACT_RESULT = None
        
        self.HITTING_STUMPS = None
        self.HITTING_RESULT = None

        self.RESULT_FRAME = None
        self.last_dx = 0.0
        self.last_dy = 0.0
        self.DISTANCE_THRESHOLD = 100
        self.FPS = 30
        self.FULL_TOSS_FLAG = False
        # For deferred rendering
        self.ball_detections_df = pd.DataFrame(columns=['frame', 'cx', 'cy', 'method'])
        self.FINAL_TRAJECTORY_POINTS = pd.DataFrame(columns=['frame', 'cx', 'cy', 'predicted'])
        self.positions_per_frame = []  # List of current_positions (list of (cx, cy)) per frame index (0 to total-1)
        self.frames = []  # List of original frames for rendering
        self.stump_annotated_template = None  # Pre-annotated stump frame template
        self.selected_stump = None  # Batting stump coords
        self.has_ball_below_stump = False  # Cumulative flag for BELOW_STUMP
        self.seaming = None  # Will be computed post-detection

        # New: allow using TrackNet CSV instead of running YOLO
        self.use_tracknet_csv = True
        self.tracknet_csv_path = None
        # New: For trajectory splitting
        self.pre_positions = []
        self.post_detected_positions = []
        self.impact_pos = None


        ####################################################################
        ####### Model Used      ############################################
        from dotenv import load_dotenv
        load_dotenv()
        MODEL_VERSION = os.getenv("MODEL_VERSION", "yolo")
        print("👉 LBWDetection MODEL_VERSION =", MODEL_VERSION)
        

    def detect_and_crop(self, image, class_name='stumps'):
        if self.CROPS == [] or self.TEMP_DIR is None:
            results = self.stump_detection_model(image)[0]
            self.TEMP_DIR = tempfile.mkdtemp()  # Temporary directory for cropped images
            
            for i, box in enumerate(results.boxes.xyxy):
                cls = int(results.boxes.cls[i])
                class_label = results.names[cls]
                
                if class_label == class_name:
                    x1, y1, x2, y2 = map(int, box)
                    cropped_img = image[y1:y2, x1:x2]
                    crop_path = os.path.join(self.TEMP_DIR, f'crop_{i}.png')
                    cv2.imwrite(crop_path, cropped_img)
                    self.CROPS.append((crop_path, (x1, y1, x2, y2)))
            return self.CROPS, self.TEMP_DIR
        else:
            return self.CROPS, self.TEMP_DIR

    def overlay_image(self, background, foreground, coords, alpha=0.5):
        x1, y1, x2, y2 = coords
        resized_fg = cv2.resize(foreground, (x2 - x1, y2 - y1))
        roi = background[y1:y2, x1:x2]
        blended = cv2.addWeighted(roi, 1 - alpha, resized_fg, alpha, 0)
        background[y1:y2, x1:x2] = blended

    # def detect_and_draw_boxes_with_overlay(self, image, stump_img, class_name='stumps', draw=False):
    #     """
    #     Detects stumps; if draw=True, annotates the image with boxes and lines.
    #     Returns annotated image if draw=True, else original with no changes.
    #     """
    #     annotated_image = image.copy()
        
    #     if not self.DETECTED_BOXES:
    #         results = self.stump_detection_model(stump_img)[0]
    #         # Collect (confidence, box) only for the desired class
    #         candidate_boxes = []
    #         for i, box in enumerate(results.boxes.xyxy):
    #             cls = int(results.boxes.cls[i])
    #             class_label = results.names[cls]
    #             conf = float(results.boxes.conf[i])

    #             if class_label == class_name:
    #                 x1, y1, x2, y2 = map(int, box)
    #                 candidate_boxes.append((conf, (x1, y1, x2, y2)))

    #         # Sort by confidence, highest first
    #         candidate_boxes.sort(key=lambda x: x[0], reverse=True)

    #         # Keep only top 2
    #         top_boxes = [box for _, box in candidate_boxes[:2]]

    #         # Save into DETECTED_BOXES
    #         self.DETECTED_BOXES = top_boxes  # FIXED: Assign list, not extend to avoid accumulation

    #     if draw and len(self.DETECTED_BOXES) == 2:
    #         (x1a, y1a, x2a, y2a), (x1b, y1b, x2b, y2b) = self.DETECTED_BOXES
    #         pts = np.array([[x2b, y2b], [x2a, y2a], [x1a, y2a], [x1b, y2b]], np.int32).reshape((-1, 1, 2))
    #         self.IN_LINE = [[x2b, y2b], [x2a, y2a], [x1a, y2a], [x1b, y2b]]
    #         overlay = np.zeros_like(annotated_image)
    #         cv2.fillPoly(overlay, [pts], (0, 255, 255))
    #         cv2.addWeighted(overlay, 0.35, annotated_image, 0.65, 0, annotated_image)
    #         cv2.line(annotated_image, (x1a, y2a), (x1b, y2b), (128,128, 128), 1)
    #         cv2.line(annotated_image, (x2a, y2a), (x2b, y2b), (128, 128, 128), 1)
        
    #     return annotated_image

    def detect_and_draw_boxes_with_overlay(self, image, stump_img, class_name='stumps', draw=False):
        """
        Detects stumps; if draw=True, annotates the image with boxes and lines.
        Returns annotated image if draw=True, else original with no changes.
        FIXED: Rewrote parallelogram gradient overlay: full solid yellow near edge to transparent at 25% along length.
        - Assumes 'a' near (batting bottom: [x2a,y2a]-[x1a,y2a]), 'b' far (bowling bottom: [x2b,y2b]-[x1b,y2b]).
        - Sorts stumps by avg y if needed (near: higher avg y).
        - Binary mask for polygon pixels.
        - Normalized distance along near-to-far vector; linear fade from full opacity at 0% to 0 at 25% (0 beyond).
        - Blend factor: 0.35 * (1 - normalized/0.25) clipped [0,1].
        - Per-pixel blending: yellow overlay with varying factor on image.
        - Lines unchanged.
        """
        annotated_image = image.copy()
        
        if not self.DETECTED_BOXES:
            results = self.stump_detection_model(stump_img)[0]
            # Collect (confidence, box) only for the desired class
            candidate_boxes = []
            for i, box in enumerate(results.boxes.xyxy):
                cls = int(results.boxes.cls[i])
                class_label = results.names[cls]
                conf = float(results.boxes.conf[i])

                if class_label == class_name:
                    x1, y1, x2, y2 = map(int, box)
                    candidate_boxes.append((conf, (x1, y1, x2, y2)))

            # Sort by confidence, highest first
            candidate_boxes.sort(key=lambda x: x[0], reverse=True)

            # Keep only top 2
            top_boxes = [box for _, box in candidate_boxes[:2]]

            # Save into DETECTED_BOXES
            self.DETECTED_BOXES = top_boxes  # FIXED: Assign list, not extend to avoid accumulation

        if draw and len(self.DETECTED_BOXES) == 2:
            box_a, box_b = self.DETECTED_BOXES
            x1a, y1a, x2a, y2a = box_a
            x1b, y1b, x2b, y2b = box_b

            # FIXED: Ensure 'a' near (higher avg y), 'b' far (lower avg y)
            avg_y_a = (y1a + y2a) / 2.0
            avg_y_b = (y1b + y2b) / 2.0
            if avg_y_a > avg_y_b:
                # Swap for near/far
                x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b = x1b, y1b, x2b, y2b, x1a, y1a, x2a, y2a

            pts = np.array([[x2b, y2b], [x2a, y2a], [x1a, y2a], [x1b, y2b]], np.int32).reshape((-1, 1, 2))
            self.IN_LINE = [[x2b, y2b], [x2a, y2a], [x1a, y2a], [x1b, y2b]]

            h, w = annotated_image.shape[:2]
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
                    blend_factors = 0.35 * varying_opacity  # Base 0.35 scaled to fade
                else:
                    blend_factors = np.full(len(y_idx), 0.35)

                # FIXED: Per-pixel blend yellow with varying factor
                annotated_float = annotated_image[y_idx[:, np.newaxis], x_idx[:, np.newaxis], :].astype(np.float32)
                yellow = np.array([0, 255, 255], dtype=np.float32)
                yellow_exp = yellow[np.newaxis, np.newaxis, :] * blend_factors[:, np.newaxis, np.newaxis]
                img_contrib = annotated_float * (1 - blend_factors[:, np.newaxis, np.newaxis])
                blended = img_contrib + yellow_exp
                blended = np.clip(blended, 0, 255).astype(np.uint8)

                # Set back to image
                annotated_image[y_idx[:, np.newaxis], x_idx[:, np.newaxis], :] = blended

            # Draw gray parallel lines (unchanged)
            # cv2.line(annotated_image, (x1a, y2a), (x1b, y2b), (128, 128, 128), 1)
            # cv2.line(annotated_image, (x2a, y2a), (x2b, y2b), (128, 128, 128), 1)
        
        return annotated_image



    def _draw_ball_bbox_and_conf(self, frame, boxes, masks, confidences, draw_bboxes=True):
        """
        Draws ball bounding boxes and confidence if draw_bboxes=True.
        Returns frame (modified if drawing).
        """
        if not draw_bboxes:
            return frame
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(confidences[i]) if confidences is not None else 0.0

            # Draw bounding box (green rectangle)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Prepare and draw confidence text
            text = f"{conf:.2f}"
            text_size, baseline = cv2.getTextSize(text, font, font_scale, font_thickness)
            text_x = x1
            text_y = y1 - 5 if y1 - 5 > 5 else y1 + text_size[1] + 5
            cv2.rectangle(frame, (text_x, text_y - text_size[1] - baseline), 
                          (text_x + text_size[0], text_y + baseline), (0, 255, 0), thickness=cv2.FILLED)
            cv2.putText(frame, text, (text_x, text_y), font, font_scale, (0, 0, 0), font_thickness)
            
            # Optional: Pixel values from masks (if needed, but skipped for now as not used in drawing)
            if masks is not None:
                for mask in masks:
                    mask_data = mask.data.cpu().numpy()
                    if mask_data.ndim > 2:
                        mask_data = np.sum(mask_data, axis=0)
                    mask_data = (mask_data > 0.5).astype(np.uint8)
                    segmented_pixels = np.sum(mask_data)
                    self.PIXEL_VALUES.append(( (x2-x1)*(y2-y1), segmented_pixels ))

        return frame

    # def _draw_trajectory_lines(self, frame, positions, color=(0, 0, 255), thickness=7, opacity=0.6):
    #     """
    #     Draws connecting lines between consecutive positions in the trajectory.
    #     """
    #     last_known = None
    #     for i in range(1, len(positions)):
    #         curr_positions = positions[i]
    #         prev_positions = positions[i - 1]
                
    #         if prev_positions:
    #             last_known = prev_positions[0]
    #             if curr_positions:
    #                 prev_x, prev_y = last_known
    #                 curr_x, curr_y = curr_positions[0]
                    
    #                 overlay = frame.copy()
    #                 cv2.line(overlay, (prev_x, prev_y), (curr_x, curr_y), color, thickness)
    #                 frame = cv2.addWeighted(overlay, opacity, frame, 1 - opacity, 0)
    #             # else:

    #     return frame

    # def _draw_connection_line(self, frame, start_pos, end_pos, color=(0, 0, 255), thickness=7):
    #     """
    #     Draws a single connecting line between two positions (now red for consistency).
    #     """
    #     if start_pos and end_pos:
    #         cv2.line(frame, start_pos, end_pos, color, thickness)
    #     return frame

    def _draw_trajectory_lines(self, frame, positions_slice, color=(0, 0, 255)):
        """
        Draws lines connecting consecutive positions in slice (skips None).
        FIXED: Unchanged; called with filtered slices (up to confirmed orig), so no ahead plotting.
        """
        for j in range(1, len(positions_slice)):
            if positions_slice[j-1] and positions_slice[j]:
                overlay = frame.copy()
                cv2.line(overlay, positions_slice[j-1][0], positions_slice[j][0], color, 7)
                alpha = 0.5  # 50% transparent
                # Blend the images
                frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
        return frame

    def _draw_connection_line(self, frame, start_pos, end_pos, color=(0, 0, 255)):
        """
        Draws single line from start to end pos.
        FIXED: Unchanged; only called when i >= first post orig.
        """
        if start_pos and end_pos:
            # cv2.line(frame, start_pos, end_pos, color, 7)
            overlay = frame.copy()
            cv2.line(frame, start_pos, end_pos, color, 7)
            alpha = 0.5  # 50% transparent
            # Blend the images
            frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
        return frame

    # def _draw_blue_extension(self, frame, impact_pos, y_limit, color=(255, 0, 0), thickness=7):
    #     """
    #     Draws the blue predicted extension from impact position to hitting point at y_limit.
    #     Computes slope assuming linear extension (if needed; for single point, could use vertical or prior slope).
    #     Since post_detected has multiple points, use slope from first post to impact for extension.
    #     """
    #     if impact_pos and y_limit is not None:
    #         # To compute slope, need at least two points; use last two post_detected if available
    #         impact_x, impact_y = impact_pos
    #         if len(self.post_detected_positions) >= 2:
    #             first_post_x, first_post_y = self.post_detected_positions[0][0]
    #             # print("Here")
    #             # impact_x, impact_y = impact_pos
    #             # print(impact_x,impact_y)
    #             if impact_y != first_post_y:
    #                 slope = (impact_x - first_post_x) / (impact_y - first_post_y)
    #             else:
    #                 slope = 0  # Horizontal
    #         else:
    #             # Fallback: vertical extension from impact
    #             slope = 0

    #         # Extend from impact y to y_limit (assuming y_limit < impact_y for stumps)
    #         delta_y = y_limit - impact_y
    #         extended_x = int(impact_x + slope * delta_y)

    #         # Draw blue line
    #         cv2.line(frame, impact_pos, (extended_x, y_limit), color, thickness)
    #         self.HITTING_STUMPS = (extended_x, y_limit)
        
    #     return frame
    def _draw_blue_extension(self, frame, impact_pos, y_limit, color=(255, 0, 0), thickness=7):
        if not impact_pos or y_limit is None:
            return frame

        impact_x, impact_y = impact_pos

        # Gather post-impact points (after impact frame)
        post_points = [
            (float(p[0][0]), float(p[0][1]))
            for p in getattr(self, "post_detected_positions", [])
            if p and len(p) > 0
        ]

        # --- Handle Spline Extension ---
        if len(post_points) >= 3:
            ys = np.array([pt[1] for pt in post_points], dtype=float)
            xs = np.array([pt[0] for pt in post_points], dtype=float)
            sort_idx = np.argsort(ys)
            ys_sorted = ys[sort_idx]
            xs_sorted = xs[sort_idx]

            # Fix: Spline needs ascending y, so handle direction
            ascending_y = ys_sorted[0] < ys_sorted[-1]

            try:
                cs = CubicSpline(ys_sorted, xs_sorted, extrapolate=True)

                # ✅ Correct evaluation direction
                if impact_y > y_limit:
                    y_eval = np.linspace(y_limit, impact_y, num=30)  # ascending for spline
                    x_eval = cs(y_eval)
                    x_vals, y_vals = x_eval[::-1], y_eval[::-1]       # reverse to draw top→bottom
                else:
                    y_vals = np.linspace(impact_y, y_limit, num=30)
                    x_vals = cs(y_vals)

                # Clamp for overshoot
                x_vals = np.clip(x_vals, impact_x - 40, impact_x + 40)

                print(f"🟦 Extension: Spline (safe dir) | impact_y={impact_y:.1f}, y_limit={y_limit:.1f}")

            except Exception as e:
                # print(f"⚠️ Spline failed ({e}) → linear fallback")
                x_vals = np.full(20, impact_x)
                y_vals = np.linspace(impact_y, y_limit, num=20)
        else:
            # --- Linear fallback (few post points) ---
            print(f"🟦 Extension: Linear fallback ({len(post_points)} post points)")
            x_vals = np.full(20, impact_x)
            y_vals = np.linspace(impact_y, y_limit, num=20)

        # --- Draw Path ---
        for i in range(1, len(x_vals)):
            pt1 = (int(x_vals[i - 1]), int(y_vals[i - 1]))
            pt2 = (int(x_vals[i]), int(y_vals[i]))
            cv2.line(frame, pt1, pt2, color, thickness)

        return frame


    def _collect_data_from_video(self, draw_bboxes=False):
        """
        First pass: Collects all data (frames, positions, flags) without trajectory drawing.
        Assumes stumps are detected once.
        """
        if MODEL_VERSION == "v2":
            print("🔁 Using TrackNet v2 pipeline")
            return collect_data_tracknet_v2(self, draw_bboxes)
        
        if MODEL_VERSION == "v3":
            print("🔁 Using TrackNet v3 (CSV) pipeline")
            return collect_data_tracknet_v3(self, draw_bboxes)

        if MODEL_VERSION == "v4":
            print("🔁 Using Run TrackNet v4 pipeline")
            return collect_data_tracknet_v4(self, draw_bboxes)

        if MODEL_VERSION == "yolo":

            print("🔁 Using YOLO  pipeline")
            return collect_data_yolo(self, draw_bboxes)

        

    # def _compute_seaming_and_split_trajectories(self, pitching_frame, impact_frame):
    #     """
    #     Computes seaming based on post-pitch detected positions (up to impact) and splits trajectories.
    #     """

    #     # Split trajectories: pre up to pitching, post_detected from after pitching to impact
    #     self.pre_positions = [self.positions_per_frame[f-1] for f in range(1, pitching_frame + 1) if self.positions_per_frame[f-1]]
    #     self.post_detected_positions = [self.positions_per_frame[f-1] for f in range(pitching_frame, impact_frame + 1) if self.positions_per_frame[f-1]]
    #     print("Post pitching positions:", self.positions_per_frame)
    #     print("Pre positions:", self.pre_positions)
    #     print("Post detected positions:", self.post_detected_positions)
    #     # Set impact pos to last post_detected (or fallback to pitch if no post)
    #     self.impact_pos = self.post_detected_positions[-1][0] if self.post_detected_positions else (self.pre_positions[-1][0] if self.pre_positions else None)

    #     # Seaming on post_detected
    #     self.seaming = None
    #     if len(self.post_detected_positions) > 1:
    #         if self.post_detected_positions[-1][0][0] < self.post_detected_positions[-2][0][0]:
    #             self.seaming = "Right"
    #         elif self.post_detected_positions[-1][0][0] > self.post_detected_positions[-2][0][0]:
    #             self.seaming = "Left"
    # def _compute_seaming_and_split_trajectories(self, pitching_frame, impact_frame):
    #     """
    #     Computes seaming based on post-pitch detected positions (up to impact) and splits trajectories.
    #     FIXED: Include all frame positions (including None for no-detection frames) to preserve frame-level alignment.
    #     - Pre: frames 1 to pitching_frame (0-based: 0 to pitching_frame-1)
    #     - Post-detected: frames pitching_frame+1 to impact_frame (0-based: pitching_frame to impact_frame-1)
    #     - For seaming/impact_pos: Extract non-None positions to compute, but keep full sequence for rendering.
    #     """
    #     # FIXED: Slice full sequences including None (no 'if' filter)
    #     # Pre up to pitching_frame (inclusive, 1-based -> 0-based slice)
    #     self.pre_positions = self.positions_per_frame[:pitching_frame]  # Includes None, length = pitching_frame

    #     # Post from after pitching to impact (inclusive, 1-based -> 0-based slice)
    #     # FIXED: Start from pitching_frame (0-based index for frame pitching_frame+1, 1-based)
    #     # End at impact_frame (exclusive for slice, so :impact_frame to include up to impact_frame-1, which is impact 1-based)
    #     self.post_detected_positions = self.positions_per_frame[pitching_frame:impact_frame]

    #     # FIXED: For seaming and impact_pos, extract non-None positions (sequences where ball was detected)
    #     non_none_pre = [pos for pos in self.pre_positions if pos is not None and pos]
    #     non_none_post = [pos for pos in self.post_detected_positions if pos is not None and pos]

    #     # Set impact pos to last detected post (or fallback to last pre if no post)
    #     self.impact_pos = None
    #     if non_none_post:
    #         self.impact_pos = non_none_post[-1][0]  # Assume first position in list
    #     elif non_none_pre:
    #         self.impact_pos = non_none_pre[-1][0]

    #     # Seaming on non-None post positions (compare last two x if available)
    #     self.seaming = None
    #     if len(non_none_post) > 1:
    #         last_x = non_none_post[-1][0][0]
    #         prev_x = non_none_post[-2][0][0]
    #         if last_x < prev_x:
    #             self.seaming = "Right"
    #         elif last_x > prev_x:
    #             self.seaming = "Left"

    #     print("Pre positions length:", len(self.pre_positions))
    #     print("Post detected positions length:", len(self.post_detected_positions))


    # def _compute_seaming_and_split_trajectories(self, pitching_frame, impact_frame):
    #     """
    #     Computes seaming based on post-pitch positions (up to impact) and splits trajectories.
    #     FIXED: With span-limited positions (None outside), extract non-None within pre/post ranges.
    #     - pre_positions: non-None from 0 to pitching_frame-1
    #     - post_detected_positions: non-None from pitching_frame to impact_frame-1
    #     - Handles skips outside span naturally (short lists if partial overlap).
    #     - Seaming/impact_pos: From non-None post.
    #     """
    #     # Extract non-None positions for pre (up to pitching_frame, 1-based -> 0-based slice)
    #     pre_range = range(0, pitching_frame)  # 0-based frames 0 to pitching-1
    #     self.pre_positions = [self.positions_per_frame[i] for i in pre_range if self.positions_per_frame[i] is not None]

    #     # Post from after pitch to impact (0-based: pitching_frame to impact_frame-1)
    #     post_range = range(pitching_frame, impact_frame)
    #     self.post_detected_positions = [self.positions_per_frame[i] for i in post_range if self.positions_per_frame[i] is not None]

    #     # impact_pos: Last non-None post (or last pre)
    #     self.impact_pos = None
    #     if self.post_detected_positions:
    #         self.impact_pos = self.post_detected_positions[-1][0]
    #     elif self.pre_positions:
    #         self.impact_pos = self.pre_positions[-1][0]
    #     print("Impact_Pos",self.impact_pos)
    #     # Seaming on non-None post (last two x)
    #     self.seaming = None
    #     if len(self.post_detected_positions) > 1:
    #         last_x = self.post_detected_positions[-1][0][0]
    #         prev_x = self.post_detected_positions[-2][0][0]
    #         if last_x < prev_x:
    #             self.seaming = "Right"
    #         elif last_x > prev_x:
    #             self.seaming = "Left"

    #     print("Pre positions length (non-None):", len(self.pre_positions))
    #     print("Post detected positions length (non-None):", len(self.post_detected_positions))

    def _compute_seaming_and_split_trajectories(self, pitching_frame, impact_frame):
        """
        Split detections into pre- and post-impact trajectories.
        Pre: from first frame up to (but not including) pitching_frame.
        Post: from pitching_frame+1 through impact_frame+2 (slightly extended for spline fitting).
        Also determines seaming and sets self.impact_pos.
        """
        if pitching_frame is None:
            pitching_frame = 1

        total = len(self.positions_per_frame)

        # --- Pre-positions (before pitching) ---
        pre_indices = [f - 1 for f in range(1, pitching_frame) if 0 <= f - 1 < total]
        self.pre_positions = [self.positions_per_frame[i] for i in pre_indices if self.positions_per_frame[i] is not None]

        # --- Post-positions (from bounce through impact+few frames) ---
        # extend slightly after impact to give spline realistic continuation
        post_indices = [f - 1 for f in range(pitching_frame + 1, impact_frame + 3) if 0 <= f - 1 < total]
        self.post_detected_positions = [self.positions_per_frame[i] for i in post_indices if self.positions_per_frame[i] is not None]

        # --- Determine impact_pos ---
        self.impact_pos = None
        if self.post_detected_positions:
            self.impact_pos = self.post_detected_positions[-1][0]
        elif self.pre_positions:
            self.impact_pos = self.pre_positions[-1][0]

        # --- Compute seaming direction ---
        self.seaming = None
        if len(self.post_detected_positions) > 1:
            last_x = self.post_detected_positions[-1][0][0]
            prev_x = self.post_detected_positions[-2][0][0]
            if last_x < prev_x:
                self.seaming = "Right"
            elif last_x > prev_x:
                self.seaming = "Left"

        print("Pre positions length (non-None):", len(self.pre_positions))
        print("Post detected positions length (non-None):", len(self.post_detected_positions))
        print("Impact_Pos", self.impact_pos)
        return



    # def render_video_with_trajectories(self, pitching_frame, impact_frame, y_limit=None):
    #     """
    #     Second pass: Renders the video with trajectory guidelines.
    #     - Red lines for pre-pitch (growing until pitch).
    #     - Red lines for post-pitch detected up to impact (growing until impact).
    #     - Connection in red.
    #     - After impact, full red trajectory + blue extension from impact to hitting (static).
    #     - No red after impact; only predicted blue.
    #     """
    #     total_frames = len(self.frames)
    #     frame_width, frame_height = self.frames[0].shape[1], self.frames[0].shape[0]
    #     # fps = self.FPS  # Assume or get from original

    #     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    #     out = cv2.VideoWriter(self.output_video_path, fourcc, self.FPS, (frame_width, frame_height))

    #     # Pre-compute stump overlays (same for all frames)
    #     stump_img = cv2.imread(self.stump_img_path)
    #     stump_annotated = self.detect_and_draw_boxes_with_overlay(stump_img, stump_img, draw=True)
    #     for crop_path, coords in self.CROPS:
    #         cropped_img = cv2.imread(crop_path)
    #         self.overlay_image(stump_annotated, cropped_img, coords)

    #     # Compute seaming and split trajectories up to impact
    #     self._compute_seaming_and_split_trajectories(pitching_frame, impact_frame)
    #     # print("Seaming:", self.seaming)
    #     print("Pre positions count:", len(self.pre_positions))
    #     print("Post detected positions count:", len(self.post_detected_positions))

    #     # 0-based indices
    #     pitch_idx = pitching_frame - 1
    #     impact_idx = impact_frame - 1

    #     for i in range(total_frames):
    #         frame = self.frames[i].copy()

    #         # Add stump overlays and polygon
    #         for crop_path, coords in self.CROPS:
    #             cropped_img = cv2.imread(crop_path)
    #             self.overlay_image(frame, cropped_img, coords)
    #         if len(self.DETECTED_BOXES) == 2:
    #             frame = self.detect_and_draw_boxes_with_overlay(frame, stump_img, draw=True)

    #         # Pre-pitch growing red (up to pitch frame)
    #         if i <= pitch_idx:
    #             pre_up_to = self.pre_positions[:i+1]
    #             if pre_up_to:
    #                 frame = self._draw_trajectory_lines(frame, pre_up_to, color=(0, 0, 255))  # red

    #         # Post-pitch detected growing red (from pitch to impact)
    #         if i > pitch_idx and i <= impact_idx:
    #             # Full pre red
    #             if self.pre_positions:
    #                 frame = self._draw_trajectory_lines(frame, self.pre_positions, color=(0, 0, 255))

    #             # Connection from last pre to first post (red)
    #             if self.pre_positions and self.post_detected_positions:
    #                 last_pre = self.pre_positions[-1][0]
    #                 first_post = self.post_detected_positions[0][0]
    #                 frame = self._draw_connection_line(frame, last_pre, first_post, color=(255, 255, 255))

    #             # Growing post detected up to current
    #             post_up_to_idx = i - pitch_idx
    #             post_up_to = self.post_detected_positions[:min(post_up_to_idx, len(self.post_detected_positions))]
    #             if post_up_to:
    #                 frame = self._draw_trajectory_lines(frame, post_up_to, color=(0, 0, 255))

    #         # After impact: full red (pre + connection + post detected) + static blue extension
    #         if i > impact_idx:
    #             # Full pre red
    #             if self.pre_positions:
    #                 frame = self._draw_trajectory_lines(frame, self.pre_positions, color=(0, 0, 255))

    #             # Connection red
    #             if self.pre_positions and self.post_detected_positions:
    #                 last_pre = self.pre_positions[-1][0]
    #                 first_post = self.post_detected_positions[0][0]
    #                 frame = self._draw_connection_line(frame, last_pre, first_post, color=(0, 0, 255))

    #             # Full post detected red (up to impact)
    #             if self.post_detected_positions:
    #                 frame = self._draw_trajectory_lines(frame, self.post_detected_positions, color=(0, 0, 255))

    #             # Blue extension if below stump
    #             if self.has_ball_below_stump and y_limit is not None and self.impact_pos:
    #                 frame = self._draw_blue_extension(frame, self.impact_pos, y_limit)

    #         # Final frame: Set RESULT_FRAME and points
    #         if i == total_frames - 1:
    #             self.RESULT_FRAME = frame.copy()
    #             if self.pre_positions:
    #                 self.PITCH_POINT = self.pre_positions[-1][0]  # Apex as last pre
    #                 self.PITCH_BOUNCE = True
    #             if self.impact_pos:
    #                 self.IMPACT_POINT = self.impact_pos

    #         out.write(frame)

    #     out.release()

    # def render_video_with_trajectories(self, pitching_frame, impact_frame, y_limit=None):
    #     """
    #     Second pass: Renders the video with trajectory guidelines.
    #     FIXED: With span-limited positions (None outside), drawing skips outside naturally.
    #     - Growth slices include None, but _draw_trajectory_lines skips lines to/from None.
    #     - Pre-compute last_pre/first_post from non-None ends.
    #     - Post-impact full draws use full pre/post lists (non-None only).
    #     - Ensures no rendering outside detection span.
    #     """
    #     total_frames = len(self.frames)
    #     frame_width, frame_height = self.frames[0].shape[1], self.frames[0].shape[0]
    #     fps = 30  # Assume or get from original

    #     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    #     out = cv2.VideoWriter(self.output_video_path, fourcc, fps, (frame_width, frame_height))

    #     # Pre-compute stump overlays (same for all frames)
    #     stump_img = cv2.imread(self.stump_img_path)
    #     stump_annotated = self.detect_and_draw_boxes_with_overlay(stump_img, stump_img, draw=True)
    #     for crop_path, coords in self.CROPS:
    #         cropped_img = cv2.imread(crop_path)
    #         self.overlay_image(stump_annotated, cropped_img, coords)

    #     # Compute seaming and split trajectories (non-None within ranges)
    #     self._compute_seaming_and_split_trajectories(pitching_frame, impact_frame)
    #     print("Seaming:", self.seaming)

    #     # 0-based indices
    #     pitch_idx = pitching_frame - 1
    #     impact_idx = impact_frame - 1

    #     # FIXED: Pre-compute last_pre/first_post from non-None (search ends)
    #     last_pre_pos = None
    #     for i in range(pitch_idx, -1, -1):  # Backward from pitch_idx
    #         if self.positions_per_frame[i] is not None:
    #             last_pre_pos = self.positions_per_frame[i][0]
    #             break
    #     first_post_pos = None
    #     for i in range(pitching_frame, min(impact_frame, total_frames)):
    #         if self.positions_per_frame[i] is not None:
    #             first_post_pos = self.positions_per_frame[i][0]
    #             break

    #     for i in range(total_frames):
    #         frame = self.frames[i].copy()

    #         # Add stump overlays and polygon
    #         for crop_path, coords in self.CROPS:
    #             cropped_img = cv2.imread(crop_path)
    #             self.overlay_image(frame, cropped_img, coords)
    #         if len(self.DETECTED_BOXES) == 2:
    #             frame = self.detect_and_draw_boxes_with_overlay(frame, stump_img, draw=True)

    #         # Pre-pitch growing red (up to pitch frame; slice positions 0 to i)
    #         if i <= pitch_idx:
    #             pre_up_to_slice = self.positions_per_frame[:i+1]
    #             frame = self._draw_trajectory_lines(frame, pre_up_to_slice, color=(0, 0, 255))  # Skips None

    #         # Post-pitch detected growing red (from pitch to impact)
    #         if i > pitch_idx and i <= impact_idx:
    #             # Full pre (all before i, but limited to non-None)
    #             pre_full_slice = self.positions_per_frame[:pitching_frame]
    #             frame = self._draw_trajectory_lines(frame, pre_full_slice, color=(0, 0, 255))

    #             # Connection from last pre to first post (if exist)
    #             if last_pre_pos and first_post_pos:
    #                 frame = self._draw_connection_line(frame, last_pre_pos, first_post_pos, color=(0, 0, 255))

    #             # Growing post up to i
    #             post_up_to_slice = self.positions_per_frame[pitching_frame:i+1]
    #             frame = self._draw_trajectory_lines(frame, post_up_to_slice, color=(0, 0, 255))

    #         # After impact: full red (pre + connection + full post) + static blue extension
    #         if i > impact_idx:
    #             # Full pre
    #             pre_full_slice = self.positions_per_frame[:pitching_frame]
    #             frame = self._draw_trajectory_lines(frame, pre_full_slice, color=(0, 0, 255))

    #             # Connection
    #             if last_pre_pos and first_post_pos:
    #                 frame = self._draw_connection_line(frame, last_pre_pos, first_post_pos, color=(0, 0, 255))

    #             # Full post up to impact
    #             post_full_slice = self.positions_per_frame[pitching_frame:impact_frame]
    #             frame = self._draw_trajectory_lines(frame, post_full_slice, color=(0, 0, 255))

    #             # Blue extension if below stump
    #             if self.has_ball_below_stump and y_limit is not None and self.impact_pos:
    #                 frame = self._draw_blue_extension(frame, self.impact_pos, y_limit)

    #         # Final frame: Set RESULT_FRAME and points (use impact_pos/PITCH_POINT from detection)
    #         if i == total_frames - 1:
    #             self.RESULT_FRAME = frame.copy()
    #             self.PITCH_BOUNCE = bool(self.PITCH_POINT)  # True if detected

    #         out.write(frame)

    #     out.release()

    # def render_video_with_trajectories(self, pitching_frame, impact_frame, y_limit=None):
    #     """
    #     Second pass: Renders the video with trajectory guidelines.
    #     FIXED: Use self.original_frames to limit growing trajectory to last confirmed YOLO detection <= current frame.
    #     - For pre growing (i <= pitch_idx): Find last_orig_pre = max(orig <= current_frame=i+1, or None); if exists, slice positions up to last_orig_pre (1-based, 0-based index last_orig_pre).
    #     - Draw smoothed line up to that point only (includes interp between previous originals, but stops at last confirmed).
    #     - For post growing (pitch < i <= impact): last_orig_post = max(orig <= i+1 in post range); slice pre full (up to pitch) + post up to last_orig_post.
    #     - Connection: Only if last pre orig and first post orig exist and i >= first post orig.
    #     - After impact: Full pre/post (all smoothed, as all "reached").
    #     - For early pitching=1: pre empty (no orig <=0), so no pre line until first orig.
    #     - _draw_trajectory_lines unchanged (draws given slice, skipping None).
    #     - Pre-compute last_pre/first_post now based on original_frames near boundaries.
    #     """
    #     total_frames = len(self.frames)
    #     frame_width, frame_height = self.frames[0].shape[1], self.frames[0].shape[0]
    #     fps = 30  # Assume or get from original

    #     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    #     out = cv2.VideoWriter(self.output_video_path, fourcc, fps, (frame_width, frame_height))

    #     # Pre-compute stump overlays (same for all frames)
    #     stump_img = cv2.imread(self.stump_img_path)
    #     stump_annotated = self.detect_and_draw_boxes_with_overlay(stump_img, stump_img, draw=True)
    #     for crop_path, coords in self.CROPS:
    #         cropped_img = cv2.imread(crop_path)
    #         self.overlay_image(stump_annotated, cropped_img, coords)

    #     # Compute seaming and split trajectories (non-None within ranges)
    #     self._compute_seaming_and_split_trajectories(pitching_frame, impact_frame)
    #     print("Seaming:", self.seaming)

    #     # 0-based indices
    #     pitch_idx = pitching_frame - 1
    #     impact_idx = impact_frame - 1

    #     # FIXED: Pre-compute originals in pre/post for boundary connections
    #     pre_originals = [f for f in self.original_frames if f < pitching_frame]
    #     post_originals = [f for f in self.original_frames if pitching_frame <= f <= impact_frame]
    #     last_pre_orig_frame = max(pre_originals) if pre_originals else None
    #     first_post_orig_frame = min(post_originals) if post_originals else None
    #     last_pre_pos = self.positions_per_frame[last_pre_orig_frame - 1][0] if last_pre_orig_frame and self.positions_per_frame[last_pre_orig_frame - 1] else None
    #     first_post_pos = self.positions_per_frame[first_post_orig_frame - 1][0] if first_post_orig_frame and self.positions_per_frame[first_post_orig_frame - 1] else None

    #     for i in range(total_frames):
    #         frame = self.frames[i].copy()
    #         current_frame_num = i + 1  # 1-based for orig comparison

    #         # Add stump overlays and polygon
    #         for crop_path, coords in self.CROPS:
    #             cropped_img = cv2.imread(crop_path)
    #             self.overlay_image(frame, cropped_img, coords)
    #         if len(self.DETECTED_BOXES) == 2:
    #             frame = self.detect_and_draw_boxes_with_overlay(frame, stump_img, draw=True)

    #         # FIXED: Pre-pitch growing red: up to last original <= current_frame_num
    #         if i <= pitch_idx:
    #             pre_origs_up_to_now = [f for f in pre_originals if f <= current_frame_num]
    #             if pre_origs_up_to_now:
    #                 last_pre_up_to = max(pre_origs_up_to_now)
    #                 pre_up_to_idx = last_pre_up_to - 1  # 0-based slice end
    #                 pre_up_to_slice = self.positions_per_frame[:pre_up_to_idx + 1]
    #                 frame = self._draw_trajectory_lines(frame, pre_up_to_slice, color=(0, 0, 255))  # Up to confirmed orig
    #             # Else: No originals yet, no draw

    #         # FIXED: Post-pitch detected growing red (from pitch to impact)
    #         if i > pitch_idx and i <= impact_idx:
    #             # Full pre up to last pre orig (all confirmed by now, as i > pitch)
    #             if pre_originals:
    #                 full_pre_up_to = max(pre_originals)
    #                 full_pre_idx = full_pre_up_to - 1
    #                 pre_full_slice = self.positions_per_frame[:full_pre_idx + 1]
    #                 frame = self._draw_trajectory_lines(frame, pre_full_slice, color=(0, 0, 255))

    #                 # Connection only if i >= first_post_orig_frame and last_pre/first_post exist
    #                 if first_post_orig_frame and current_frame_num >= first_post_orig_frame and last_pre_pos and first_post_pos:
    #                     frame = self._draw_connection_line(frame, last_pre_pos, first_post_pos, color=(0, 0, 255))

    #             # Growing post up to last post orig <= current_frame_num
    #             post_origs_up_to_now = [f for f in post_originals if f <= current_frame_num]
    #             if post_origs_up_to_now:
    #                 last_post_up_to = max(post_origs_up_to_now)
    #                 post_up_to_idx = last_post_up_to - 1
    #                 post_up_to_slice = self.positions_per_frame[pitching_frame : post_up_to_idx + 1]
    #                 frame = self._draw_trajectory_lines(frame, post_up_to_slice, color=(0, 0, 255))  # From pitch onwards
    #             # Else: No post orig yet, no post draw

    #         # FIXED: After impact: full red (pre + connection + full post) + static blue extension
    #         if i > impact_idx:
    #             # Full pre (all confirmed)
    #             if pre_originals:
    #                 full_pre_up_to = max(pre_originals)
    #                 full_pre_idx = full_pre_up_to - 1
    #                 pre_full_slice = self.positions_per_frame[:full_pre_idx + 1]
    #                 frame = self._draw_trajectory_lines(frame, pre_full_slice, color=(0, 0, 255))

    #                 # Connection (all post confirmed)
    #                 if first_post_orig_frame and last_pre_pos and first_post_pos:
    #                     frame = self._draw_connection_line(frame, last_pre_pos, first_post_pos, color=(0, 0, 255))

    #             # Full post up to impact (all smoothed between originals)
    #             if post_originals:
    #                 full_post_up_to = max(post_originals)
    #                 full_post_idx = full_post_up_to - 1
    #                 post_full_slice = self.positions_per_frame[pitching_frame : full_post_idx + 1]
    #                 frame = self._draw_trajectory_lines(frame, post_full_slice, color=(0, 0, 255))

    #             # Blue extension if below stump
    #             if self.has_ball_below_stump and y_limit is not None and self.impact_pos:
    #                 frame = self._draw_blue_extension(frame, self.impact_pos, y_limit)

    #         # Final frame: Set RESULT_FRAME and points (use impact_pos/PITCH_POINT from detection)
    #         if i == total_frames - 1:
    #             self.RESULT_FRAME = frame.copy()
    #             self.PITCH_BOUNCE = bool(self.PITCH_POINT)  # True if detected

    #         out.write(frame)

    #     out.release()

    def render_video_with_trajectories(self, pitching_frame, impact_frame, y_limit=None):
        """
        Second pass: Renders the video with trajectory guidelines.
        FIXED: Handle full toss (pitching_frame=None): treat all as growing pre up to impact_idx (no connection/post), blue from impact if applicable.
        - If pitching_frame is None: pitch_idx = impact_idx (grow from 0 to current <= impact), no post draws, full = all up to impact.
        - Use self.original_frames to limit growing trajectory to last confirmed YOLO detection <= current frame i+1.
        - For pre growing (i <= pitch_idx): Find last_orig_pre = max(orig <= current_frame_num=i+1, or None); if exists, slice positions up to last_orig_pre (1-based, 0-based index last_orig_pre).
        - Draw smoothed line up to that point only (includes interp between previous originals, but stops at last confirmed).
        - For post growing (pitch < i <= impact): last_orig_post = max(orig <= i+1 in post range); slice pre full (up to pitch) + post up to last_orig_post.
        - Connection: Only if i >= first_post_orig_frame and last_pre/first_post exist.
        - After impact: Full pre/post (all smoothed between originals, as all "reached").
        - For early pitching=1: pre empty (no orig <=0), so no pre line until first orig.
        - _draw_trajectory_lines unchanged (draws given slice, skipping None if any).
        - Pre-compute last_pre/first_post now based on original_frames near boundaries.
        """
        total_frames = len(self.frames)
        frame_width, frame_height = self.frames[0].shape[1], self.frames[0].shape[0]
        fps = 30  # Assume or get from original

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.output_video_path, fourcc, fps, (frame_width, frame_height))

        # Pre-compute stump overlays (same for all frames)
        stump_img = cv2.imread(self.stump_img_path)
        stump_annotated = self.detect_and_draw_boxes_with_overlay(stump_img, stump_img, draw=True)
        for crop_path, coords in self.CROPS:
            cropped_img = cv2.imread(crop_path)
            self.overlay_image(stump_annotated, cropped_img, coords)

        # FIXED: Split and seaming for full toss (pitching None: pre=all to impact, post=[])
        self._compute_seaming_and_split_trajectories(pitching_frame, impact_frame)
        print("Seaming:", self.seaming)

        # FIXED: Handle full toss: set pitch_idx = -1 (no pre limit), impact_idx as is
        pitch_idx = pitching_frame - 1 if pitching_frame else -1
        impact_idx = impact_frame - 1

        # FIXED: Pre-compute originals in pre/post for boundary connections
        pre_originals = [f for f in self.original_frames if (pitching_frame is None or f < pitching_frame)]
        post_originals = [f for f in self.original_frames if (pitching_frame is None or pitching_frame <= f <= impact_frame)]
        last_pre_orig_frame = max(pre_originals) if pre_originals else None
        first_post_orig_frame = min(post_originals) if post_originals else None
        last_pre_pos = self.positions_per_frame[last_pre_orig_frame - 1][0] if last_pre_orig_frame and self.positions_per_frame[last_pre_orig_frame - 1] else None
        first_post_pos = self.positions_per_frame[first_post_orig_frame - 1][0] if first_post_orig_frame and self.positions_per_frame[first_post_orig_frame - 1] else None

        for i in range(total_frames):
            frame = self.frames[i].copy()
            current_frame_num = i + 1  # 1-based for orig comparison

            # Add stump overlays and polygon
            for crop_path, coords in self.CROPS:
                cropped_img = cv2.imread(crop_path)
                self.overlay_image(frame, cropped_img, coords)
            if len(self.DETECTED_BOXES) == 2:
                frame = self.detect_and_draw_boxes_with_overlay(frame, stump_img, draw=True)

            # FIXED: Pre-pitch growing red: up to last original <= current_frame_num
            if pitch_idx != -1 and i <= pitch_idx:  # Normal: pre growth
                pre_origs_up_to_now = [f for f in pre_originals if f <= current_frame_num]
                if pre_origs_up_to_now:
                    last_pre_up_to = max(pre_origs_up_to_now)
                    pre_up_to_idx = last_pre_up_to - 1  # 0-based slice end
                    pre_up_to_slice = self.positions_per_frame[:pre_up_to_idx + 1]
                    frame = self._draw_trajectory_lines(frame, pre_up_to_slice, color=(0, 0, 255))  # Up to confirmed orig
                # Else: No originals yet, no draw

            # FIXED: Post-pitch detected growing red (from pitch to impact)
            if (pitch_idx != -1 and i > pitch_idx and i <= impact_idx) or (pitch_idx == -1 and i <= impact_idx):  # Normal post or full toss growth
                # Full pre (all confirmed by now, as i > pitch or full toss)
                if pre_originals:
                    full_pre_up_to = max(pre_originals)
                    full_pre_idx = full_pre_up_to - 1
                    pre_full_slice = self.positions_per_frame[:full_pre_idx + 1]
                    frame = self._draw_trajectory_lines(frame, pre_full_slice, color=(0, 0, 255))

                    # Connection only if not full toss, i >= first_post_orig_frame and last_pre/first_post exist
                    if pitch_idx != -1 and first_post_orig_frame and current_frame_num >= first_post_orig_frame and last_pre_pos and first_post_pos:
                        frame = self._draw_connection_line(frame, last_pre_pos, first_post_pos, color=(0, 0, 255))

                # Growing post up to last post orig <= current_frame_num (or all for full toss)
                post_origs_up_to_now = [f for f in post_originals if f <= current_frame_num]
                if post_origs_up_to_now:
                    last_post_up_to = max(post_origs_up_to_now)
                    post_up_to_idx = last_post_up_to - 1
                    post_up_to_slice = self.positions_per_frame[pitch_idx + 1 : post_up_to_idx + 1] if pitch_idx != -1 else self.positions_per_frame[:post_up_to_idx + 1]
                    frame = self._draw_trajectory_lines(frame, post_up_to_slice, color=(0, 0, 255))  # From pitch onwards or from start for full toss
                # Else: No post orig yet, no post draw

            # FIXED: After impact: full red (pre + connection + full post) + static blue extension (for full toss: full growth + blue if below)
            if i > impact_idx:
                # Full pre (all confirmed)
                if pre_originals:
                    full_pre_up_to = max(pre_originals)
                    full_pre_idx = full_pre_up_to - 1
                    pre_full_slice = self.positions_per_frame[:full_pre_idx + 1]
                    frame = self._draw_trajectory_lines(frame, pre_full_slice, color=(0, 0, 255))

                    # Connection (not for full toss)
                    if pitch_idx != -1 and first_post_orig_frame and last_pre_pos and first_post_pos:
                        frame = self._draw_connection_line(frame, last_pre_pos, first_post_pos, color=(0, 0, 255))

                # Full post up to impact (all smoothed between originals, as all "reached") or full for full toss
                if post_originals or pitch_idx == -1:
                    full_post_up_to = max(post_originals) if post_originals else impact_frame
                    full_post_idx = full_post_up_to - 1
                    post_full_slice = self.positions_per_frame[pitch_idx + 1 : full_post_idx + 1] if pitch_idx != -1 else self.positions_per_frame[:full_post_idx + 1]
                    frame = self._draw_trajectory_lines(frame, post_full_slice, color=(0, 0, 255))

                # Blue extension if below stump
                if self.has_ball_below_stump and y_limit is not None and self.impact_pos:
                    frame = self._draw_blue_extension(frame, self.impact_pos, y_limit)

            # Final frame: Set RESULT_FRAME and points (use impact_pos/PITCH_POINT from detection)
            if i == total_frames - 1:
                self.RESULT_FRAME = frame.copy()
                self.PITCH_BOUNCE = bool(self.PITCH_POINT)  # True if detected

            out.write(frame)

        out.release()

    # def render_video_with_trajectories(self, pitching_frame, impact_frame, y_limit=None):
    #     """
    #     Second pass: Renders the video with trajectory guidelines.
    #     - Red lines for pre-pitch (growing until pitch).
    #     - Red lines for post-pitch detected up to impact (growing until impact).
    #     - Connection in red.
    #     - After impact, full red trajectory + blue extension from impact to hitting (static).
    #     - No red after impact; only predicted blue.
    #     FIXED: Now works with full sequences including None/empty, so slicing [:i+1] aligns exactly with frame indices.
    #     - _draw_trajectory_lines already skips lines where prev/curr is None or empty (no change needed).
    #     - Connection: Only if last pre and first post non-None.
    #     - Full draws post-impact: Iterates full lists, skipping None in connections.
    #     """
    #     total_frames = len(self.frames)
    #     frame_width, frame_height = self.frames[0].shape[1], self.frames[0].shape[0]
    #     fps = 30  # Assume or get from original

    #     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    #     out = cv2.VideoWriter(self.output_video_path, fourcc, fps, (frame_width, frame_height))

    #     # Pre-compute stump overlays (same for all frames)
    #     stump_img = cv2.imread(self.stump_img_path)
    #     stump_annotated = self.detect_and_draw_boxes_with_overlay(stump_img, stump_img, draw=True)
    #     for crop_path, coords in self.CROPS:
    #         cropped_img = cv2.imread(crop_path)
    #         self.overlay_image(stump_annotated, cropped_img, coords)

    #     # Compute seaming and split trajectories up to impact (now includes None)
    #     self._compute_seaming_and_split_trajectories(pitching_frame, impact_frame)
    #     print("Seaming:", self.seaming)
    #     print("Pre positions length (incl. None):", len(self.pre_positions))
    #     print("Post detected positions length (incl. None):", len(self.post_detected_positions))
    #     print("Non-None post count:", len([p for p in self.post_detected_positions if p]))

    #     # 0-based indices (pitching_frame/impact_frame are 1-based)
    #     pitch_idx = pitching_frame - 1
    #     impact_idx = impact_frame - 1

    #     # FIXED: Get first/last non-None for connection (pre-compute for efficiency)
    #     last_pre_pos = None
    #     for pos in reversed(self.pre_positions):
    #         if pos and pos[0]:  # Non-None and has position
    #             last_pre_pos = pos[0]
    #             break
    #     first_post_pos = None
    #     for pos in self.post_detected_positions:
    #         if pos and pos[0]:
    #             first_post_pos = pos[0]
    #             break

    #     for i in range(total_frames):
    #         frame = self.frames[i].copy()

    #         # Add stump overlays and polygon
    #         for crop_path, coords in self.CROPS:
    #             cropped_img = cv2.imread(crop_path)
    #             self.overlay_image(frame, cropped_img, coords)
    #         if len(self.DETECTED_BOXES) == 2:
    #             frame = self.detect_and_draw_boxes_with_overlay(frame, stump_img, draw=True)

    #         # Pre-pitch growing red (up to pitch frame; slice includes up to i)
    #         if i < pitch_idx:  # FIXED: Strict < pitch_idx for pre-only growth (pitch frame shows full pre)
    #             pre_up_to = self.pre_positions[:i+1]
    #             if pre_up_to:
    #                 frame = self._draw_trajectory_lines(frame, pre_up_to, color=(0, 0, 255))  # red
    #         elif i == pitch_idx:
    #             # On pitch frame: Full pre red
    #             if self.pre_positions:
    #                 frame = self._draw_trajectory_lines(frame, self.pre_positions, color=(0, 0, 255))

    #         # Post-pitch detected growing red (from after pitch to impact)
    #         if i > pitch_idx and i <= impact_idx:
    #             # Full pre red (static)
    #             if self.pre_positions:
    #                 frame = self._draw_trajectory_lines(frame, self.pre_positions, color=(0, 0, 255))

    #             # Connection from last pre to first post (red, if both exist)
    #             if last_pre_pos and first_post_pos:
    #                 frame = self._draw_connection_line(frame, last_pre_pos, first_post_pos, color=(0, 0, 255))

    #             # Growing post detected up to current frame
    #             # FIXED: Slice from start of post to current relative index
    #             post_start_idx = len(self.pre_positions)  # Absolute frame index for post start
    #             rel_post_idx = i - post_start_idx
    #             post_up_to = self.post_detected_positions[:min(rel_post_idx + 1, len(self.post_detected_positions))]
    #             if post_up_to:
    #                 frame = self._draw_trajectory_lines(frame, post_up_to, color=(0, 0, 255))

    #         # After impact: full red (pre + connection + full post detected up to impact) + static blue extension
    #         if i > impact_idx:
    #             # Full pre red
    #             if self.pre_positions:
    #                 frame = self._draw_trajectory_lines(frame, self.pre_positions, color=(0, 0, 255))

    #             # Connection red
    #             if last_pre_pos and first_post_pos:
    #                 frame = self._draw_connection_line(frame, last_pre_pos, first_post_pos, color=(0, 0, 255))

    #             # Full post detected red (up to impact, including skips)
    #             if self.post_detected_positions:
    #                 frame = self._draw_trajectory_lines(frame, self.post_detected_positions, color=(0, 0, 255))

    #             # Blue extension if below stump
    #             if self.has_ball_below_stump and y_limit is not None and self.impact_pos:
    #                 frame = self._draw_blue_extension(frame, self.impact_pos, y_limit)

    #         # Final frame: Set RESULT_FRAME and points
    #         if i == total_frames - 1:
    #             self.RESULT_FRAME = frame.copy()
    #             # FIXED: Use non-None last for points
    #             non_none_pre = [p for p in self.pre_positions if p and p[0]]
    #             non_none_post = [p for p in self.post_detected_positions if p and p[0]]
    #             if non_none_pre:
    #                 self.PITCH_POINT = non_none_pre[-1][0]  # Last detected pre as apex
    #                 self.PITCH_BOUNCE = True
    #             if self.impact_pos:
    #                 self.IMPACT_POINT = self.impact_pos

    #         out.write(frame)

    #     out.release()
    # def render_video_with_trajectories(self, pitching_frame, impact_frame, y_limit=None):
    #     """
    #     Second pass: Renders the video with trajectory guidelines.
    #     - Red lines for pre-pitch (growing until pitch).
    #     - Red lines for post-pitch detected up to impact (growing until impact).
    #     - Connection in red.
    #     - After impact, full red trajectory + blue extension from impact to hitting (static).
    #     - No red after impact; only predicted blue.
    #     FIXED: Interpolation fills all frames, so no None/empty handling needed.
    #     - Direct slicing for growth ([:i+1] connects continuously via spline).
    #     - Pre-compute last_pre/first_post (direct last/first now).
    #     - _draw_trajectory_lines connects all consecutive (smooth curve from interp).
    #     - Simplified checks (assume pos lists non-empty).
    #     """
    #     total_frames = len(self.frames)
    #     frame_width, frame_height = self.frames[0].shape[1], self.frames[0].shape[0]
    #     fps = 30  # Assume or get from original

    #     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    #     out = cv2.VideoWriter(self.output_video_path, fourcc, fps, (frame_width, frame_height))

    #     # Pre-compute stump overlays (same for all frames)
    #     stump_img = cv2.imread(self.stump_img_path)
    #     stump_annotated = self.detect_and_draw_boxes_with_overlay(stump_img, stump_img, draw=True)
    #     for crop_path, coords in self.CROPS:
    #         cropped_img = cv2.imread(crop_path)
    #         self.overlay_image(stump_annotated, cropped_img, coords)

    #     # Compute seaming and split trajectories (now continuous)
    #     self._compute_seaming_and_split_trajectories(pitching_frame, impact_frame)
    #     print("Seaming:", self.seaming)

    #     # 0-based indices (pitching_frame/impact_frame are 1-based)
    #     pitch_idx = pitching_frame - 1
    #     impact_idx = impact_frame - 1

    #     # FIXED: Direct last_pre/first_post (no search needed)
    #     last_pre_pos = self.pre_positions[-1][0] if self.pre_positions else None
    #     first_post_pos = self.post_detected_positions[0][0] if self.post_detected_positions else None

    #     for i in range(total_frames):
    #         frame = self.frames[i].copy()

    #         # Add stump overlays and polygon
    #         for crop_path, coords in self.CROPS:
    #             cropped_img = cv2.imread(crop_path)
    #             self.overlay_image(frame, cropped_img, coords)
    #         if len(self.DETECTED_BOXES) == 2:
    #             frame = self.detect_and_draw_boxes_with_overlay(frame, stump_img, draw=True)

    #         # Pre-pitch growing red (up to pitch frame)
    #         if i <= pitch_idx:
    #             pre_up_to = self.pre_positions[:i+1]
    #             frame = self._draw_trajectory_lines(frame, pre_up_to, color=(0, 0, 255))  # red, continuous

    #         # Post-pitch detected growing red (from pitch to impact)
    #         if i > pitch_idx and i <= impact_idx:
    #             # Full pre red
    #             frame = self._draw_trajectory_lines(frame, self.pre_positions, color=(0, 0, 255))

    #             # Connection from last pre to first post (red)
    #             if last_pre_pos and first_post_pos:
    #                 frame = self._draw_connection_line(frame, last_pre_pos, first_post_pos, color=(0, 0, 255))

    #             # Growing post detected up to current (relative slice)
    #             post_start_idx = pitching_frame  # 0-based start of post
    #             rel_post_idx = i - post_start_idx
    #             post_up_to = self.post_detected_positions[:min(rel_post_idx + 1, len(self.post_detected_positions))]
    #             frame = self._draw_trajectory_lines(frame, post_up_to, color=(0, 0, 255))

    #         # After impact: full red (pre + connection + full post detected) + static blue extension
    #         if i > impact_idx:
    #             # Full pre red
    #             frame = self._draw_trajectory_lines(frame, self.pre_positions, color=(0, 0, 255))

    #             # Connection red
    #             if last_pre_pos and first_post_pos:
    #                 frame = self._draw_connection_line(frame, last_pre_pos, first_post_pos, color=(0, 0, 255))

    #             # Full post detected red
    #             frame = self._draw_trajectory_lines(frame, self.post_detected_positions, color=(0, 0, 255))

    #             # Blue extension if below stump
    #             if self.has_ball_below_stump and y_limit is not None and self.impact_pos:
    #                 frame = self._draw_blue_extension(frame, self.impact_pos, y_limit)

    #         # Final frame: Set RESULT_FRAME and points
    #         if i == total_frames - 1:
    #             self.RESULT_FRAME = frame.copy()
    #             if self.pre_positions:
    #                 self.PITCH_POINT = self.pre_positions[-1][0]  # Last pre (interpolated apex)
    #                 self.PITCH_BOUNCE = True
    #             if self.impact_pos:
    #                 self.IMPACT_POINT = self.impact_pos

    #         out.write(frame)

    #     out.release()

    # def process_video(self):
    #     """
    #     Orchestrates data collection and rendering post-detection.
    #     """
    #     # First pass: Collect data without drawing
    #     total_frames = self._collect_data_from_video(draw_bboxes=False)  # Set True if want bboxes in output

    #     if len(self.ball_detections_df) < 3:
    #         return (False, "Insufficient ball detections")

    #     # FIXED: Validate DETECTED_BOXES before proceeding
    #     if len(self.DETECTED_BOXES) != 2 or len(self.DETECTED_BOXES[0]) != 4 or len(self.DETECTED_BOXES[1]) != 4:
    #         print("Warning: Invalid stump detection. DETECTED_BOXES:", self.DETECTED_BOXES)
    #         return (False, "Stump detection failed")

    #     # Detect pitching and impact
    #     detection_result = detect_pitch_and_impact(
    #         self.ball_detections_df, 
    #         min_decrease_frames=1, 
    #         vel_win=5, 
    #         prom_mult=1.0, 
    #         scale_method='mad',
    #         use_second_candidate=False  # Adjust as needed
    #     )
        
    #     pitching_frame = detection_result['pitching_frame']
    #     impact_frame = detection_result['impact_frame']
    #     is_full_toss = detection_result['is_full_toss']
    #     dynamic_threshold = detection_result['dynamic_threshold']
        
    #     self.PITCH_FRAME = pitching_frame
    #     self.IMPACT_FRAME = impact_frame
    #     self.HITTING_FRAME = impact_frame + 1 if impact_frame else 0
    #     self.FULL_TOSS_FLAG = is_full_toss
    #     if pitching_frame is None or impact_frame is None:
    #         return (False, "Pitching or impact not detected")
        
    #     print(f"Detected: Pitching frame {pitching_frame}, Impact frame {impact_frame}, Full toss: {is_full_toss}, Threshold: {dynamic_threshold}")

    #     # Find pitch and impact points (for fallback)
    #     pitch_row = self.ball_detections_df[self.ball_detections_df['frame'] == pitching_frame]
    #     impact_row = self.ball_detections_df[self.ball_detections_df['frame'] == impact_frame]
        
    #     if not pitch_row.empty:
    #         self.PITCH_POINT = (int(pitch_row.iloc[0]['cx']), int(pitch_row.iloc[0]['cy']))
    #     if not impact_row.empty:
    #         self.IMPACT_POINT = (int(impact_row.iloc[0]['cx']), int(impact_row.iloc[0]['cy']))

    #     # Compute y_limit for extension
    #     y_limit = None
    #     if self.PITCH_POINT and self.DETECTED_BOXES:
    #         _, y_limit = self.prediction_extention_point(self.DETECTED_BOXES, self.frames[-1].copy(), self.PITCH_POINT)
    #         print("Computed y_limit:", y_limit)

    #     # Second pass: Render with trajectories
    #     self.render_video_with_trajectories(pitching_frame, impact_frame, y_limit)

    #     if not self.PITCH_BOUNCE or not self.post_detected_positions:
    #         return (False, "Pitch Bounce not detected")

    #     # Compute temp for seaming deviation (as in original, on post_detected)
    #     temp = []
    #     prev = 0
    #     for pos in self.post_detected_positions:
    #         if pos:
    #             curr_x = pos[0][0]
    #             if prev != 0:
    #                 temp.append(abs(prev - curr_x))
    #             prev = curr_x
    #     # print("temp", temp)

    #     return (True, "successfully done")
    # def process_video(self):
    #     """
    #     Orchestrates data collection and rendering post-detection.
    #     FIXED: Minor updates for new splitting (print non-None counts); adjust checks for non-None post.
    #     - PITCH_BOUNCE now True if any pre detected.
    #     - Return success if trajectories split (even with skips).
    #     """
    #     # First pass: Collect data without drawing
    #     total_frames = self._collect_data_from_video(draw_bboxes=False)  # Set True if want bboxes in output

    #     if len(self.ball_detections_df) < 3:
    #         return (False, "Insufficient ball detections")

    #     # FIXED: Validate DETECTED_BOXES before proceeding
    #     if len(self.DETECTED_BOXES) != 2 or len(self.DETECTED_BOXES[0]) != 4 or len(self.DETECTED_BOXES[1]) != 4:
    #         print("Warning: Invalid stump detection. DETECTED_BOXES:", self.DETECTED_BOXES)
    #         return (False, "Stump detection failed")

    #     # Detect pitching and impact
    #     detection_result = detect_pitch_and_impact(
    #         self.ball_detections_df, 
    #         min_decrease_frames=1, 
    #         vel_win=5, 
    #         prom_mult=1.0, 
    #         scale_method='mad',
    #         use_second_candidate=False  # Adjust as needed
    #     )
        
    #     pitching_frame = detection_result['pitching_frame']
    #     impact_frame = detection_result['impact_frame']
    #     is_full_toss = detection_result['is_full_toss']
    #     dynamic_threshold = detection_result['dynamic_threshold']
        
    #     self.PITCH_FRAME = pitching_frame
    #     self.IMPACT_FRAME = impact_frame
    #     self.HITTING_FRAME = impact_frame + 1 if impact_frame else 0
    #     self.FULL_TOSS_FLAG = is_full_toss
    #     if pitching_frame is None or impact_frame is None:
    #         return (False, "Pitching or impact not detected")
        
    #     print(f"Detected: Pitching frame {pitching_frame}, Impact frame {impact_frame}, Full toss: {is_full_toss}, Threshold: {dynamic_threshold}")

    #     # Find pitch and impact points (for fallback, using DF for exact frames)
    #     pitch_row = self.ball_detections_df[self.ball_detections_df['frame'] == pitching_frame]
    #     impact_row = self.ball_detections_df[self.ball_detections_df['frame'] == impact_frame]
        
    #     if not pitch_row.empty:
    #         self.PITCH_POINT = (int(pitch_row.iloc[0]['cx']), int(pitch_row.iloc[0]['cy']))
    #     if not impact_row.empty:
    #         self.IMPACT_POINT = (int(impact_row.iloc[0]['cx']), int(impact_row.iloc[0]['cy']))

    #     # Compute y_limit for extension
    #     y_limit = None
    #     if self.PITCH_POINT and self.DETECTED_BOXES:
    #         _, y_limit = self.prediction_extention_point(self.DETECTED_BOXES, self.frames[-1].copy(), self.PITCH_POINT)
    #         print("Computed y_limit:", y_limit)

    #     # Second pass: Render with trajectories
    #     self.render_video_with_trajectories(pitching_frame, impact_frame, y_limit)

    #     # FIXED: Success if PITCH_BOUNCE (pre detected) and post sequence exists (even if sparse)
    #     non_none_post = [p for p in self.post_detected_positions if p and p[0]]
    #     if not self.PITCH_BOUNCE or len(self.post_detected_positions) == 0:
    #         return (False, "Pitch Bounce or post trajectory not detected")

    #     # Compute temp for seaming deviation (as in original, on non-None post)
    #     temp = []
    #     prev = 0
    #     for pos in non_none_post:
    #         if pos:
    #             curr_x = pos[0][0]
    #             if prev != 0:
    #                 temp.append(abs(prev - curr_x))
    #             prev = curr_x
    #     print("temp", temp)

    #     return (True, "successfully done")

    # def process_video(self):
    #     """
    #     Orchestrates data collection and rendering post-detection.
    #     FIXED: After collecting detections, interpolate missing cx/cy using spline on full frame DataFrame.
    #     - Merges with full frames to create df_full with NaNs for missing detections.
    #     - Applies spline interpolation (order=2) for smooth trajectory filling.
    #     - Follows with ffill/bfill to handle boundary NaNs (e.g., start/end gaps).
    #     - Rebuilds positions_per_frame from interpolated df_full (no None if filled).
    #     - Drops any remaining NaN rows post-interp for clean positions.
    #     - Ensures at least some detections before interp; otherwise fails early.
    #     """
    #     # First pass: Collect data without drawing
    #     total_frames = self._collect_data_from_video(draw_bboxes=False)  # Set True if want bboxes in output

    #     if len(self.ball_detections_df) < 3:
    #         return (False, "Insufficient ball detections")

    #     # FIXED: Validate DETECTED_BOXES before proceeding
    #     if len(self.DETECTED_BOXES) != 2 or len(self.DETECTED_BOXES[0]) != 4 or len(self.DETECTED_BOXES[1]) != 4:
    #         print("Warning: Invalid stump detection. DETECTED_BOXES:", self.DETECTED_BOXES)
    #         return (False, "Stump detection failed")

    #     # FIXED: Interpolate trajectories to fill missing detections
    #     # Create full frame DataFrame
    #     full_frames = pd.DataFrame({'frame': range(1, total_frames + 1)})
    #     df_full = full_frames.merge(self.ball_detections_df[['frame', 'cx', 'cy']], on='frame', how='left')
        
    #     # Spline interpolate (requires at least 3 points; order=2 for quadratic)
    #     if len(df_full.dropna(subset=['cx', 'cy'])) >= 3:
    #         df_full['cx'] = df_full['cx'].interpolate(method='spline', order=2)
    #         df_full['cy'] = df_full['cy'].interpolate(method='spline', order=2)
    #         # Handle boundary NaNs with forward/backward fill
    #         df_full['cx'] = df_full['cx'].ffill().bfill()
    #         df_full['cy'] = df_full['cy'].ffill().bfill()
    #     else:
    #         # Fallback: linear if insufficient points for spline
    #         df_full['cx'] = df_full['cx'].interpolate(method='linear').ffill().bfill()
    #         df_full['cy'] = df_full['cy'].interpolate(method='linear').ffill().bfill()

    #     # FIXED: Rebuild positions_per_frame from interpolated df_full (no None)
    #     self.positions_per_frame = []
    #     self.ball_detections_df = df_full.dropna(subset=['cx', 'cy']).copy()  # Update DF to interpolated (clean)
    #     for _, row in df_full.iterrows():
    #         if pd.notna(row['cx']) and pd.notna(row['cy']):
    #             self.positions_per_frame.append([(int(row['cx']), int(row['cy']))])  # List with one position
    #         else:
    #             self.positions_per_frame.append([])  # Empty if still NaN (rare after fill)

    #     print(f"Interpolated: Original detections {len(self.ball_detections_df) - len(df_full.dropna())} filled, total frames {total_frames}")

    #     # Detect pitching and impact (now on interpolated DF; smoother peaks)
    #     detection_result = detect_pitch_and_impact(
    #         self.ball_detections_df, 
    #         min_decrease_frames=1, 
    #         vel_win=5, 
    #         prom_mult=1.0, 
    #         scale_method='mad',
    #         use_second_candidate=False  # Adjust as needed
    #     )
        
    #     pitching_frame = detection_result['pitching_frame']
    #     impact_frame = detection_result['impact_frame']
    #     is_full_toss = detection_result['is_full_toss']
    #     dynamic_threshold = detection_result['dynamic_threshold']
    #     self.PITCH_FRAME = pitching_frame
    #     self.IMPACT_FRAME = impact_frame
    #     self.HITTING_FRAME = impact_frame + 1 if impact_frame else 0
    #     self.FULL_TOSS_FLAG = is_full_toss
    #     if pitching_frame is None or impact_frame is None:
    #         return (False, "Pitching or impact not detected")
        
    #     print(f"Detected: Pitching frame {pitching_frame}, Impact frame {impact_frame}, Full toss: {is_full_toss}, Threshold: {dynamic_threshold}")

    #     # Find pitch and impact points (for fallback, using interpolated DF)
    #     pitch_row = self.ball_detections_df[self.ball_detections_df['frame'] == pitching_frame]
    #     impact_row = self.ball_detections_df[self.ball_detections_df['frame'] == impact_frame]
        
    #     if not pitch_row.empty:
    #         self.PITCH_POINT = (int(pitch_row.iloc[0]['cx']), int(pitch_row.iloc[0]['cy']))
    #     if not impact_row.empty:
    #         self.IMPACT_POINT = (int(impact_row.iloc[0]['cx']), int(impact_row.iloc[0]['cy']))

    #     # Compute y_limit for extension
    #     y_limit = None
    #     if self.PITCH_POINT and self.DETECTED_BOXES:
    #         _, y_limit = self.prediction_extention_point(self.DETECTED_BOXES, self.frames[-1].copy(), self.PITCH_POINT)
    #         print("Computed y_limit:", y_limit)

    #     # Second pass: Render with trajectories (now continuous, no None)
    #     self.render_video_with_trajectories(pitching_frame, impact_frame, y_limit)

    #     # FIXED: Success if interpolated trajectories exist (PITCH_BOUNCE if pre length >0)
    #     if len(self.pre_positions) == 0 or len(self.post_detected_positions) == 0:
    #         return (False, "Pitch Bounce or post trajectory not detected")

    #     # Compute temp for seaming deviation (on full interpolated post)
    #     temp = []
    #     prev = 0
    #     for pos in self.post_detected_positions:
    #         if pos:  # Should always be true now
    #             curr_x = pos[0][0]
    #             if prev != 0:
    #                 temp.append(abs(prev - curr_x))
    #             prev = curr_x
    #     print("temp", temp)

    #     return (True, "successfully done")


    # def process_video(self):
    #     """
    #     Orchestrates data collection and rendering post-detection.
    #     FIXED: Include 'method' in merge to preserve column; fill NaN 'method' with 'YOLO' post-interp for detection.
    #     - Adjust print to accurately report gaps filled (total - original detections).
    #     - After interp/ffill/bfill, all cx/cy filled; set method='YOLO' for interpolated rows so detect_pitch_and_impact uses full smooth DF.
    #     - Rebuild positions_per_frame for all frames (no empty post-interp).
    #     """
    #     # First pass: Collect data without drawing
    #     total_frames = self._collect_data_from_video(draw_bboxes=False)  # Set True if want bboxes in output

    #     if len(self.ball_detections_df) < 3:
    #         return (False, "Insufficient ball detections")

    #     # FIXED: Validate DETECTED_BOXES before proceeding
    #     if len(self.DETECTED_BOXES) != 2 or len(self.DETECTED_BOXES[0]) != 4 or len(self.DETECTED_BOXES[1]) != 4:
    #         print("Warning: Invalid stump detection. DETECTED_BOXES:", self.DETECTED_BOXES)
    #         return (False, "Stump detection failed")

    #     # FIXED: Interpolate trajectories to fill missing detections
    #     # Create full frame DataFrame
    #     num_original = len(self.ball_detections_df)
    #     full_frames = pd.DataFrame({'frame': range(1, total_frames + 1)})
    #     df_full = full_frames.merge(self.ball_detections_df[['frame', 'cx', 'cy', 'method']], on='frame', how='left')
    #     df_full.to_csv("df_full_before.csv", index=False)
    #     # Spline interpolate (requires at least 3 points; order=2 for quadratic)
    #     if num_original >= 3:
    #         df_full['cx'] = df_full['cx'].interpolate(method='spline', order=2)
    #         df_full['cy'] = df_full['cy'].interpolate(method='spline', order=2)
    #         # Handle boundary NaNs with forward/backward fill
    #         df_full['cx'] = df_full['cx'].ffill().bfill()
    #         df_full['cy'] = df_full['cy'].ffill().bfill()
    #     else:
    #         # Fallback: linear if insufficient points for spline
    #         df_full['cx'] = df_full['cx'].interpolate(method='linear').ffill().bfill()
    #         df_full['cy'] = df_full['cy'].interpolate(method='linear').ffill().bfill()
        

    #     # FIXED: Fill 'method' NaNs with 'YOLO' for interpolated rows (allows full DF in detection)
    #     df_full['method'] = df_full['method'].fillna('YOLO')
    #     df_full.to_csv("df_full_after.csv", index=False)
    #     # print(df_full)
    #     # FIXED: Rebuild positions_per_frame from interpolated df_full (one position per frame)
    #     self.positions_per_frame = []
    #     self.ball_detections_df = df_full.copy()  # Update DF to full interpolated (no dropna needed)
    #     num_filled = total_frames - num_original
    #     print(f"Interpolated: {num_filled} gaps filled, original {num_original}, total frames {total_frames}")

    #     for _, row in df_full.iterrows():
    #         self.positions_per_frame.append([(int(row['cx']), int(row['cy']))])  # Always non-empty

    #     # Detect pitching and impact (on full interpolated DF with 'method' filled)
    #     detection_result = detect_pitch_and_impact(
    #         self.ball_detections_df, 
    #         min_decrease_frames=1, 
    #         vel_win=5, 
    #         prom_mult=1.0, 
    #         scale_method='mad',
    #         use_second_candidate=False  # Adjust as needed
    #     )
        
    #     pitching_frame = detection_result['pitching_frame']
    #     impact_frame = detection_result['impact_frame']
    #     is_full_toss = detection_result['is_full_toss']
    #     dynamic_threshold = detection_result['dynamic_threshold']
    #     self.PITCH_FRAME = pitching_frame
    #     self.IMPACT_FRAME = impact_frame
    #     self.HITTING_FRAME = impact_frame + 1 if impact_frame else 0
    #     self.FULL_TOSS_FLAG = is_full_toss        
    #     if pitching_frame is None or impact_frame is None:
    #         return (False, "Pitching or impact not detected")
        
    #     print(f"Detected: Pitching frame {pitching_frame}, Impact frame {impact_frame}, Full toss: {is_full_toss}, Threshold: {dynamic_threshold}")

    #     # Find pitch and impact points (for fallback, using interpolated DF)
    #     pitch_row = self.ball_detections_df[self.ball_detections_df['frame'] == pitching_frame]
    #     impact_row = self.ball_detections_df[self.ball_detections_df['frame'] == impact_frame]
        
    #     if not pitch_row.empty:
    #         self.PITCH_POINT = (int(pitch_row.iloc[0]['cx']), int(pitch_row.iloc[0]['cy']))
    #     if not impact_row.empty:
    #         self.IMPACT_POINT = (int(impact_row.iloc[0]['cx']), int(impact_row.iloc[0]['cy']))

    #     # Compute y_limit for extension
    #     y_limit = None
    #     if self.PITCH_POINT and self.DETECTED_BOXES:
    #         _, y_limit = self.prediction_extention_point(self.DETECTED_BOXES, self.frames[-1].copy(), self.PITCH_POINT)
    #         print("Computed y_limit:", y_limit)

    #     # Second pass: Render with trajectories (now continuous, no None)
    #     self.render_video_with_trajectories(pitching_frame, impact_frame, y_limit)

    #     # FIXED: Success if interpolated trajectories exist (pre/post lengths >0)
    #     if len(self.pre_positions) == 0 or len(self.post_detected_positions) == 0:
    #         return (False, "Pitch Bounce or post trajectory not detected")

    #     # Compute temp for seaming deviation (on full interpolated post)
    #     temp = []
    #     prev = 0
    #     for pos in self.post_detected_positions:
    #         curr_x = pos[0][0]
    #         if prev != 0:
    #             temp.append(abs(prev - curr_x))
    #         prev = curr_x
    #     print("temp", temp)

    #     return (True, "successfully done")

    # def process_video(self):
    #     """
    #     Orchestrates data collection and rendering post-detection.
    #     FIXED: Remove unused/broken frame_to_idx comprehension (caused tuple indexing error on iterrows()).
    #     - No other changes; positions_per_frame rebuild uses clean iterrows() loop.
    #     - Added empty row checks for pitch/impact points (avoids iloc on empty).
    #     - Detection span limits ensure pitching/impact within [min_frame, max_frame].
    #     """
    #     # First pass: Collect data without drawing
    #     total_frames = self._collect_data_from_video(draw_bboxes=False)  # Set True if want bboxes in output

    #     if len(self.ball_detections_df) < 3:
    #         return (False, "Insufficient ball detections")

    #     # FIXED: Validate DETECTED_BOXES before proceeding
    #     if len(self.DETECTED_BOXES) != 2 or len(self.DETECTED_BOXES[0]) != 4 or len(self.DETECTED_BOXES[1]) != 4:
    #         print("Warning: Invalid stump detection. DETECTED_BOXES:", self.DETECTED_BOXES)
    #         return (False, "Stump detection failed")

    #     # FIXED: Pre-detection smoothing within detection span (no outside addition)
    #     original_df = self.ball_detections_df.copy()  # Original detections only
    #     num_original = len(original_df)
        
    #     if num_original < 2:
    #         return (False, "Too few detections for smoothing")

    #     min_frame = int(original_df['frame'].min())
    #     max_frame = int(original_df['frame'].max())
    #     span_frames = max_frame - min_frame + 1
    #     print(f"Detection span: frames {min_frame} to {max_frame} ({num_original} original points)")

    #     # Create base df_full for span frames (will fill all within span)
    #     span_frames_list = list(range(min_frame, max_frame + 1))
    #     df_full = pd.DataFrame({'frame': span_frames_list})

    #     # Merge original to df_full (NaNs for gaps within span)
    #     df_full = df_full.merge(original_df[['frame', 'cx', 'cy', 'method']], on='frame', how='left')

    #     # FIXED: Fit and evaluate CubicSpline on original for smoothing before detection
    #     if num_original >= 3:
    #         frames_orig = original_df['frame'].values
    #         cx_orig = original_df['cx'].values
    #         cy_orig = original_df['cy'].values
    #         try:
    #             spline_x = CubicSpline(frames_orig, cx_orig)
    #             spline_y = CubicSpline(frames_orig, cy_orig)
    #             # Evaluate only within span (no extrapolation); preserve originals
    #             df_full['cx'] = [spline_x(f) if pd.isna(row['cx']) else row['cx'] for f, row in df_full.iterrows()]
    #             df_full['cy'] = [spline_y(f) if pd.isna(row['cy']) else row['cy'] for f, row in df_full.iterrows()]
    #             # Keep original method for original points; fill interpolated with 'YOLO'
    #             df_full['method'] = df_full['method'].fillna('YOLO')
    #             smoothing_method = "CubicSpline"
    #             print(f"Smoothed within span using {smoothing_method} on {num_original} original points ({span_frames - num_original} gaps filled)")
    #         except Exception as e:
    #             print(f"CubicSpline fit error: {e}, falling back to linear")
    #             smoothing_method = "linear"
    #     else:
    #         # Fallback: linear interp within span
    #         df_full['cx'] = df_full['cx'].interpolate(method='linear')
    #         df_full['cy'] = df_full['cy'].interpolate(method='linear')
    #         df_full['method'] = df_full['method'].fillna('YOLO')
    #         smoothing_method = "linear"
    #         print(f"Smoothed within span using {smoothing_method} ({span_frames - num_original} gaps filled)")

    #     # No ffill/bfill: Leaves any end gaps as NaN, but since within span and merged, all should be filled if linear/spline works
    #     df_full = df_full.dropna(subset=['cx', 'cy'])  # Drop any remaining NaN (rare, only if degenerate)

    #     # FIXED: Update ball_detections_df to smoothed within-span DF for detection
    #     self.ball_detections_df = df_full.copy()
    #     print(f"Pre-detection DF: {len(self.ball_detections_df)} points (smoothed)")

    #     # Detect pitching and impact (now on pre-smoothed DF within span)
    #     detection_result = detect_pitch_and_impact(
    #         self.ball_detections_df, 
    #         min_decrease_frames=1, 
    #         vel_win=5, 
    #         prom_mult=1.0, 
    #         scale_method='mad',
    #         use_second_candidate=False  # Adjust as needed
    #     )
        
    #     pitching_frame = detection_result['pitching_frame']
    #     impact_frame = detection_result['impact_frame']
    #     is_full_toss = detection_result['is_full_toss']
    #     dynamic_threshold = detection_result['dynamic_threshold']
    #     self.PITCH_FRAME = pitching_frame
    #     self.IMPACT_FRAME = impact_frame
    #     self.HITTING_FRAME = impact_frame + 1 if impact_frame else 0
    #     self.FULL_TOSS_FLAG = is_full_toss            
    #     if pitching_frame is None or impact_frame is None:
    #         return (False, "Pitching or impact not detected")
        
    #     print(f"Detected: Pitching frame {pitching_frame}, Impact frame {impact_frame}, Full toss: {is_full_toss}, Threshold: {dynamic_threshold}")

    #     # FIXED: Rebuild positions_per_frame: Only within span (None/empty outside [min_frame, max_frame])
    #     # Reset to full total_frames
    #     self.positions_per_frame = [None] * total_frames
    #     # FIXED: Clean loop over iterrows() (no broken comprehension)
    #     for _, row in self.ball_detections_df.iterrows():
    #         frame_idx = int(row['frame']) - 1  # 0-based
    #         if 0 <= frame_idx < total_frames:
    #             self.positions_per_frame[frame_idx] = [(int(row['cx']), int(row['cy']))]

    #     # Find pitch and impact points (using smoothed DF; handle empty)
    #     pitch_row = self.ball_detections_df[self.ball_detections_df['frame'] == pitching_frame]
    #     impact_row = self.ball_detections_df[self.ball_detections_df['frame'] == impact_frame]
        
    #     if not pitch_row.empty:
    #         self.PITCH_POINT = (int(pitch_row.iloc[0]['cx']), int(pitch_row.iloc[0]['cy']))
    #     else:
    #         print("Warning: No pitch row found; using fallback")
    #         self.PITCH_POINT = None
        
    #     if not impact_row.empty:
    #         self.IMPACT_POINT = (int(impact_row.iloc[0]['cx']), int(impact_row.iloc[0]['cy']))
    #     else:
    #         print("Warning: No impact row found; using fallback")
    #         self.IMPACT_POINT = None

    #     # Compute y_limit for extension
    #     y_limit = None
    #     if self.PITCH_POINT and self.DETECTED_BOXES:
    #         _, y_limit = self.prediction_extention_point(self.DETECTED_BOXES, self.frames[-1].copy(), self.PITCH_POINT)
    #         print("Computed y_limit:", y_limit)

    #     # Second pass: Render with trajectories (connects smoothed points within span; skips outside)
    #     self.render_video_with_trajectories(pitching_frame, impact_frame, y_limit)

    #     # FIXED: Success if smoothed points exist and pitching/impact in span
    #     if len(self.ball_detections_df) < 3 or pitching_frame < min_frame or impact_frame > max_frame:
    #         return (False, "Pitch Bounce or post trajectory not detected")

    #     # Compute temp for seaming deviation (on smoothed post positions; extract post from positions_per_frame)
    #     post_positions = [self.positions_per_frame[f-1] for f in range(pitching_frame + 1, impact_frame + 1) if f-1 < total_frames and self.positions_per_frame[f-1]]
    #     temp = []
    #     prev = 0
    #     for pos in post_positions:
    #         if pos:
    #             curr_x = pos[0][0]
    #             if prev != 0:
    #                 temp.append(abs(prev - curr_x))
    #             prev = curr_x
    #     print("temp", temp)

    #     return (True, "successfully done")

    # def process_video(self):
    #     """
    #     Orchestrates data collection and rendering post-detection.
    #     FIXED: Override original points with spline/SavGol for full smoothness (avoids kinks from noisy detections).
    #     - In spline evaluation, always use spline(f) at all frames (no 'if pd.isna' preserve); fits smooth curve through noisy originals.
    #     - SavGol then further smooths the entire sequence without sharp turns near detections.
    #     - This eliminates sudden curves towards noisy detected points, creating consistent fluid trajectory.
    #     - Detection uses spline-only (pre-SavGol) for accurate peaks; rendering gets SavGol-smoothed.
    #     """
    #     # First pass: Collect data without drawing
    #     total_frames = self._collect_data_from_video(draw_bboxes=False)  # Set True if want bboxes in output

    #     if len(self.ball_detections_df) < 3:
    #         return (False, "Insufficient ball detections")

    #     # FIXED: Validate DETECTED_BOXES before proceeding
    #     if len(self.DETECTED_BOXES) != 2 or len(self.DETECTED_BOXES[0]) != 4 or len(self.DETECTED_BOXES[1]) != 4:
    #         print("Warning: Invalid stump detection. DETECTED_BOXES:", self.DETECTED_BOXES)
    #         return (False, "Stump detection failed")

    #     # FIXED: Pre-detection smoothing within detection span (no outside addition)
    #     original_df = self.ball_detections_df.copy()  # Original detections only
    #     num_original = len(original_df)
        
    #     if num_original < 2:
    #         return (False, "Too few detections for smoothing")

    #     min_frame = int(original_df['frame'].min())
    #     max_frame = int(original_df['frame'].max())
    #     span_frames = max_frame - min_frame + 1
    #     print(f"Detection span: frames {min_frame} to {max_frame} ({num_original} original points)")

    #     # Create base df_full for span frames (will fill all within span)
    #     span_frames_list = list(range(min_frame, max_frame + 1))
    #     df_full = pd.DataFrame({'frame': span_frames_list})

    #     # Merge original to df_full (NaNs for gaps within span)
    #     df_full = df_full.merge(original_df[['frame', 'cx', 'cy', 'method']], on='frame', how='left')

    #     # FIXED: Fit and evaluate CubicSpline on original for smoothing before detection
    #     if num_original >= 3:
    #         frames_orig = original_df['frame'].values
    #         cx_orig = original_df['cx'].values
    #         cy_orig = original_df['cy'].values
    #         try:
    #             spline_x = CubicSpline(frames_orig, cx_orig)
    #             spline_y = CubicSpline(frames_orig, cy_orig)
    #             # FIXED: Always evaluate spline at all frames (override originals for smooth curve, no kinks)
    #             df_full['cx'] = [spline_x(f) for f in df_full['frame']]
    #             df_full['cy'] = [spline_y(f) for f in df_full['frame']]
    #             # Set method='YOLO' for all (smoothed)
    #             df_full['method'] = 'YOLO'
    #             smoothing_method = "CubicSpline"
    #             print(f"Smoothed within span using {smoothing_method} on {num_original} original points ({span_frames - num_original} gaps filled)")
    #         except Exception as e:
    #             print(f"CubicSpline fit error: {e}, falling back to linear")
    #             smoothing_method = "linear"
    #     else:
    #         # Fallback: linear interp within span
    #         df_full['cx'] = df_full['cx'].interpolate(method='linear')
    #         df_full['cy'] = df_full['cy'].interpolate(method='linear')
    #         df_full['method'] = df_full['method'].fillna('YOLO')
    #         smoothing_method = "linear"
    #         print(f"Smoothed within span using {smoothing_method} ({span_frames - num_original} gaps filled)")

    #     # FIXED: Post-spline SavGol filter to reduce kinks (applied after spline for final smoothness)
    #     df_for_detection = df_full.copy()  # Spline-only for accurate peak detection
    #     n_points = len(df_full)
    #     if n_points >= 5:  # Min for reasonable SavGol
    #         window_length = min(11, n_points // 2 * 2 + 1)  # Odd, default 11 or adaptive
    #         polyorder = 2
    #         try:
    #             df_full['cx'] = savgol_filter(df_full['cx'].values, window_length=window_length, polyorder=polyorder)
    #             df_full['cy'] = savgol_filter(df_full['cy'].values, window_length=window_length, polyorder=polyorder)
    #             print(f"Applied SavGol filter: window={window_length}, order={polyorder} on {n_points} points")
    #         except Exception as e:
    #             print(f"SavGol filter error: {e}, skipping")
    #     else:
    #         print("Skipped SavGol: too few points")

    #     # No ffill/bfill: Leaves any end gaps as NaN, but since within span and merged, all should be filled if linear/spline works
    #     df_full = df_full.dropna(subset=['cx', 'cy'])  # Drop any remaining NaN (rare, only if degenerate)

    #     # FIXED: Update ball_detections_df to SavGol-smoothed within-span DF
    #     self.ball_detections_df = df_full.copy()
    #     print(f"Pre-detection DF: {len(self.ball_detections_df)} points (smoothed)")

    #     # Detect pitching and impact (now on pre-smoothed DF within span)
    #     detection_result = detect_pitch_and_impact(
    #         self.ball_detections_df, 
    #         min_decrease_frames=1, 
    #         vel_win=5, 
    #         prom_mult=1.0, 
    #         scale_method='mad',
    #         use_second_candidate=False  # Adjust as needed
    #     )
        
    #     pitching_frame = detection_result['pitching_frame']
    #     impact_frame = detection_result['impact_frame']
    #     is_full_toss = detection_result['is_full_toss']
    #     dynamic_threshold = detection_result['dynamic_threshold']
    #     self.PITCH_FRAME = pitching_frame
    #     self.IMPACT_FRAME = impact_frame
    #     self.HITTING_FRAME = impact_frame + 1 if impact_frame else 0
    #     self.FULL_TOSS_FLAG = is_full_toss                   
    #     if pitching_frame is None or impact_frame is None:
    #         return (False, "Pitching or impact not detected")
        
    #     print(f"Detected: Pitching frame {pitching_frame}, Impact frame {impact_frame}, Full toss: {is_full_toss}, Threshold: {dynamic_threshold}")

    #     # FIXED: Rebuild positions_per_frame: Only within span (None/empty outside [min_frame, max_frame])
    #     # Reset to full total_frames
    #     self.positions_per_frame = [None] * total_frames
    #     # FIXED: Clean loop over iterrows() (no broken comprehension)
    #     for _, row in self.ball_detections_df.iterrows():
    #         frame_idx = int(row['frame']) - 1  # 0-based
    #         if 0 <= frame_idx < total_frames:
    #             self.positions_per_frame[frame_idx] = [(int(row['cx']), int(row['cy']))]

    #     # Find pitch and impact points (using smoothed DF; handle empty)
    #     pitch_row = self.ball_detections_df[self.ball_detections_df['frame'] == pitching_frame]
    #     impact_row = self.ball_detections_df[self.ball_detections_df['frame'] == impact_frame]
        
    #     if not pitch_row.empty:
    #         self.PITCH_POINT = (int(pitch_row.iloc[0]['cx']), int(pitch_row.iloc[0]['cy']))
    #     else:
    #         print("Warning: No pitch row found; using fallback")
    #         self.PITCH_POINT = None
        
    #     if not impact_row.empty:
    #         self.IMPACT_POINT = (int(impact_row.iloc[0]['cx']), int(impact_row.iloc[0]['cy']))
    #     else:
    #         print("Warning: No impact row found; using fallback")
    #         self.IMPACT_POINT = None

    #     # Compute y_limit for extension
    #     y_limit = None
    #     if self.PITCH_POINT and self.DETECTED_BOXES:
    #         _, y_limit = self.prediction_extention_point(self.DETECTED_BOXES, self.frames[-1].copy(), self.PITCH_POINT)
    #         print("Computed y_limit:", y_limit)

    #     # Second pass: Render with trajectories (connects SavGol-smoothed points within span; skips outside)
    #     self.render_video_with_trajectories(pitching_frame, impact_frame, y_limit)

    #     # FIXED: Success if smoothed points exist and pitching/impact in span
    #     if len(self.ball_detections_df) < 3 or pitching_frame < min_frame or impact_frame > max_frame:
    #         return (False, "Pitch Bounce or post trajectory not detected")

    #     # Compute temp for seaming deviation (on smoothed post positions; extract post from positions_per_frame)
    #     post_positions = [self.positions_per_frame[f-1] for f in range(pitching_frame + 1, impact_frame + 1) if f-1 < total_frames and self.positions_per_frame[f-1]]
    #     temp = []
    #     prev = 0
    #     for pos in post_positions:
    #         if pos:
    #             curr_x = pos[0][0]
    #             if prev != 0:
    #                 temp.append(abs(prev - curr_x))
    #             prev = curr_x
    #     print("temp", temp)

    #     return (True, "successfully done")

    # def process_video(self):
    #     """
    #     Orchestrates data collection and rendering post-detection.
    #     FIXED: Ensure full filling in span after smoothing (no missing points between pitching/impact).
    #     - Added explicit sort_values('frame') after merge for ordered df_full (ensures linear interp/SavGol correct).
    #     - For spline: Sort original_df before fitting (guards against unsorted collections).
    #     - Removed unnecessary dropna (all cx/cy filled post-spline/SavGol; no NaNs expected).
    #     - Added debug print after positions_rebuild: Counts set positions in span, specifically pre/post.
    #     - Confirms post range (pitching+1 to impact) has all points (e.g., for 35-37, expects 2 points at 36/37).
    #     - If sparse post (common for short bounce), smoothed fills ensure continuous connections.
    #     """
    #     # First pass: Collect data without drawing
    #     total_frames = self._collect_data_from_video(draw_bboxes=False)  # Set True if want bboxes in output

    #     if len(self.ball_detections_df) < 3:
    #         return (False, "Insufficient ball detections")

    #     # FIXED: Validate DETECTED_BOXES before proceeding
    #     if len(self.DETECTED_BOXES) != 2 or len(self.DETECTED_BOXES[0]) != 4 or len(self.DETECTED_BOXES[1]) != 4:
    #         print("Warning: Invalid stump detection. DETECTED_BOXES:", self.DETECTED_BOXES)
    #         return (False, "Stump detection failed")

    #     # FIXED: Pre-detection smoothing within detection span (no outside addition)
    #     original_df = self.ball_detections_df.copy()  # Original detections only
    #     num_original = len(original_df)
        
    #     if num_original < 2:
    #         return (False, "Too few detections for smoothing")

    #     min_frame = int(original_df['frame'].min())
    #     max_frame = int(original_df['frame'].max())
    #     span_frames = max_frame - min_frame + 1
    #     print(f"Detection span: frames {min_frame} to {max_frame} ({num_original} original points)")

    #     # Create base df_full for span frames (will fill all within span)
    #     span_frames_list = list(range(min_frame, max_frame + 1))
    #     df_full = pd.DataFrame({'frame': span_frames_list})

    #     # Merge original to df_full (NaNs for gaps within span)
    #     df_full = df_full.merge(original_df[['frame', 'cx', 'cy', 'method']], on='frame', how='left')
    #     df_full = df_full.sort_values('frame').reset_index(drop=True)  # FIXED: Ensure ordered for interp/SavGol

    #     # FIXED: Fit and evaluate CubicSpline on original for smoothing before detection
    #     orig_sorted = original_df.sort_values('frame')  # FIXED: Sort originals for spline x
    #     if num_original >= 3:
    #         frames_orig = orig_sorted['frame'].values
    #         cx_orig = orig_sorted['cx'].values
    #         cy_orig = orig_sorted['cy'].values
    #         try:
    #             spline_x = CubicSpline(frames_orig, cx_orig)
    #             spline_y = CubicSpline(frames_orig, cy_orig)
    #             # FIXED: Always evaluate spline at all frames (override originals for smooth curve, no kinks)
    #             df_full['cx'] = [spline_x(f) for f in df_full['frame']]
    #             df_full['cy'] = [spline_y(f) for f in df_full['frame']]
    #             # Set method='YOLO' for all (smoothed)
    #             df_full['method'] = 'YOLO'
    #             smoothing_method = "CubicSpline"
    #             print(f"Smoothed within span using {smoothing_method} on {num_original} original points ({span_frames - num_original} gaps filled)")
    #         except Exception as e:
    #             print(f"CubicSpline fit error: {e}, falling back to linear")
    #             smoothing_method = "linear"
    #     else:
    #         # Fallback: linear interp within span (now on sorted)
    #         df_full['cx'] = df_full['cx'].interpolate(method='linear')
    #         df_full['cy'] = df_full['cy'].interpolate(method='linear')
    #         df_full['method'] = df_full['method'].fillna('YOLO')
    #         smoothing_method = "linear"
    #         print(f"Smoothed within span using {smoothing_method} ({span_frames - num_original} gaps filled)")

    #     # FIXED: Post-spline SavGol filter to reduce kinks (applied after spline for final smoothness)
    #     df_for_detection = df_full.copy()  # Spline-only for accurate peak detection
    #     n_points = len(df_full)
    #     if n_points >= 5:  # Min for reasonable SavGol
    #         window_length = min(11, n_points // 2 * 2 + 1)  # Odd, default 11 or adaptive
    #         polyorder = 2
    #         try:
    #             df_full['cx'] = savgol_filter(df_full['cx'].values, window_length=window_length, polyorder=polyorder)
    #             df_full['cy'] = savgol_filter(df_full['cy'].values, window_length=window_length, polyorder=polyorder)
    #             print(f"Applied SavGol filter: window={window_length}, order={polyorder} on {n_points} points")
    #         except Exception as e:
    #             print(f"SavGol filter error: {e}, skipping")
    #     else:
    #         print("Skipped SavGol: too few points")

    #     # FIXED: No dropna (all filled post-smoothing; remove to prevent accidental drops)
    #     # Verify no NaNs: print(f"NaNs in df_full post-smoothing: cx={df_full['cx'].isna().sum()}, cy={df_full['cy'].isna().sum()}")

    #     # FIXED: Update ball_detections_df to SavGol-smoothed within-span DF
    #     self.ball_detections_df = df_full.copy()
    #     print(f"Pre-detection DF: {len(self.ball_detections_df)} points (smoothed)")

    #     # Detect pitching and impact (now on pre-smoothed DF within span)
    #     detection_result = detect_pitch_and_impact(
    #         self.ball_detections_df, 
    #         min_decrease_frames=1, 
    #         vel_win=5, 
    #         prom_mult=1.0, 
    #         scale_method='mad',
    #         use_second_candidate=False  # Adjust as needed
    #     )
        
    #     pitching_frame = detection_result['pitching_frame']
    #     impact_frame = detection_result['impact_frame']
    #     is_full_toss = detection_result['is_full_toss']
    #     dynamic_threshold = detection_result['dynamic_threshold']
    #     self.PITCH_FRAME = pitching_frame
    #     self.IMPACT_FRAME = impact_frame
    #     self.HITTING_FRAME = impact_frame + 1 if impact_frame else 0
    #     self.FULL_TOSS_FLAG = is_full_toss          
    #     if pitching_frame is None or impact_frame is None:
    #         return (False, "Pitching or impact not detected")
        
    #     print(f"Detected: Pitching frame {pitching_frame}, Impact frame {impact_frame}, Full toss: {is_full_toss}, Threshold: {dynamic_threshold}")

    #     # FIXED: Rebuild positions_per_frame: Only within span (None/empty outside [min_frame, max_frame])
    #     # Reset to full total_frames
    #     self.positions_per_frame = [None] * total_frames
    #     # FIXED: Clean loop over iterrows() (no broken comprehension)
    #     for _, row in self.ball_detections_df.iterrows():
    #         frame_idx = int(row['frame']) - 1  # 0-based
    #         if 0 <= frame_idx < total_frames:
    #             self.positions_per_frame[frame_idx] = [(int(row['cx']), int(row['cy']))]

    #     # FIXED: Debug print for set positions (check span and post specifically)
    #     span_positions = [p for p in self.positions_per_frame[min_frame-1 : max_frame] if p is not None]
    #     print(f"Positions set in span {min_frame}-{max_frame}: {len(span_positions)} / {span_frames}")
    #     if pitching_frame and impact_frame:
    #         post_start = pitching_frame  # 1-based
    #         post_end = impact_frame
    #         post_count = impact_frame - pitching_frame
    #         post_set = [p for p in self.positions_per_frame[post_start : post_end] if p is not None]  # 0-based slice post_start-1? Wait, post from pitching+1
    #         actual_post_set = [p for p in self.positions_per_frame[pitching_frame : impact_frame] if p is not None]  # 0-based: pitching_frame to impact-1, but for points between: +1 to impact
    #         print(f"Post positions (frames {pitching_frame+1} to {impact_frame}): expected {post_count}, set {len(actual_post_set)}")

    #     # Find pitch and impact points (using smoothed DF; handle empty)
    #     pitch_row = self.ball_detections_df[self.ball_detections_df['frame'] == pitching_frame]
    #     impact_row = self.ball_detections_df[self.ball_detections_df['frame'] == impact_frame]
        
    #     if not pitch_row.empty:
    #         self.PITCH_POINT = (int(pitch_row.iloc[0]['cx']), int(pitch_row.iloc[0]['cy']))
    #     else:
    #         print("Warning: No pitch row found; using fallback")
    #         self.PITCH_POINT = None
        
    #     if not impact_row.empty:
    #         self.IMPACT_POINT = (int(impact_row.iloc[0]['cx']), int(impact_row.iloc[0]['cy']))
    #     else:
    #         print("Warning: No impact row found; using fallback")
    #         self.IMPACT_POINT = None

    #     # Compute y_limit for extension
    #     y_limit = None
    #     if self.PITCH_POINT and self.DETECTED_BOXES:
    #         _, y_limit = self.prediction_extention_point(self.DETECTED_BOXES, self.frames[-1].copy(), self.PITCH_POINT)
    #         print("Computed y_limit:", y_limit)

    #     # Second pass: Render with trajectories (connects SavGol-smoothed points within span; skips outside)
    #     self.render_video_with_trajectories(pitching_frame, impact_frame, y_limit)

    #     # FIXED: Success if smoothed points exist and pitching/impact in span
    #     if len(self.ball_detections_df) < 3 or pitching_frame < min_frame or impact_frame > max_frame:
    #         return (False, "Pitch Bounce or post trajectory not detected")

    #     # Compute temp for seaming deviation (on smoothed post positions; extract post from positions_per_frame)
    #     post_positions = [self.positions_per_frame[f-1] for f in range(pitching_frame + 1, impact_frame + 1) if f-1 < total_frames and self.positions_per_frame[f-1]]
    #     temp = []
    #     prev = 0
    #     for pos in post_positions:
    #         if pos:
    #             curr_x = pos[0][0]
    #             if prev != 0:
    #                 temp.append(abs(prev - curr_x))
    #             prev = curr_x
    #     print("temp", temp)

    #     return (True, "successfully done")

    # def process_video(self):
    #     """
    #     Orchestrates data collection and rendering post-detection.
    #     FIXED: Resolve NaN in linear fallback and spline x-duplicates causing int(NaN) error.
    #     - For CubicSpline: Drop duplicates in orig_sorted by frame (keep first) to ensure strictly increasing x.
    #     - For linear fallback: After interpolate, add limited ffill/bfill (1 step) to fill potential end NaNs within span without extrapolation.
    #     - Before positions_rebuild: Drop any remaining NaN rows (warn if dropped) to prevent int(NaN).
    #     - Added NaN debug print post-SavGol: Counts/positions of NaN in cx/cy.
    #     - Ensures all df_full rows have valid cx/cy before iterrows (no crash in int(row['cx'])).
    #     - For short/early pitching (e.g., frame 1), pre_positions empty OK (no pre trajectory).
    #     """
    #     # First pass: Collect data without drawing
    #     total_frames = self._collect_data_from_video(draw_bboxes=True)  # Set True if want bboxes in output

    #     if len(self.ball_detections_df) < 3:
    #         return (False, "Insufficient ball detections")

    #     # FIXED: Validate DETECTED_BOXES before proceeding
    #     if len(self.DETECTED_BOXES) != 2 or len(self.DETECTED_BOXES[0]) != 4 or len(self.DETECTED_BOXES[1]) != 4:
    #         print("Warning: Invalid stump detection. DETECTED_BOXES:", self.DETECTED_BOXES)
    #         return (False, "Stump detection failed")

    #     # FIXED: Pre-detection smoothing within detection span (no outside addition)
    #     # print(self.ball_detections_df)
    #     original_df = self.ball_detections_df.copy()  # Original detections only
    #     num_original = len(original_df)
        
    #     if num_original < 2:
    #         return (False, "Too few detections for smoothing")

    #     min_frame = int(original_df['frame'].min())
    #     max_frame = int(original_df['frame'].max())
    #     span_frames = max_frame - min_frame + 1
    #     print(f"Detection span: frames {min_frame} to {max_frame} ({num_original} original points)")

    #     # Create base df_full for span frames (will fill all within span)
    #     span_frames_list = list(range(min_frame, max_frame + 1))
    #     df_full = pd.DataFrame({'frame': span_frames_list})

    #     # Merge original to df_full (NaNs for gaps within span)
    #     df_full = df_full.merge(original_df[['frame', 'cx', 'cy', 'method']], on='frame', how='left')
    #     df_full = df_full.sort_values('frame').reset_index(drop=True)  # FIXED: Ensure ordered for interp/SavGol

    #     # FIXED: Fit and evaluate CubicSpline on original for smoothing before detection
    #     orig_sorted = original_df.sort_values('frame').drop_duplicates(subset=['frame'], keep='first')  # FIXED: Drop dups for strict increasing
    #     num_unique = len(orig_sorted)
    #     if num_unique >= 3:
    #         frames_orig = orig_sorted['frame'].values
    #         cx_orig = orig_sorted['cx'].values
    #         cy_orig = orig_sorted['cy'].values
    #         try:
    #             if len(np.unique(frames_orig)) == len(frames_orig):  # Confirm strict increasing
    #                 spline_x = CubicSpline(frames_orig, cx_orig)
    #                 spline_y = CubicSpline(frames_orig, cy_orig)
    #                 # FIXED: Always evaluate spline at all frames (override originals for smooth curve, no kinks)
    #                 df_full['cx'] = [spline_x(f) for f in df_full['frame']]
    #                 df_full['cy'] = [spline_y(f) for f in df_full['frame']]
    #                 # Set method='YOLO' for all (smoothed)
    #                 df_full['method'] = 'YOLO'
    #                 smoothing_method = "CubicSpline"
    #                 print(f"Smoothed within span using {smoothing_method} on {num_unique} unique original points ({span_frames - num_original} gaps filled)")
    #             else:
    #                 raise ValueError("Frames not strictly increasing after dedup")
    #         except Exception as e:
    #             print(f"CubicSpline fit error: {e}, falling back to linear")
    #             smoothing_method = "linear"
    #     else:
    #         # Fallback: linear interp within span (now on sorted)
    #         df_full['cx'] = df_full['cx'].interpolate(method='linear')
    #         df_full['cy'] = df_full['cy'].interpolate(method='linear')
    #         # FIXED: Limited ffill/bfill to fill end NaNs (1 step, within span; no extrapolation)
    #         df_full['cx'] = df_full['cx'].ffill(limit=1).bfill(limit=1)
    #         df_full['cy'] = df_full['cy'].ffill(limit=1).bfill(limit=1)
    #         df_full['method'] = df_full['method'].fillna('YOLO')
    #         smoothing_method = "linear"
    #         print(f"Smoothed within span using {smoothing_method} ({span_frames - num_original} gaps filled)")

    #     # FIXED: Post-spline SavGol filter to reduce kinks (applied after spline for final smoothness)
    #     df_for_detection = df_full.copy()  # Spline-only for accurate peak detection
    #     n_points = len(df_full)
    #     nan_before_savgol = df_full[['cx', 'cy']].isna().sum().sum()
    #     if nan_before_savgol > 0:
    #         print(f"Warning: {nan_before_savgol} NaNs before SavGol; filling with linear first")
    #         df_full['cx'] = df_full['cx'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
    #         df_full['cy'] = df_full['cy'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
    #     if n_points >= 5:  # Min for reasonable SavGol
    #         window_length = min(11, n_points // 2 * 2 + 1)  # Odd, default 11 or adaptive
    #         polyorder = 2
    #         try:
    #             df_full['cx'] = savgol_filter(df_full['cx'].values, window_length=window_length, polyorder=polyorder)
    #             df_full['cy'] = savgol_filter(df_full['cy'].values, window_length=window_length, polyorder=polyorder)
    #             print(f"Applied SavGol filter: window={window_length}, order={polyorder} on {n_points} points")
    #         except Exception as e:
    #             print(f"SavGol filter error: {e}, skipping")
    #     else:
    #         print("Skipped SavGol: too few points")

    #     # FIXED: Check and handle remaining NaNs post-SavGol
    #     nan_after = df_full[['cx', 'cy']].isna().sum().sum()
    #     if nan_after > 0:
    #         print(f"Warning: {nan_after} NaNs after SavGol at frames: {df_full[df_full['cx'].isna() | df_full['cy'].isna()]['frame'].tolist()}")
    #         # Fill last resort: mean of non-NaN
    #         df_full['cx'] = df_full['cx'].fillna(df_full['cx'].mean())
    #         df_full['cy'] = df_full['cy'].fillna(df_full['cy'].mean())
    #     print(f"Final NaNs in df_full: {df_full[['cx', 'cy']].isna().sum().sum()}")

    #     # FIXED: Update ball_detections_df to SavGol-smoothed within-span DF (no dropna, all filled)
    #     self.ball_detections_df = df_full.copy()
    #     print(f"Pre-detection DF: {len(self.ball_detections_df)} points (smoothed)")

    #     # Detect pitching and impact (now on pre-smoothed DF within span)
    #     detection_result = detect_pitch_and_impact(
    #         self.ball_detections_df, 
    #         min_decrease_frames=1, 
    #         vel_win=5, 
    #         prom_mult=1.0, 
    #         scale_method='mad',
    #         use_second_candidate=False  # Adjust as needed
    #     )
        
    #     pitching_frame = detection_result['pitching_frame']
    #     impact_frame = detection_result['impact_frame']
    #     is_full_toss = detection_result['is_full_toss']
    #     dynamic_threshold = detection_result['dynamic_threshold']
    #     self.PITCH_FRAME = pitching_frame
    #     self.IMPACT_FRAME = impact_frame
    #     self.HITTING_FRAME = impact_frame + 1 if impact_frame else 0
    #     self.FULL_TOSS_FLAG = is_full_toss             
    #     if pitching_frame is None or impact_frame is None:
    #         return (False, "Pitching or impact not detected")
        
    #     print(f"Detected: Pitching frame {pitching_frame}, Impact frame {impact_frame}, Full toss: {is_full_toss}, Threshold: {dynamic_threshold}")

    #     # FIXED: Rebuild positions_per_frame: Only within span (None/empty outside [min_frame, max_frame])
    #     # Reset to full total_frames
    #     self.positions_per_frame = [None] * total_frames
    #     dropped_rows = 0
    #     # FIXED: Clean loop over iterrows() with NaN guard
    #     for _, row in self.ball_detections_df.iterrows():
    #         if pd.isna(row['cx']) or pd.isna(row['cy']):
    #             dropped_rows += 1
    #             continue  # Skip NaN (should be 0 now)
    #         frame_idx = int(row['frame']) - 1  # 0-based
    #         if 0 <= frame_idx < total_frames:
    #             self.positions_per_frame[frame_idx] = [(int(row['cx']), int(row['cy']))]

    #     if dropped_rows > 0:
    #         print(f"Warning: Dropped {dropped_rows} rows with NaN in positions rebuild")

    #     # FIXED: Debug print for set positions (check span and post specifically)
    #     span_positions = [p for p in self.positions_per_frame[min_frame-1 : max_frame] if p is not None]
    #     print(f"Positions set in span {min_frame}-{max_frame}: {len(span_positions)} / {span_frames}")
    #     if pitching_frame and impact_frame:
    #         post_start = pitching_frame  # 1-based, post from pitching+1
    #         post_count = impact_frame - pitching_frame
    #         actual_post_set = [p for p in self.positions_per_frame[pitching_frame : impact_frame] if p is not None]  # 0-based slice for frames pitching to impact-1
    #         print(f"Post positions (frames {pitching_frame+1} to {impact_frame}): expected {post_count}, set {len(actual_post_set)}")

    #     # Find pitch and impact points (using smoothed DF; handle empty/NaN)
    #     pitch_row = self.ball_detections_df[self.ball_detections_df['frame'] == pitching_frame]
    #     impact_row = self.ball_detections_df[self.ball_detections_df['frame'] == impact_frame]
        
    #     if not pitch_row.empty and not pitch_row.iloc[0][['cx', 'cy']].isna().all():
    #         self.PITCH_POINT = (int(pitch_row.iloc[0]['cx']), int(pitch_row.iloc[0]['cy']))
    #     else:
    #         print("Warning: No valid pitch row found; using fallback")
    #         self.PITCH_POINT = None
        
    #     if not impact_row.empty and not impact_row.iloc[0][['cx', 'cy']].isna().all():
    #         self.IMPACT_POINT = (int(impact_row.iloc[0]['cx']), int(impact_row.iloc[0]['cy']))
    #     else:
    #         print("Warning: No valid impact row found; using fallback")
    #         self.IMPACT_POINT = None

    #     # Compute y_limit for extension
    #     y_limit = None
    #     if self.PITCH_POINT and self.DETECTED_BOXES:
    #         _, y_limit = self.prediction_extention_point(self.DETECTED_BOXES, self.frames[-1].copy(), self.PITCH_POINT)
    #         print("Computed y_limit:", y_limit)

    #     # Second pass: Render with trajectories (connects SavGol-smoothed points within span; skips outside)
    #     self.render_video_with_trajectories(pitching_frame, impact_frame, y_limit)

    #     # FIXED: Success if smoothed points exist and pitching/impact in span
    #     if len(self.ball_detections_df) < 3 or pitching_frame < min_frame or impact_frame > max_frame:
    #         return (False, "Pitch Bounce or post trajectory not detected")

    #     # Compute temp for seaming deviation (on smoothed post positions; extract post from positions_per_frame)
    #     post_positions = [self.positions_per_frame[f-1] for f in range(pitching_frame + 1, impact_frame + 1) if f-1 < total_frames and self.positions_per_frame[f-1]]
    #     temp = []
    #     prev = 0
    #     for pos in post_positions:
    #         if pos:
    #             curr_x = pos[0][0]
    #             if prev != 0:
    #                 temp.append(abs(prev - curr_x))
    #             prev = curr_x
    #     print("temp", temp)

    #     return (True, "successfully done")

    # def process_video(self):
    #     """
    #     Orchestrates data collection and rendering post-detection.
    #     FIXED: Track original YOLO frames to control trajectory growth in rendering (no spline plot before next detection reached).
    #     - After original_df, set self.original_frames = sorted(unique frame list from original detections).
    #     - Smoothing unchanged (dense positions_per_frame for smooth lines between confirmed originals).
    #     - Pass self.original_frames to render_video_with_trajectories for filtered growing slices: only include positions up to the last original <= current frame i+1.
    #     - This ensures trajectory grows/displays only after reaching confirmed YOLO positions (no interpolated ahead of detections).
    #     - For full post (after impact), draw all smoothed (including interp between originals, as all "reached").
    #     """
    #     # First pass: Collect data without drawing
    #     total_frames = self._collect_data_from_video(draw_bboxes=False)  # Set True if want bboxes in output

    #     if len(self.ball_detections_df) < 3:
    #         return (False, "Insufficient ball detections")

    #     # FIXED: Validate DETECTED_BOXES before proceeding
    #     if len(self.DETECTED_BOXES) != 2 or len(self.DETECTED_BOXES[0]) != 4 or len(self.DETECTED_BOXES[1]) != 4:
    #         print("Warning: Invalid stump detection. DETECTED_BOXES:", self.DETECTED_BOXES)
    #         return (False, "Stump detection failed")

    #     # FIXED: Pre-detection smoothing within detection span (no outside addition)
    #     original_df = self.ball_detections_df.copy()  # Original detections only
    #     num_original = len(original_df)
        
    #     if num_original < 2:
    #         return (False, "Too few detections for smoothing")

    #     min_frame = int(original_df['frame'].min())
    #     max_frame = int(original_df['frame'].max())
    #     span_frames = max_frame - min_frame + 1
    #     print(f"Detection span: frames {min_frame} to {max_frame} ({num_original} original points)")

    #     # FIXED: Track original frames for rendering control
    #     self.original_frames = sorted(original_df['frame'].unique().tolist())
    #     print(f"Original YOLO frames: {self.original_frames}")

    #     # Create base df_full for span frames (will fill all within span)
    #     span_frames_list = list(range(min_frame, max_frame + 1))
    #     df_full = pd.DataFrame({'frame': span_frames_list})

    #     # Merge original to df_full (NaNs for gaps within span)
    #     df_full = df_full.merge(original_df[['frame', 'cx', 'cy', 'method']], on='frame', how='left')
    #     df_full = df_full.sort_values('frame').reset_index(drop=True)  # FIXED: Ensure ordered for interp/SavGol

    #     # FIXED: Fit and evaluate CubicSpline on original for smoothing before detection
    #     orig_sorted = original_df.sort_values('frame').drop_duplicates(subset=['frame'], keep='first')  # FIXED: Drop dups for strict increasing
    #     num_unique = len(orig_sorted)
    #     if num_unique >= 3:
    #         frames_orig = orig_sorted['frame'].values
    #         cx_orig = orig_sorted['cx'].values
    #         cy_orig = orig_sorted['cy'].values
    #         try:
    #             if len(np.unique(frames_orig)) == len(frames_orig):  # Confirm strict increasing
    #                 spline_x = CubicSpline(frames_orig, cx_orig)
    #                 spline_y = CubicSpline(frames_orig, cy_orig)
    #                 # FIXED: Always evaluate spline at all frames (override originals for smooth curve, no kinks)
    #                 df_full['cx'] = [spline_x(f) for f in df_full['frame']]
    #                 df_full['cy'] = [spline_y(f) for f in df_full['frame']]
    #                 # Set method='YOLO' for all (smoothed)
    #                 df_full['method'] = 'YOLO'
    #                 smoothing_method = "CubicSpline"
    #                 print(f"Smoothed within span using {smoothing_method} on {num_unique} unique original points ({span_frames - num_original} gaps filled)")
    #             else:
    #                 raise ValueError("Frames not strictly increasing after dedup")
    #         except Exception as e:
    #             print(f"CubicSpline fit error: {e}, falling back to linear")
    #             smoothing_method = "linear"
    #     else:
    #         # Fallback: linear interp within span (now on sorted)
    #         df_full['cx'] = df_full['cx'].interpolate(method='linear')
    #         df_full['cy'] = df_full['cy'].interpolate(method='linear')
    #         # FIXED: Limited ffill/bfill to fill end NaNs (1 step, within span; no extrapolation)
    #         df_full['cx'] = df_full['cx'].ffill(limit=1).bfill(limit=1)
    #         df_full['cy'] = df_full['cy'].ffill(limit=1).bfill(limit=1)
    #         df_full['method'] = df_full['method'].fillna('YOLO')
    #         smoothing_method = "linear"
    #         print(f"Smoothed within span using {smoothing_method} ({span_frames - num_original} gaps filled)")

    #     # FIXED: Post-spline SavGol filter to reduce kinks (applied after spline for final smoothness)
    #     df_for_detection = df_full.copy()  # Spline-only for accurate peak detection
    #     n_points = len(df_full)
    #     nan_before_savgol = df_full[['cx', 'cy']].isna().sum().sum()
    #     if nan_before_savgol > 0:
    #         print(f"Warning: {nan_before_savgol} NaNs before SavGol; filling with linear first")
    #         df_full['cx'] = df_full['cx'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
    #         df_full['cy'] = df_full['cy'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
    #     if n_points >= 5:  # Min for reasonable SavGol
    #         window_length = min(11, n_points // 2 * 2 + 1)  # Odd, default 11 or adaptive
    #         polyorder = 2
    #         try:
    #             df_full['cx'] = savgol_filter(df_full['cx'].values, window_length=window_length, polyorder=polyorder)
    #             df_full['cy'] = savgol_filter(df_full['cy'].values, window_length=window_length, polyorder=polyorder)
    #             print(f"Applied SavGol filter: window={window_length}, order={polyorder} on {n_points} points")
    #         except Exception as e:
    #             print(f"SavGol filter error: {e}, skipping")
    #     else:
    #         print("Skipped SavGol: too few points")

    #     # FIXED: Check and handle remaining NaNs post-SavGol
    #     nan_after = df_full[['cx', 'cy']].isna().sum().sum()
    #     if nan_after > 0:
    #         print(f"Warning: {nan_after} NaNs after SavGol at frames: {df_full[df_full['cx'].isna() | df_full['cy'].isna()]['frame'].tolist()}")
    #         # Fill last resort: mean of non-NaN
    #         df_full['cx'] = df_full['cx'].fillna(df_full['cx'].mean())
    #         df_full['cy'] = df_full['cy'].fillna(df_full['cy'].mean())
    #     print(f"Final NaNs in df_full: {df_full[['cx', 'cy']].isna().sum().sum()}")

    #     # FIXED: Update ball_detections_df to SavGol-smoothed within-span DF (no dropna, all filled)
    #     self.ball_detections_df = df_full.copy()
    #     print(f"Pre-detection DF: {len(self.ball_detections_df)} points (smoothed)")

    #     # Detect pitching and impact (now on pre-smoothed DF within span)
    #     detection_result = detect_pitch_and_impact(
    #         self.ball_detections_df, 
    #         min_decrease_frames=1, 
    #         vel_win=5, 
    #         prom_mult=1.0, 
    #         scale_method='mad',
    #         use_second_candidate=False  # Adjust as needed
    #     )
        
    #     pitching_frame = detection_result['pitching_frame']
    #     impact_frame = detection_result['impact_frame']
    #     is_full_toss = detection_result['is_full_toss']
    #     dynamic_threshold = detection_result['dynamic_threshold']
    #     self.PITCH_FRAME = pitching_frame
    #     self.IMPACT_FRAME = impact_frame
    #     self.HITTING_FRAME = impact_frame + 1 if impact_frame else 0
    #     self.FULL_TOSS_FLAG = is_full_toss
    #     print("Here")           
    #     if pitching_frame is None and impact_frame is None:
    #         return (False, "Pitching or impact not detected")
        
    #     print(f"Detected: Pitching frame {pitching_frame}, Impact frame {impact_frame}, Full toss: {is_full_toss}, Threshold: {dynamic_threshold}")

    #     # FIXED: Rebuild positions_per_frame: Only within span (None/empty outside [min_frame, max_frame])
    #     # Reset to full total_frames
    #     self.positions_per_frame = [None] * total_frames
    #     dropped_rows = 0
    #     # FIXED: Clean loop over iterrows() with NaN guard
    #     for _, row in self.ball_detections_df.iterrows():
    #         if pd.isna(row['cx']) or pd.isna(row['cy']):
    #             dropped_rows += 1
    #             continue  # Skip NaN (should be 0 now)
    #         frame_idx = int(row['frame']) - 1  # 0-based
    #         if 0 <= frame_idx < total_frames:
    #             self.positions_per_frame[frame_idx] = [(int(row['cx']), int(row['cy']))]

    #     if dropped_rows > 0:
    #         print(f"Warning: Dropped {dropped_rows} rows with NaN in positions rebuild")

    #     # FIXED: Debug print for set positions (check span and post specifically)
    #     span_positions = [p for p in self.positions_per_frame[min_frame-1 : max_frame] if p is not None]
    #     print(f"Positions set in span {min_frame}-{max_frame}: {len(span_positions)} / {span_frames}")
    #     if pitching_frame and impact_frame:
    #         post_start = pitching_frame  # 1-based, post from pitching+1
    #         post_count = impact_frame - pitching_frame
    #         actual_post_set = [p for p in self.positions_per_frame[pitching_frame : impact_frame] if p is not None]  # 0-based slice for frames pitching to impact-1
    #         print(f"Post positions (frames {pitching_frame+1} to {impact_frame}): expected {post_count}, set {len(actual_post_set)}")

    #     # Find pitch and impact points (using smoothed DF; handle empty/NaN)
    #     pitch_row = self.ball_detections_df[self.ball_detections_df['frame'] == pitching_frame]
    #     impact_row = self.ball_detections_df[self.ball_detections_df['frame'] == impact_frame]
        
    #     if not pitch_row.empty and not pitch_row.iloc[0][['cx', 'cy']].isna().all():
    #         self.PITCH_POINT = (int(pitch_row.iloc[0]['cx']), int(pitch_row.iloc[0]['cy']))
    #     else:
    #         print("Warning: No valid pitch row found; using fallback")
    #         self.PITCH_POINT = None
        
    #     if not impact_row.empty and not impact_row.iloc[0][['cx', 'cy']].isna().all():
    #         self.IMPACT_POINT = (int(impact_row.iloc[0]['cx']), int(impact_row.iloc[0]['cy']))
    #     else:
    #         print("Warning: No valid impact row found; using fallback")
    #         self.IMPACT_POINT = None

    #     # Compute y_limit for extension
    #     y_limit = None
    #     if self.PITCH_POINT and self.DETECTED_BOXES:
    #         _, y_limit = self.prediction_extention_point(self.DETECTED_BOXES, self.frames[-1].copy(), self.PITCH_POINT)
    #         print("Computed y_limit:", y_limit)

    #     # Second pass: Render with trajectories (connects smoothed points within span; skips outside, controlled by originals)
    #     self.render_video_with_trajectories(pitching_frame, impact_frame, y_limit)

    #     # FIXED: Success if smoothed points exist and pitching/impact in span
    #     if len(self.ball_detections_df) < 3 or pitching_frame < min_frame or impact_frame > max_frame:
    #         return (False, "Pitch Bounce or post trajectory not detected")

    #     # Compute temp for seaming deviation (on smoothed post positions; extract post from positions_per_frame)
    #     post_positions = [self.positions_per_frame[f-1] for f in range(pitching_frame + 1, impact_frame + 1) if f-1 < total_frames and self.positions_per_frame[f-1]]
    #     temp = []
    #     prev = 0
    #     for pos in post_positions:
    #         if pos:
    #             curr_x = pos[0][0]
    #             if prev != 0:
    #                 temp.append(abs(prev - curr_x))
    #             prev = curr_x
    #     print("temp", temp)

    #     return (True, "successfully done")
    def process_video(self):
        """
        Orchestrates data collection and rendering post-detection.
        FIXED: Handle full toss (is_full_toss=True): no pitching (pitching_frame=None), only impact; trajectory grows to impact (treat as single growing phase), no post bounce, extension from impact if needed.
        - If full toss: Set effective_pitch_frame = min_frame (start span as "pre"), skip pre/post split, render growing to impact only (no connection/post), y_limit from impact or skip.
        - Success: Skip pitching_frame checks if full toss (only validate impact in span).
        - Post positions/temp: Skip if full toss or pitching None (seaming=None OK).
        - PITCH_POINT=None, PITCH_BOUNCE=False; IMPACT_POINT set.
        - Render: Pass effective_pitch_frame=impact_frame (no pre), impact_frame as is; y_limit computed from IMPACT_POINT if PITCH_POINT None.
        - HITTING_FRAME=impact_frame +1; FULL_TOSS_FLAG=True.
        """
        # First pass: Collect data without drawing
        total_frames = self._collect_data_from_video(draw_bboxes=False)  # Set True if want bboxes in output

        if len(self.ball_detections_df) < 3:
            return (False, "Insufficient ball detections")

        # FIXED: Validate DETECTED_BOXES before proceeding
        if len(self.DETECTED_BOXES) != 2 or len(self.DETECTED_BOXES[0]) != 4 or len(self.DETECTED_BOXES[1]) != 4:
            print("Warning: Invalid stump detection. DETECTED_BOXES:", self.DETECTED_BOXES)
            return (False, "Stump detection failed")

        # FIXED: Pre-detection smoothing within detection span (no outside addition)
        original_df = self.ball_detections_df.copy()  # Original detections only
        num_original = len(original_df)
        
        if num_original < 2:
            return (False, "Too few detections for smoothing")
        # Integrate outlier removal here
        # original_df, outliers_removed = remove_outliers_hybrid(original_df)
        # num_outliers = outliers_removed.sum()
        # print(f"Removed {num_outliers} outliers using hybrid method")
        # num_original -= num_outliers  # Update count after removal
        # min_frame = int(original_df['frame'].min())
        # max_frame = int(original_df['frame'].max())
        # span_frames = max_frame - min_frame + 1
        # print(f"Detection span: frames {min_frame} to {max_frame} ({num_original} original points after outlier removal)")

        min_frame = int(original_df['frame'].min())
        max_frame = int(original_df['frame'].max())
        span_frames = max_frame - min_frame + 1
        print(f"Detection span: frames {min_frame} to {max_frame} ({num_original} original points)")

        # FIXED: Track original frames for rendering control
        self.original_frames = sorted(original_df['frame'].unique().tolist())
        print(f"Original YOLO frames: {self.original_frames}")

        # Create base df_full for span frames (will fill all within span)
        span_frames_list = list(range(min_frame, max_frame + 1))
        df_full = pd.DataFrame({'frame': span_frames_list})

        # Merge original to df_full (NaNs for gaps within span)
        df_full = df_full.merge(original_df[['frame', 'cx', 'cy', 'method']], on='frame', how='left')
        df_full = df_full.sort_values('frame').reset_index(drop=True)  # FIXED: Ensure ordered for interp/SavGol

        # FIXED: Fit and evaluate CubicSpline on original for smoothing before detection
        orig_sorted = original_df.sort_values('frame').drop_duplicates(subset=['frame'], keep='first')  # FIXED: Drop dups for strict increasing
        num_unique = len(orig_sorted)
        if num_unique >= 3:
            frames_orig = orig_sorted['frame'].values
            cx_orig = orig_sorted['cx'].values
            cy_orig = orig_sorted['cy'].values
            try:
                if len(np.unique(frames_orig)) == len(frames_orig):  # Confirm strict increasing
                    spline_x = CubicSpline(frames_orig, cx_orig)
                    spline_y = CubicSpline(frames_orig, cy_orig)
                    # FIXED: Always evaluate spline at all frames (override originals for smooth curve, no kinks)
                    df_full['cx'] = [spline_x(f) for f in df_full['frame']]
                    df_full['cy'] = [spline_y(f) for f in df_full['frame']]
                    # Set method='YOLO' for all (smoothed)
                    df_full['method'] = 'YOLO'
                    smoothing_method = "CubicSpline"
                    print(f"Smoothed within span using {smoothing_method} on {num_unique} unique original points ({span_frames - num_original} gaps filled)")
                else:
                    raise ValueError("Frames not strictly increasing after dedup")
            except Exception as e:
                print(f"CubicSpline fit error: {e}, falling back to linear")
                smoothing_method = "linear"
        else:
            # Fallback: linear interp within span (now on sorted)
            df_full['cx'] = df_full['cx'].interpolate(method='linear')
            df_full['cy'] = df_full['cy'].interpolate(method='linear')
            # FIXED: Limited ffill/bfill to fill end NaNs (1 step, within span; no extrapolation)
            df_full['cx'] = df_full['cx'].ffill(limit=1).bfill(limit=1)
            df_full['cy'] = df_full['cy'].ffill(limit=1).bfill(limit=1)
            df_full['method'] = df_full['method'].fillna('YOLO')
            smoothing_method = "linear"
            print(f"Smoothed within span using {smoothing_method} ({span_frames - num_original} gaps filled)")

        # FIXED: Post-spline SavGol filter to reduce kinks (applied after spline for final smoothness)
        df_for_detection = df_full.copy()  # Spline-only for accurate peak detection
        n_points = len(df_full)
        nan_before_savgol = df_full[['cx', 'cy']].isna().sum().sum()
        if nan_before_savgol > 0:
            print(f"Warning: {nan_before_savgol} NaNs before SavGol; filling with linear first")
            df_full['cx'] = df_full['cx'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
            df_full['cy'] = df_full['cy'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
        if n_points >= 5:  # Min for reasonable SavGol
            window_length = min(11, n_points // 2 * 2 + 1)  # Odd, default 11 or adaptive
            polyorder = 2
            try:
                df_full['cx'] = savgol_filter(df_full['cx'].values, window_length=window_length, polyorder=polyorder)
                df_full['cy'] = savgol_filter(df_full['cy'].values, window_length=window_length, polyorder=polyorder)
                print(f"Applied SavGol filter: window={window_length}, order={polyorder} on {n_points} points")
            except Exception as e:
                print(f"SavGol filter error: {e}, skipping")
        else:
            print("Skipped SavGol: too few points")

        # FIXED: Check and handle remaining NaNs post-SavGol
        nan_after = df_full[['cx', 'cy']].isna().sum().sum()
        if nan_after > 0:
            print(f"Warning: {nan_after} NaNs after SavGol at frames: {df_full[df_full['cx'].isna() | df_full['cy'].isna()]['frame'].tolist()}")
            # Fill last resort: mean of non-NaN
            df_full['cx'] = df_full['cx'].fillna(df_full['cx'].mean())
            df_full['cy'] = df_full['cy'].fillna(df_full['cy'].mean())
        print(f"Final NaNs in df_full: {df_full[['cx', 'cy']].isna().sum().sum()}")

        # FIXED: Update ball_detections_df to SavGol-smoothed within-span DF (no dropna, all filled)
        self.ball_detections_df = df_full.copy()
        print(f"Pre-detection DF: {len(self.ball_detections_df)} points (smoothed)")

        # Detect pitching and impact (now on pre-smoothed DF within span)
        detection_result = detect_pitch_and_impact(
            self.ball_detections_df, 
            min_decrease_frames=1, 
            vel_win=5, 
            prom_mult=1.0, 
            scale_method='mad',
            use_second_candidate=True  # Adjust as needed
        )
        
        pitching_frame = detection_result['pitching_frame']
        impact_frame = detection_result['impact_frame']
        is_full_toss = detection_result['is_full_toss']
        dynamic_threshold = detection_result['dynamic_threshold']
        self.PITCH_FRAME = pitching_frame
        self.IMPACT_FRAME = impact_frame
        self.HITTING_FRAME = impact_frame + 2 if impact_frame else 0
        self.FULL_TOSS_FLAG = is_full_toss
        # print("Here")          
        if pitching_frame is None and impact_frame is None:
            return (False, "Pitching or impact not detected")
        
        print(f"Detected: Pitching frame {pitching_frame}, Impact frame {impact_frame}, Full toss: {is_full_toss}, Threshold: {dynamic_threshold}")

        # FIXED: Rebuild positions_per_frame: Only within span (None/empty outside [min_frame, max_frame])
        # Reset to full total_frames
        self.positions_per_frame = [None] * total_frames
        dropped_rows = 0
        # FIXED: Clean loop over iterrows() with NaN guard
        for _, row in self.ball_detections_df.iterrows():
            if pd.isna(row['cx']) or pd.isna(row['cy']):
                dropped_rows += 1
                continue  # Skip NaN (should be 0 now)
            frame_idx = int(row['frame']) - 1  # 0-based
            if 0 <= frame_idx < total_frames:
                self.positions_per_frame[frame_idx] = [(int(row['cx']), int(row['cy']))]

        if dropped_rows > 0:
            print(f"Warning: Dropped {dropped_rows} rows with NaN in positions rebuild")

        # FIXED: Debug print for set positions (check span and post specifically)
        span_positions = [p for p in self.positions_per_frame[min_frame-1 : max_frame] if p is not None]
        print(f"Positions set in span {min_frame}-{max_frame}: {len(span_positions)} / {span_frames}")
        post_count = 0
        actual_post_set = []
        if pitching_frame and impact_frame:
            post_start = pitching_frame  # 1-based, post from pitching+1
            post_count = impact_frame - pitching_frame
            actual_post_set = [p for p in self.positions_per_frame[pitching_frame : impact_frame] if p is not None]  # 0-based slice for frames pitching to impact-1
            print(f"Post positions (frames {pitching_frame+1} to {impact_frame}): expected {post_count}, set {len(actual_post_set)}")
        elif is_full_toss and impact_frame:
            print(f"Full toss: Growing trajectory to impact {impact_frame}, no post")

        # FIXED: For full toss, PITCH_POINT=None, PITCH_BOUNCE=False
        self.PITCH_BOUNCE = bool(pitching_frame is not None)  # False for full toss

        # Find pitch and impact points (using smoothed DF; handle empty/NaN)
        pitch_row = self.ball_detections_df[self.ball_detections_df['frame'] == pitching_frame] if pitching_frame else pd.DataFrame()
        impact_row = self.ball_detections_df[self.ball_detections_df['frame'] == impact_frame]
        
        if not pitch_row.empty and not pitch_row.iloc[0][['cx', 'cy']].isna().all():
            self.PITCH_POINT = (int(pitch_row.iloc[0]['cx']), int(pitch_row.iloc[0]['cy']))
        else:
            print("Warning: No valid pitch row found; using fallback")
            self.PITCH_POINT = None
        
        if not impact_row.empty and not impact_row.iloc[0][['cx', 'cy']].isna().all():
            self.IMPACT_POINT = (int(impact_row.iloc[0]['cx']), int(impact_row.iloc[0]['cy']))
        else:
            print("Warning: No valid impact row found; using fallback")
            self.IMPACT_POINT = self.PITCH_POINT

        # Compute y_limit for extension (for full toss, use IMPACT_POINT if PITCH_POINT None)
        y_limit = None
        start_point = self.PITCH_POINT if self.PITCH_POINT else self.IMPACT_POINT
        if start_point and self.DETECTED_BOXES:
            _, y_limit = self.prediction_extention_point(self.DETECTED_BOXES, self.frames[-1].copy(), start_point)
            print("Computed y_limit:", y_limit)

        # FIXED: For full toss, effective_pitch_frame = impact_frame (no pre/post split, grow to impact)
        effective_pitch_frame = pitching_frame if pitching_frame else impact_frame
        if is_full_toss and impact_frame:
            effective_pitch_frame = impact_frame  # Treat impact as end of "growing" phase
            pitching_frame_for_render = None  # Pass None to signal full toss in render

        # Second pass: Render with trajectories (connects smoothed points within span; skips outside, controlled by originals)
        self.render_video_with_trajectories(pitching_frame_for_render if 'pitching_frame_for_render' in locals() else pitching_frame, impact_frame, y_limit)

        # FIXED: Success if smoothed points exist; for full toss, skip pitching checks (only impact in span)
        if len(self.ball_detections_df) < 3:
            return (False, "Insufficient smoothed points")
        if not is_full_toss and (pitching_frame is None or pitching_frame < min_frame or impact_frame > max_frame):
            return (False, "Pitch Bounce or post trajectory not detected")
        if is_full_toss and (impact_frame is None or impact_frame > max_frame):
            return (False, "Impact not detected for full toss")

        # FIXED: Compute temp for seaming deviation (skip for full toss or no post)
        temp = []
        if not is_full_toss and pitching_frame and impact_frame:
            post_positions = [self.positions_per_frame[f-1] for f in range(pitching_frame + 1, impact_frame + 1) if f-1 < total_frames and self.positions_per_frame[f-1]]
            prev = 0
            for pos in post_positions:
                if pos:
                    curr_x = pos[0][0]
                    if prev != 0:
                        temp.append(abs(prev - curr_x))
                    prev = curr_x
            self.seaming = np.mean(temp) if temp else None  # Set seaming
        else:
            self.seaming = None
        print("temp", temp)
        print("Seaming:", self.seaming)

        return (True, "successfully done")
    # ... (other functions unchanged)

    # ... (rest of methods unchanged except fixes below)
    def remove_extra_detections(self, object_positions):
        object_positions.reverse()
        prev = float('inf')
        for ind , pos in enumerate(object_positions):
            if pos[0][1] > prev:
                break
            prev = pos[0][1]
        object_positions = object_positions[:ind]
        object_positions.reverse()
        return object_positions

    # def prediction_extention_point(self, detected_boxes, Image, Pitchpoint):
    #     # FIXED: Validate input
    #     if len(detected_boxes) < 2 or len(detected_boxes[0]) != 4 or len(detected_boxes[1]) != 4:
    #         print("Invalid detected_boxes for prediction:", detected_boxes)
    #         return Image, None  # No extension

    #     # Determine batting and bowling stumps
    #     batting_stump = min(detected_boxes, key=lambda stump: stump[1])
    #     bowling_stump = max(detected_boxes, key=lambda stump: stump[1])

    #     # Calculate the portion (original logic)
    #     distance_between_stumps = bowling_stump[1] - batting_stump[2]
    #     portion_12_42 = int(distance_between_stumps)  # As in code
    #     y_coordinate_12_42 = batting_stump[1] + portion_12_42
        
    #     # Percentage calculation
    #     ball_pitch_Y_value = Pitchpoint[1]
    #     batting_stump_bottom = batting_stump[3]
    #     if y_coordinate_12_42 == batting_stump_bottom:  # Avoid div/0
    #         return Image, batting_stump_bottom
    #     percentage = ((ball_pitch_Y_value - batting_stump_bottom) / (y_coordinate_12_42 - batting_stump_bottom)) * 100

    #     batting_stump_top = batting_stump[1]
    #     range_top_bottom = batting_stump_bottom - batting_stump_top
    #     y_value_from_bottom = int(batting_stump_bottom - (percentage / 100) * range_top_bottom)

    #     print("y_value_from_bottom:", y_value_from_bottom)
    #     return Image, y_value_from_bottom
    def prediction_extention_point(self, detected_boxes, Image, Pitchpoint):
        """
        FIXED: Refined logic for y_limit calculation in LBW projection.
        - Assumes OpenCV coords: y increases downward (0 at top).
        - Batting stump: closer to camera (higher y for bottom if perspective view).
        - bowling_stump[1] (top y) - batting_stump[3] (bottom y) approximates pitch length projection.
        - 'portion_12_42': Distance along y for full pitch (to ~1.2-1.42m stumps height equivalent).
        - y_coordinate_12_42: Projected y at far stumps top from batting top + portion.
        - Percentage: Fraction of pitch height at pitching point (from bottom to apex relative to full).
        - y_value_from_bottom: Interpolated hit height on batting stumps (bottom - fraction * stumps height).
        - This projects where ball would hit stumps if continuing linearly from pitch height (simplified DRS-like).
        - Guards: Clamps percentage to [0,100], handles div/0, ensures y_limit within stumps bounds.
        """
        # FIXED: Validate input
        if len(detected_boxes) < 2 or len(detected_boxes[0]) != 4 or len(detected_boxes[1]) != 4:
            print("Invalid detected_boxes for prediction:", detected_boxes)
            return Image, None  # No extension

        # Assume sorted by y-position: batting (near, higher y bottom), bowling (far, lower y top in perspective)
        # FIXED: Better sorting: by average y (center) assuming perspective distortion
        avg_y = [((box[1] + box[3]) / 2) for box in detected_boxes]
        sort_idx = np.argsort(avg_y)
        batting_stump = detected_boxes[sort_idx[0]]  # Nearer stumps (higher avg y)
        bowling_stump = detected_boxes[sort_idx[1]]  # Farther stumps (lower avg y)

        # FIXED: Accurate distance: vertical projection from batting bottom to bowling top
        # (In pitch view, this approximates length of pitch segment)
        distance_between_stumps = abs(bowling_stump[1] - batting_stump[3])  # y_top_bowl - y_bottom_bat
        portion_12_42 = max(0, int(distance_between_stumps))  # Ensure non-negative
        y_coordinate_12_42 = batting_stump[1] + portion_12_42  # From batting top, add portion to reach far projection

        # Pitch height relative to stumps
        ball_pitch_Y_value = Pitchpoint[1]
        batting_stump_bottom = batting_stump[3]
        batting_stump_top = batting_stump[1]
        stump_height = batting_stump_bottom - batting_stump_top  # Height of stumps in pixels

        # FIXED: Guard div/0 and clamp
        if portion_12_42 == 0 or stump_height == 0:
            print("Degenerate stumps geometry; using mid-stump height")
            y_value_from_bottom = (batting_stump_top + batting_stump_bottom) // 2
            self.y_limit = y_value_from_bottom
            return Image,y_value_from_bottom

        # FIXED: Percentage: Normalize pitch height above bottom relative to full pitch projection
        # (If ball pitches high, % high; low -> low hit projection)
        denom = y_coordinate_12_42 - batting_stump_bottom
        if denom <= 0:
            percentage = 100  # Full height if degenerate
        else:
            raw_pct = ((ball_pitch_Y_value - batting_stump_bottom) / denom) * 100
            percentage = max(0, min(100, raw_pct))  # Clamp to [0,100]

        # FIXED: Interpolate hit y on stumps: from bottom up by (100 - percentage) * height
        # (High pitch -> high hit; low pitch -> low hit)
        y_value_from_bottom = int(batting_stump_bottom - (percentage / 100) * stump_height)

        # FIXED: Ensure within stumps bounds
        y_value_from_bottom = max(batting_stump_top, min(batting_stump_bottom, y_value_from_bottom))
        self.y_limit = y_value_from_bottom  
        print(f"✅ Stored y_limit = {self.y_limit} (batting stump range {batting_stump_top}-{batting_stump_bottom})")

        # print(f"Stumps: Batting {batting_stump}, Bowling {bowling_stump}")
        # print(f"Pitch Y: {ball_pitch_Y_value}, Portion: {portion_12_42}, Percentage: {percentage:.2f}")
        # print("y_value_from_bottom:", y_value_from_bottom)
        return Image, y_value_from_bottom
    
    def check_point_in_polygon(self, detected_boxes, point):
        # FIXED: Validate and handle short detected_boxes
        if len(detected_boxes) != 2 or len(detected_boxes[0]) != 4 or len(detected_boxes[1]) != 4:
            print("Invalid detected_boxes for polygon check:", detected_boxes)
            return False

        detected_boxes = sorted(detected_boxes, key=lambda box: box[1])  # Sort by y1

        (x1a, y1a, x2a, y2a), (x1b, y1b, x2b, y2b) = detected_boxes
        if x2a > x2b: 
            polygon_points = [
                [x1a, y1a],  # Upper left of first box
                [x2a, y1a],  # Upper right of first box
                [x2a, y2a],  # Lower right of first box
                [x2b, y2b],  # Lower right of second box
                [x1b, y2b],  # Lower left of second box
            ]
        elif x2a < x2b:
            polygon_points = [
                [x1a, y1a],  # Upper left of first box
                [x2a, y1a],  # Upper right of first box
                [x2b, y2b],  # Lower right of second box
                [x1b, y2b],  # Lower left of second box
                [x1a, y2a],  # Lower left of first box
            ]
        else:
            polygon_points = [
                [x1a, y1a],  # Upper left of first box
                [x2a, y1a],  # Upper right of first box
                [x2a, y2a],  # Lower right of first box
                [x2b, y2b],  # Lower right of second box
                [x1b, y2b],  # Lower left of second box
                [x1a, y2a],  # Lower left of first box
            ]

        polygon = np.array(polygon_points, np.int32).reshape((-1, 1, 2))
        result = cv2.pointPolygonTest(polygon, point, False)
        return result

    def check_point_in_polygon_or_side(self, detected_boxes, point, righty=True):
        # FIXED: Validate and handle short detected_boxes
        if len(detected_boxes) != 2 or len(detected_boxes[0]) != 4 or len(detected_boxes[1]) != 4:
            print("Invalid detected_boxes for side check:", detected_boxes)
            return False

        detected_boxes = sorted(detected_boxes, key=lambda box: box[1])

        (x1a, y1a, x2a, y2a), (x1b, y1b, x2b, y2b) = detected_boxes
        polygon = [
            [x2a, y2a],  # Lower right of first box
            [x2b, y2b],  # Lower right of second box
            [x1b, y2b],  # Lower left of second box
            [x1a, y2a],  # Lower left of first box
        ]
        _, y = point
        x_values = []

        for i in range(len(polygon)):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i + 1) % len(polygon)]

            if min(y1, y2) <= y <= max(y1, y2) and y1 != y2:
                x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                x_values.append(x)

        x_values = sorted(x_values)
        if len(x_values) == 2:
            if x_values[0] <= point[0] and point[0] <= x_values[1]:
                return "INLINE"
            # elif  x_values[0] == point[0] or  point[0] == x_values[1]:
            #     return "UMPIRE'S CALL"
            elif point[0] < x_values[0]:
                return "OUTSIDE OFF" if righty else "OUTSIDE LEG"
            elif point[0] > x_values[1]:
                return "OUTSIDE LEG" if righty else "OUTSIDE OFF"
        print("Pitching point is above the base of Batting Stump: Detections are improper")
        return False

    def hitting_stumps(self, stump_coordinates, point):
        # FIXED: Handle if no stumps
        if len(stump_coordinates) < 2:
            return "MISSING"

        # Combine both stumps into one polygon (bottom area)
        (x1a, y1a, x2a, y2a), (x1b, y1b, x2b, y2b) = stump_coordinates

        # Ensure left-right order
        if x1a > x1b:
            x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b = x1b, y1b, x2b, y2b, x1a, y1a, x2a, y2a

        polygon_points = np.array([
            [x1a, y1a],  # Upper left of stump A
            [x2b, y1b],  # Upper right of stump B
            [x2b, y2b],  # Lower right of stump B
            [x1a, y2a],  # Lower left of stump A
        ], np.int32).reshape((-1, 1, 2))

        result = cv2.pointPolygonTest(polygon_points, point, False)
        print(f"[HittingCheck] Ball at {point}, stump box={polygon_points.reshape(-1,2).tolist()}, result={result}")


        if result > 0:
            return "HITTING"
        elif result == 0:
            return "UMPIRE'S CALL"
        else:
            return "MISSING"


    def draw_result(self, player = True, umpirecall = False):
        # FIXED: Handle invalid points/stumps gracefully
        if self.IMPACT_POINT is None and self.PITCH_POINT is None:
            print("Skipping draw_result: Missing points")
            return

        if len(self.DETECTED_BOXES) != 2:
            print("Skipping draw_result: Invalid stumps")
            return

        impact = self.check_point_in_polygon(self.DETECTED_BOXES, self.IMPACT_POINT)
        if self.PITCH_POINT is not None:
            if player == True:
                pitching = self.check_point_in_polygon_or_side(self.DETECTED_BOXES, self.PITCH_POINT, True)
            else:
                pitching = self.check_point_in_polygon_or_side(self.DETECTED_BOXES, self.PITCH_POINT, False)
            pitching_text = pitching
        else:
            pitching_text = "Not Pitching"
        hitting_text = self.hitting_stumps(self.DETECTED_BOXES, self.HITTING_STUMPS or self.IMPACT_POINT)  # Fallback to IMPACT if no extension
        # impact_text = "INLINE" if impact else "OUTSIDE"
        impact_text = "INLINE" if impact == 1 else ("UMPIRE'S CALL" if impact == 0 else "OUTSIDE")



        print(f"Results - Pitching: {pitching_text}, Impact: {impact_text}, Hitting: {hitting_text}")




        if pitching_text == "OUTSIDE OFF":
            self.PITCHING_RESULT = 0 
        elif pitching_text == "INLINE":
            self.PITCHING_RESULT = 1
        elif pitching_text == "OUTSIDE LEG":
            self.PITCHING_RESULT = 2
        #elif pitching_text == "UMPIRE'S CALL":
        #    self.PITCHING_RESULT = 3
        else:
            self.PITCHING_RESULT = -1  # INVALID
        
        if impact_text == "INLINE":
            self.IMPACT_RESULT = 0
        elif impact_text == "OUTSIDE":
            self.IMPACT_RESULT = 1
        elif impact_text == "UMPIRE'S CALL":
            self.IMPACT_RESULT = 2
        else:
            print("IMPACT ERROR !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            self.IMPACT_RESULT = None  # INVALID
        
        if hitting_text == "HITTING":
            self.HITTING_RESULT = 0
        elif hitting_text == "MISSING":
            self.HITTING_RESULT = 1
        elif hitting_text == "UMPIRE'S CALL":
            self.HITTING_RESULT = 1
        else:
            self.HITTING_RESULT = None
        
        # # Define font and styling attributes
        # font = cv2.FONT_HERSHEY_SIMPLEX
        # font_scale = 0.8
        # font_thickness = 2
        # colors = {
        #     "header_bg": (0, 0, 0),
        #     "text": (255, 255, 255),
        #     "border": (200, 200, 200),
        #     "result_bg_red": (0, 0, 255),
        #     "result_bg_green": (0, 255, 0),
        # }
        # line_type = cv2.LINE_AA

        # texts = [
        #     ("WICKETS", hitting_text, hitting_text == "HITTING"),
        #     ("IMPACT", impact_text, impact >= 0),
        #     ("PITCHING", pitching_text, pitching == "INLINE" or pitching == "OUTSIDE OFF"),
        # ]

        # if self.RESULT_FRAME is None:
        #     print("No RESULT_FRAME available")
        #     return

        # x_offset, y_offset = 20, 50
        # box_width, box_height = 220, 50
        # spacing = 10

        # def draw_box_with_text(frame, top_left, width, height, bg_color, text, text_color):
        #     text = str(text)
        #     bottom_right = (top_left[0] + width, top_left[1] + height)
        #     cv2.rectangle(frame, top_left, bottom_right, colors["border"], thickness=2)
        #     cv2.rectangle(frame, (top_left[0] + 2, top_left[1] + 2), 
        #                   (bottom_right[0] - 2, bottom_right[1] - 2), bg_color, thickness=-1)
            
        #     text_size, _ = cv2.getTextSize(text, font, font_scale, font_thickness)
        #     text_x = top_left[0] + (width - text_size[0]) // 2
        #     text_y = top_left[1] + (height + text_size[1]) // 2
        #     cv2.putText(frame, text, (text_x, text_y), font, font_scale, text_color, font_thickness, line_type)

        # for header, result, success in texts:
        #     result_bg_color = colors["result_bg_red"] if success else colors["result_bg_green"]
            
        #     draw_box_with_text(self.RESULT_FRAME, (x_offset, y_offset), box_width, box_height, colors["header_bg"], header, colors["text"])
        #     draw_box_with_text(self.RESULT_FRAME, (x_offset, y_offset + box_height), box_width, box_height, result_bg_color, result, colors["text"])
            
        #     y_offset += 2 * box_height + spacing

        # cv2.imwrite(self.output_image_path, self.RESULT_FRAME)

    def get_result(self, input_video_path, stump_img_path,output_dir, righty = True):
        try:
            self.input_video_path = input_video_path
            self.stump_img_path = stump_img_path
            self.output_video_path = os.path.join(
    output_dir,
    "intermediate_output_" + os.path.basename(self.input_video_path)
)
            # self.output_video_path = "intermediate_output_" + os.path.basename(self.input_video_path)
            print("Output video will be saved to:", self.output_video_path)
            
            if not os.path.exists(self.stump_img_path):
                raise FileNotFoundError("Stump image file does not exist. Check the path.")

            stump_img = cv2.imread(self.stump_img_path)
            if stump_img is None:
                raise ValueError("Stump image could not be loaded. It might be corrupted.")

            height, width = stump_img.shape[:2]
            # print("Stump image dimensions:", width, height,stump_img.shape)
            
            if not os.path.exists(self.input_video_path):
                raise FileNotFoundError("Input video file does not exist. Check the path.")

            cap = cv2.VideoCapture(self.input_video_path)
            if not cap.isOpened():
                raise ValueError("Error opening video file.")

            self.FPS = cap.get(cv2.CAP_PROP_FPS)

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            # output_path_resized = "resized_video.mp4"
            filename = os.path.basename(self.input_video_path)
            output_path_resized = "resized_" + filename
            out = cv2.VideoWriter(output_path_resized, fourcc, self.FPS, (width, height))

            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                resized_frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                out.write(resized_frame)

            cap.release()
            out.release()
            print("Video resizing completed.")
            if not os.path.exists(output_path_resized):
                raise RuntimeError("Resized video was not created successfully.")

            self.input_video_path = output_path_resized

            result = self.process_video()
            # print("Result:", result)total
            if result[0] == False:
                return self.oops_message_img

            self.draw_result(righty)

            # Make sure we have ball detection data
            # if hasattr(self, "ball_detections_df") and not self.ball_detections_df.empty:  # This code is added to generate the csv file 
            #     os.makedirs("output", exist_ok=True)

            #     # Keep only required columns
            #     df_export = self.ball_detections_df[['frame', 'cx', 'cy']].copy()
            #     df_export['predicted'] = 0  # Add a constant 0 column

            #     csv_path = os.path.join("output", "predictions_labelled.csv")
            #     df_export.to_csv(csv_path, index=False)

            #     print(f"\n✅ CSV successfully saved at: {csv_path}")
            #     print(df_export.head())

            # else:
            #     print("⚠️ No ball detections found — CSV not created.")
            # Assume this runs inside your LBWDetectionModel or post-processing function
            
            if hasattr(self, "ball_detections_df") and not self.ball_detections_df.empty:
                os.makedirs("output", exist_ok=True)

                # Copy essential columns
                df_export = self.ball_detections_df[['frame', 'cx', 'cy']].copy()
                df_export['predicted'] = 0

                # --- Load or Fallback JSON for Impact & Hitting frames ---
                json_path = os.path.join("output", "result_output.json")
                impact_frame = None
                hitting_frame = None

                # Prefer reading from self attributes
                if hasattr(self, "IMPACT_FRAME"):
                    impact_frame = int(self.IMPACT_FRAME)
                if hasattr(self, "HITTING_FRAME"):
                    hitting_frame = int(self.HITTING_FRAME)

                # --- Fallback y_limit if needed ---
                y_limit = float(getattr(self, "y_limit", 0))
                print(f"🧩 Impact={impact_frame}, Hitting={hitting_frame}, y_limit={y_limit}")

                # --- Filter and flag trajectory ---
                if impact_frame is not None:
                    # ✅ Keep all frames, just flag the predicted ones
                    df_export.loc[df_export["frame"] >= impact_frame, "predicted"] = 1
                    print(f"ℹ️ Marked frames ≥ {impact_frame} as predicted (post-impact)")
                else:
                    print("⚠️ Impact frame not found — defaulting all to predicted=0")

                if hitting_frame is not None:
                    # ✅ Cut off at hitting frame, but extend to y_limit if needed
                    df_export = df_export[df_export["frame"] <= hitting_frame]
                    print(f"✅ Trajectory cut off exactly at hitting frame {hitting_frame}")

                    # --- If final point not close enough to y_limit, add one ---
                    if not df_export.empty:
                        last_cy = df_export["cy"].iloc[-1]
                        if abs(last_cy - y_limit) > 5:  # tolerance pixels
                            last_cx = df_export["cx"].iloc[-1]
                            last_frame = int(df_export["frame"].iloc[-1]) + 1
                            df_export.loc[len(df_export)] = [last_frame, last_cx, y_limit, 1]
                            print(f"🏁 Extended to stump y_limit={y_limit:.1f} (added frame {last_frame})")
                elif y_limit > 0:
                    # ✅ Direction-aware fallback (no hitting frame)
                    impact_cy = None
                    if impact_frame is not None and impact_frame in df_export["frame"].values:
                        impact_cy = float(df_export.loc[df_export["frame"] == impact_frame, "cy"].values[0])

                    if impact_cy is not None:
                        if impact_cy > y_limit:
                            df_export = df_export[df_export["cy"] >= y_limit]
                            print(f"✅ Clamped (upward motion): kept cy ≥ {y_limit}")
                        else:
                            df_export = df_export[df_export["cy"] <= y_limit]
                            print(f"✅ Clamped (downward motion): kept cy ≤ {y_limit}")
                    else:
                        df_export = df_export[df_export["cy"] >= y_limit]
                        print(f"⚠️ Impact cy unknown — default clamp cy ≥ {y_limit}")

                    # Always add stump contact
                    if not df_export.empty:
                        last_cx = df_export["cx"].iloc[-1]
                        last_frame = int(df_export["frame"].iloc[-1]) + 1
                    else:
                        last_cx = 0
                        last_frame = int(impact_frame or 0) + 1
                    df_export.loc[len(df_export)] = [last_frame, last_cx, y_limit, 1]
                    print(f"🏁 Added virtual stump contact frame {last_frame}, cy={y_limit}")




                # --- Sanitize & Save CSV ---
                df_export.dropna(subset=["cx", "cy"], inplace=True)
                df_export["cx"] = df_export["cx"].clip(lower=0).round(2)
                df_export["cy"] = df_export["cy"].clip(lower=0).round(2)

                if not df_export.empty:
                    last_frame = int(df_export["frame"].iloc[-1])
                    print(f"🛑 CSV writing stopped at frame {last_frame} (cy={df_export['cy'].iloc[-1]})")
                else:
                    print("⚠️ No valid points after filtering!")

                # csv_path = os.path.join("output", "final_trajectory.csv")
                # df_export.to_csv(csv_path, index=False)
                # print(f"✅ CSV saved → {csv_path}")
                # print(df_export.tail(10))

                # Save final points
                self.FINAL_TRAJECTORY_POINTS = df_export

                # --- ✅ Export result_output.json ---
                # try:
                #     from utils.json_exporter import save_results_to_json

                #     result_tuple = (
                #         self.output_image_path,
                #         self.output_video_path,
                #         self.PITCH_FRAME,
                #         self.IMPACT_FRAME,
                #         self.HITTING_FRAME,
                #         self.FULL_TOSS_FLAG,
                #         self.seaming,
                #         self.PITCHING_RESULT,
                #         self.IMPACT_RESULT,
                #         self.HITTING_RESULT
                #     )

                #     save_results_to_json(result_tuple, output_json_path=json_path)
                # except Exception as e:
                #     print(f"⚠️ JSON export failed: {e}")

            else:
                print("⚠️ No ball detections found — CSV not created.")


            return (
                self.output_image_path,
                self.output_video_path,
                self.PITCH_FRAME,
                self.IMPACT_FRAME,
                self.HITTING_FRAME,
                self.FULL_TOSS_FLAG,
                self.seaming,
                self.PITCHING_RESULT,
                self.IMPACT_RESULT,
                self.HITTING_RESULT,
                self.DETECTED_BOXES,
                self.FINAL_TRAJECTORY_POINTS
            )


        except Exception as e:
            # return f"Error: {str(e)}"
            exc_type, exc_obj, exc_tb = sys.exc_info()
            line_number = exc_tb.tb_lineno
            func_name = exc_tb.tb_frame.f_code.co_name
            print(traceback.format_exc())

            return f"Error in function '{func_name}' at line {line_number}: "
    
    def check_stumps(self, stump_img_path):
        try:
            self.stump_img_path = stump_img_path
            # FIXED: Reset DETECTED_BOXES before check
            self.DETECTED_BOXES = []
            self.detect_and_draw_boxes_with_overlay(stump_img_path, stump_img=stump_img_path, class_name='stumps', draw=False)
            # print("Checked DETECTED_BOXES:", self.DETECTED_BOXES)
            if len(self.DETECTED_BOXES) == 2:
                return True
            return False
        except Exception as e:
            return str(e)
