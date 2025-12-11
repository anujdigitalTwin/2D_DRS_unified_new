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
from scipy.interpolate import CubicSpline, interp1d
import warnings
warnings.filterwarnings('ignore')

# Constants for tunability (relaxed outlier thresholds)
CONFIG = {
    'DISTANCE_THRESHOLD': 100,
    'MIN_DETECTIONS': 3,
    'SAVGOL_WINDOW': 11,  # Default for smoothing
    'SAVGOL_POLYORDER': 2,
    'ZSCORE_THRESH': 3.5,  # Relaxed from 2.5 to avoid removing majority
    'DISTANCE_FACTOR': 5.0,  # Relaxed from 3.0
    'PROM_MULT': 1.0,
    'VEL_WIN': 5,
    'SCALE_METHOD': 'mad',
    'USE_SECOND_CANDIDATE': True,
    'MIN_DECREASE_FRAMES': 1,
    'FPS': 30,
    'RESIZE_INTERP': cv2.INTER_AREA,
    'FULL_TOSS_PORTION': 1.2,  # For y_limit in full toss
    'EXTRAP_STEPS': 1,  # Frame step for extrapolation
    'SELECTION_PRIOR_N': 5,  # Use last N points for extrapolation in selection
    'SELECTION_CONF_WEIGHT': 0.3,  # Weight for conf in selection score (0-1)
    'DEFAULT_EXTRAP_FRAMES': 8,  # Default extension if same-frame or no vel
    'EXTRAP_Y_PORTION': 0.15,  # Default y extension fraction if no vel
}

def mad(x: np.ndarray) -> float:
    """Median absolute deviation (robust σ-estimator)."""
    return np.median(np.abs(x - np.median(x)))

def robust_scale(data: np.ndarray, method: str = 'mad', constant: float = 1.4826) -> float:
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

def detect_pitch_and_impact(df: pd.DataFrame, **kwargs) -> dict:
    """Detects pitching (apex) and impact frames from trajectory DataFrame."""
    min_decrease_frames = kwargs.get('min_decrease_frames', CONFIG['MIN_DECREASE_FRAMES'])
    vel_win = kwargs.get('vel_win', CONFIG['VEL_WIN'])
    prom_mult = kwargs.get('prom_mult', CONFIG['PROM_MULT'])
    scale_method = kwargs.get('scale_method', CONFIG['SCALE_METHOD'])
    use_second_candidate = kwargs.get('use_second_candidate', CONFIG['USE_SECOND_CANDIDATE'])
    
    df = df[df['method'] == 'YOLO'].dropna(subset=['cx', 'cy']).copy()
    df['cx_diff'] = df['cx'].diff()
    df['cy_diff'] = df['cy'].diff()
    df = df[~( (df['cx_diff'] == 0) & (df['cy_diff'] == 0) ) ].dropna(subset=['cx_diff', 'cy_diff'])
    df = df.drop(['cx_diff', 'cy_diff'], axis=1)
    
    if df.empty:
        return {'pitching_frame': None, 'impact_frame': None, 'is_full_toss': False, 'dynamic_threshold': 0.0}
    
    frames = df['frame'].values
    cx = df['cx'].values
    cy = df['cy'].values
    
    n = len(cx)
    if n <= 7:
        window_length = 3
    elif n <= 15:
        window_length = 5
    elif n <= 25:
        window_length = 7
    else:
        window_length = 9
    if window_length >= n:
        window_length = n if n % 2 == 1 else n - 1
    cx_smooth = savgol_filter(cx, window_length=window_length, polyorder=CONFIG['SAVGOL_POLYORDER'])
    cy_smooth = savgol_filter(cy, window_length=window_length, polyorder=CONFIG['SAVGOL_POLYORDER'])
    
    # Pitching detection (apex with decrease)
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
    
    return {
        'pitching_frame': pitching_frame,
        'impact_frame': impact_frame,
        'is_full_toss': is_full_toss,
        'dynamic_threshold': dynamic_threshold
    }

def remove_outliers_hybrid(df: pd.DataFrame, xcol: str = 'cx', ycol: str = 'cy', 
                           frame_col: str = 'frame', **kwargs) -> tuple[pd.DataFrame, pd.Series]:
    """
    Robust hybrid outlier removal: distance-based + z-score on spline fit (relaxed thresholds).
    Assumes unique, increasing frames.
    Returns: (df_filled, is_outlier_series)
    """
    zscore_thresh = kwargs.get('zscore_thresh', CONFIG['ZSCORE_THRESH'])  # Relaxed
    distance_factor = kwargs.get('distance_factor', CONFIG['DISTANCE_FACTOR'])  # Relaxed
    
    df = df.copy().sort_values(frame_col).reset_index(drop=True)
    if len(df) < 2:
        df['is_outlier'] = False
        return df, df['is_outlier']
    
    df[xcol] = pd.to_numeric(df[xcol], errors='coerce')
    df[ycol] = pd.to_numeric(df[ycol], errors='coerce')
    df[frame_col] = pd.to_numeric(df[frame_col], errors='coerce').astype(int)
    
    df[xcol] = df[xcol].fillna(method='ffill').fillna(method='bfill')
    df[ycol] = df[ycol].fillna(method='ffill').fillna(method='bfill')
    
    if df[xcol].isna().all() or df[ycol].isna().all():
        df['is_outlier'] = False
        return df, df['is_outlier']
    
    # Step 1: Distance-based (relaxed)
    dx = df[xcol].diff().fillna(0).to_numpy(dtype=float)
    dy = df[ycol].diff().fillna(0).to_numpy(dtype=float)
    dist = np.sqrt(dx**2 + dy**2)
    
    median_d = np.nanmedian(dist)
    if np.isnan(median_d) or median_d == 0:
        median_d = 1.0
    dist_thresh = distance_factor * median_d  # Higher threshold
    
    too_far_prev = dist > dist_thresh
    too_far_next = np.roll(dist, -1) > dist_thresh
    too_far_next[-1] = False
    
    df['is_outlier'] = (too_far_prev | too_far_next)
    
    # Helper for safe spline/interp
    def safe_fit_eval(frames_pts: np.ndarray, cx_pts: np.ndarray, cy_pts: np.ndarray, 
                      frames_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        frames_pts = np.asarray(frames_pts, dtype=float)
        cx_pts = np.asarray(cx_pts, dtype=float)
        cy_pts = np.asarray(cy_pts, dtype=float)
        frames_eval = np.asarray(frames_eval, dtype=float)
        
        if len(frames_pts) > 1:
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
                pass
        
        if len(frames_pts) >= 2:
            cx_eval = np.interp(frames_eval, frames_pts, cx_pts)
            cy_eval = np.interp(frames_eval, frames_pts, cy_pts)
            return cx_eval, cy_eval
        
        if len(frames_pts) == 1:
            cx_eval = np.full_like(frames_eval, cx_pts[0], dtype=float)
            cy_eval = np.full_like(frames_eval, cy_pts[0], dtype=float)
            return cx_eval, cy_eval
        
        return np.zeros_like(frames_eval, dtype=float), np.zeros_like(frames_eval, dtype=float)
    
    # Step 2: Fit to inliers
    inlier_mask = ~df['is_outlier']
    inliers = df.loc[inlier_mask, [frame_col, xcol, ycol]].dropna().drop_duplicates(subset=frame_col).sort_values(frame_col)
    frames_full = df[frame_col].to_numpy(dtype=float)
    
    if len(inliers) >= 1:
        cx_pred_all, cy_pred_all = safe_fit_eval(inliers[frame_col].to_numpy(),
                                                inliers[xcol].to_numpy(),
                                                inliers[ycol].to_numpy(),
                                                frames_full)
    else:
        cx_pred_all, cy_pred_all = safe_fit_eval(df[frame_col].to_numpy(),
                                                df[xcol].to_numpy(),
                                                df[ycol].to_numpy(),
                                                frames_full)
    
    # Step 3: Z-score residuals (relaxed)
    resid = np.sqrt((df[xcol].to_numpy(dtype=float) - cx_pred_all)**2 +
                    (df[ycol].to_numpy(dtype=float) - cy_pred_all)**2)
    resid_z = (resid - np.nanmean(resid)) / (np.nanstd(resid) + 1e-6)
    
    # Step 4: Combine
    z_outliers = np.abs(resid_z) > zscore_thresh  # Higher threshold
    df['is_outlier'] = df['is_outlier'] | z_outliers
    
    # Step 5: Refit and fill
    final_inliers = df.loc[~df['is_outlier'], [frame_col, xcol, ycol]].dropna().drop_duplicates(subset=frame_col).sort_values(frame_col)
    if len(final_inliers) >= 1:
        cx_final_all, cy_final_all = safe_fit_eval(final_inliers[frame_col].to_numpy(),
                                                  final_inliers[xcol].to_numpy(),
                                                  final_inliers[ycol].to_numpy(),
                                                  frames_full)
    else:
        cx_final_all, cy_final_all = cx_pred_all, cy_pred_all
    
    outlier_idx = df['is_outlier'].to_numpy()
    df.loc[outlier_idx, xcol] = cx_final_all[outlier_idx].astype('float32')
    df.loc[outlier_idx, ycol] = cy_final_all[outlier_idx].astype('float32')
    
    df[xcol] = pd.to_numeric(df[xcol], errors='coerce').fillna(method='ffill').fillna(0).astype(float)
    df[ycol] = pd.to_numeric(df[ycol], errors='coerce').fillna(method='ffill').fillna(0).astype(float)
    
    return df, df['is_outlier']

class TrajectoryError(Exception):
    """Custom exception for trajectory-related errors."""
    pass

class LBWDetectionModel:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load models with error handling
        try:
            self.ball_detection_model = YOLO('ball_segmentation.pt').to(self.device)
            print("Ball detection Model loaded.")
            self.stump_detection_model = YOLO('stump_detection.pt').to(self.device)
            print("Stump detection Model loaded.")
        except Exception as e:
            raise ValueError(f"Model loading failed: {e}")
        
        self.stump_img_path = None
        self.input_video_path = None
        self.oops_message_img = 'oops_message.jpeg'  # No longer used
        self.COORDINATES = {}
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
        self.FPS = CONFIG['FPS']
        self.FULL_TOSS_FLAG = False
        
        # Trajectory storage
        self.ball_detections_df = pd.DataFrame(columns=['frame', 'cx', 'cy', 'method', 'conf'])
        self.FINAL_TRAJECTORY_POINTS = pd.DataFrame(columns=['frame', 'cx', 'cy', 'predicted'])
        self.positions_per_frame = []
        self.frames = []  # Keep frames in memory for analysis if needed, but no rendering
        self.stump_annotated_template = None
        self.selected_stump = None
        self.has_ball_below_stump = False
        self.seaming = None
        
        self.pre_positions = []
        self.post_detected_positions = []
        self.impact_pos = None
        self.original_frames = []
        self.y_limit = None  # For hitting analysis
        # Centralized projections
        self.projected_hitting_frame = None
        self.projected_hitting_point = None
        # Running trajectory for selection
        self.running_trajectory_frames = []
        self.running_trajectory_cx = []
        self.running_trajectory_cy = []

    def _select_best_detection(self, frame_num: int, candidates: list) -> tuple[int, int, float]:
        """
        Select best (cx, cy, conf) from candidates that fits trajectory.
        Uses extrapolation from last N prior points; falls back to max conf.
        """
        if not candidates:
            return None, None, 0.0
        
        if len(self.running_trajectory_frames) < 2:
            # Early frames: Highest conf
            best = max(candidates, key=lambda c: c[2])  # (cx, cy, conf)
            return best[0], best[1], best[2]
        
        # Extrapolate from last min(N, available) prior points
        n_prior = min(CONFIG['SELECTION_PRIOR_N'], len(self.running_trajectory_frames))
        prior_frames = self.running_trajectory_frames[-n_prior:]
        prior_cx = self.running_trajectory_cx[-n_prior:]
        prior_cy = self.running_trajectory_cy[-n_prior:]
        
        try:
            if n_prior >= 3 and np.all(np.diff(prior_frames) > 0):
                spline_x = CubicSpline(prior_frames, prior_cx)
                spline_y = CubicSpline(prior_frames, prior_cy)
                pred_cx = spline_x(frame_num)
                pred_cy = spline_y(frame_num)
            else:
                # Linear fallback
                f_interp_x = interp1d(prior_frames, prior_cx, kind='linear', fill_value='extrapolate')
                f_interp_y = interp1d(prior_frames, prior_cy, kind='linear', fill_value='extrapolate')
                pred_cx = f_interp_x(frame_num)
                pred_cy = f_interp_y(frame_num)
        except:
            # Fallback to last point
            pred_cx, pred_cy = prior_cx[-1], prior_cy[-1]
        
        # Score: Distance to prediction + weighted conf (lower distance, higher conf better)
        def score(cand):
            dx = (cand[0] - pred_cx)**2 + (cand[1] - pred_cy)**2
            return dx - CONFIG['SELECTION_CONF_WEIGHT'] * cand[2] * 100  # Scale conf impact
        
        best = min(candidates, key=score)
        return best[0], best[1], best[2]

    def step1_read_inputs_and_sanity_checks(self, input_video_path: str, stump_img_path: str) -> tuple[bool, str]:
        """
        Step 1: Read stump image and video, perform sanity checks. Loads frames into memory.
        Returns: (success: bool, message: str)
        """
        try:
            if not os.path.exists(stump_img_path):
                raise FileNotFoundError(f"Stump image not found: {stump_img_path}")
            stump_img = cv2.imread(stump_img_path)
            if stump_img is None:
                raise ValueError("Invalid stump image format")
            self.stump_img_path = stump_img_path
            height, width = stump_img.shape[:2]
            
            if not os.path.exists(input_video_path):
                raise FileNotFoundError(f"Video not found: {input_video_path}")
            cap = cv2.VideoCapture(input_video_path)
            if not cap.isOpened():
                raise ValueError("Cannot open video")
            self.FPS = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            
            if total_frames < CONFIG['MIN_DETECTIONS']:
                raise ValueError(f"Video too short: {total_frames} frames")
            
            # Load and resize frames into memory (no file output)
            self.frames = []
            cap = cv2.VideoCapture(input_video_path)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                resized_frame = cv2.resize(frame, (width, height), interpolation=CONFIG['RESIZE_INTERP'])
                self.frames.append(resized_frame)
            cap.release()
            
            if len(self.frames) != total_frames:
                raise RuntimeError("Frame loading incomplete")
            self.input_video_path = input_video_path  # Keep original path for reference
            print("Inputs validated and frames loaded into memory successfully.")
            return True, "Success"
            
        except Exception as e:
            print(f"Step 1 Error: {e}")
            self.frames = []  # Cleanup
            return False, str(e)

    def step2_run_stump_detection(self) -> bool:
        """
        Step 2: Run stump detection on the stump image.
        Returns: success (True if 2 stumps detected)
        """
        try:
            self.DETECTED_BOXES = []  # Reset
            self.CROPS = []
            self.TEMP_DIR = tempfile.mkdtemp()
            stump_img = cv2.imread(self.stump_img_path)
            results = self.stump_detection_model(stump_img)[0]
            candidate_boxes = []
            for i, box in enumerate(results.boxes.xyxy):
                cls = int(results.boxes.cls[i])
                class_label = results.names[cls]
                conf = float(results.boxes.conf[i])
                if class_label == 'stumps':
                    x1, y1, x2, y2 = map(int, box)
                    candidate_boxes.append((conf, (x1, y1, x2, y2)))
            
            candidate_boxes.sort(key=lambda x: x[0], reverse=True)
            self.DETECTED_BOXES = [box for _, box in candidate_boxes[:2]]
            
            # Crop detection (temp files for processing, cleaned up)
            for i, box in enumerate(results.boxes.xyxy):
                cls = int(results.boxes.cls[i])
                class_label = results.names[cls]
                if class_label == 'stumps':
                    x1, y1, x2, y2 = map(int, box)
                    cropped_img = stump_img[y1:y2, x1:x2]
                    crop_path = os.path.join(self.TEMP_DIR, f'crop_{i}.png')
                    cv2.imwrite(crop_path, cropped_img)
                    self.CROPS.append((crop_path, (x1, y1, x2, y2)))
            
            if len(self.DETECTED_BOXES) == 2:
                self.selected_stump = min(self.DETECTED_BOXES, key=lambda stump: stump[1])
                print("Stump detection successful: 2 stumps found.")
                return True
            else:
                raise ValueError("Failed to detect exactly 2 stumps")
                
        except Exception as e:
            print(f"Step 2 Error: {e}")
            if self.TEMP_DIR and os.path.exists(self.TEMP_DIR):
                shutil.rmtree(self.TEMP_DIR)
                self.TEMP_DIR = None
            return False

    def step3_run_ball_recognition(self) -> pd.DataFrame:
        """
        Step 3: Run ball detection on loaded frames, collect positions.
        For multiples per frame: Select trajectory-best (extrapolation + conf); keep list for positions_per_frame.
        Returns: ball_detections_df (DataFrame with one selected row per detected frame)
        """
        try:
            total_frames = len(self.frames)
            self.positions_per_frame = [None] * total_frames
            self.ball_detections_df = pd.DataFrame(columns=['frame', 'cx', 'cy', 'method', 'conf'])
            self.has_ball_below_stump = False
            self.running_trajectory_frames = []
            self.running_trajectory_cx = []
            self.running_trajectory_cy = []
            
            num_selected = 0
            num_multi_frames = 0
            
            for frame_number, frame in enumerate(self.frames):
                candidates = []  # (cx, cy, conf) list
                current_positions = []
                
                results = self.ball_detection_model(frame)
                for result in results:
                    boxes = result.boxes
                    for i, box in enumerate(boxes):
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        center_x = (x1 + x2) // 2
                        center_y = (y1 + y2) // 2
                        conf = float(boxes.conf[i])
                        candidates.append((center_x, center_y, conf))
                        current_positions.append((center_x, center_y))  # For list
                
                # Keep all for positions_per_frame (seaming/split)
                self.positions_per_frame[frame_number] = current_positions if current_positions else None
                
                # Select best if candidates
                if candidates:
                    num_multi_frames += (len(candidates) > 1)
                    selected_cx, selected_cy, selected_conf = self._select_best_detection(frame_number + 1, candidates)
                    if selected_cx is not None:
                        new_row = pd.DataFrame({
                            'frame': [frame_number + 1], 
                            'cx': [float(selected_cx)], 
                            'cy': [float(selected_cy)], 
                            'method': ['YOLO'],
                            'conf': [float(selected_conf)]
                        })
                        self.ball_detections_df = pd.concat([self.ball_detections_df, new_row], ignore_index=True)
                        # Update running trajectory
                        self.running_trajectory_frames.append(frame_number + 1)
                        self.running_trajectory_cx.append(float(selected_cx))
                        self.running_trajectory_cy.append(float(selected_cy))
                        num_selected += 1
                    
                    # Update below stump flag (use selected)
                    if self.selected_stump and selected_cy is not None:
                        if selected_cy > self.selected_stump[1]:
                            self.has_ball_below_stump = True
            
            if num_selected < CONFIG['MIN_DETECTIONS']:
                raise TrajectoryError(f"Insufficient selected detections: {num_selected}")
            
            print(f"Ball recognition complete: {num_selected} selected detections ({num_multi_frames} frames with multiples resolved via trajectory fit).")
            return self.ball_detections_df.copy()
            
        except Exception as e:
            print(f"Step 3 Error: {e}")
            raise

    def step4_trajectory_smoothening_and_outlier_removal(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Step 4: Smooth trajectory and remove outliers (relaxed).
        df now has unique frames from selection.
        Returns: smoothed_df (DataFrame with selected originals + in-filled points within span)
        """
        try:
            original_df = df.copy()  # Unique frames from selection
            num_original = len(original_df)
            min_frame = int(original_df['frame'].min())
            max_frame = int(original_df['frame'].max())
            span_frames = max_frame - min_frame + 1
            print(f"Detection span: frames {min_frame} to {max_frame} ({num_original} original points)")
            
            self.original_frames = sorted(original_df['frame'].unique().tolist())
            
            # Create full span DF
            span_frames_list = list(range(min_frame, max_frame + 1))
            df_full = pd.DataFrame({'frame': span_frames_list})
            df_full = df_full.merge(original_df[['frame', 'cx', 'cy', 'method', 'conf']], on='frame', how='left')
            df_full = df_full.sort_values('frame').reset_index(drop=True)
            
            # Track selected originals
            df_full['is_original'] = df_full['cx'].notna()
            
            # Outlier removal on originals
            original_mask = df_full['is_original']
            if original_mask.sum() > 0:
                df_original_only = df_full[original_mask].copy().dropna(subset=['cx', 'cy'])
                df_original_only, outliers_removed = remove_outliers_hybrid(df_original_only)
                num_outliers = outliers_removed.sum()
                print(f"Removed {num_outliers} outliers using relaxed hybrid method")
                
                # Set outliers to NaN
                outlier_frames = df_original_only.loc[outliers_removed, 'frame'].tolist()
                df_full.loc[df_full['frame'].isin(outlier_frames), ['cx', 'cy', 'conf']] = np.nan
                df_full['is_outlier'] = False
                df_full.loc[df_full['frame'].isin(outlier_frames), 'is_outlier'] = True
            else:
                num_outliers = 0
                df_full['is_outlier'] = False
            
            # Spline on non-outliers (unique by construction)
            valid_points = df_full.dropna(subset=['cx', 'cy']).sort_values('frame')
            num_valid = len(valid_points)
            if num_valid >= 3:
                frames_valid = valid_points['frame'].values.astype(float)
                cx_valid = valid_points['cx'].values.astype(float)
                cy_valid = valid_points['cy'].values.astype(float)
                if np.all(np.diff(frames_valid) > 0):
                    spline_x = CubicSpline(frames_valid, cx_valid)
                    spline_y = CubicSpline(frames_valid, cy_valid)
                    df_full['cx'] = spline_x(df_full['frame'].values.astype(float))
                    df_full['cy'] = spline_y(df_full['frame'].values.astype(float))
                    df_full['method'] = 'YOLO'
                    df_full['conf'] = np.nan  # No conf for in-fills
                    smoothing_method = "CubicSpline"
                else:
                    smoothing_method = "linear"
            else:
                smoothing_method = "linear"
            
            if smoothing_method == "linear":
                df_full['cx'] = df_full['cx'].interpolate(method='linear')
                df_full['cy'] = df_full['cy'].interpolate(method='linear')
                df_full['cx'] = df_full['cx'].ffill(limit=1).bfill(limit=1)
                df_full['cy'] = df_full['cy'].ffill(limit=1).bfill(limit=1)
                df_full['method'] = df_full['method'].fillna('YOLO')
                df_full['conf'] = df_full['conf'].fillna(0.0)
            
            print(f"Smoothed within span using {smoothing_method} ({span_frames - num_valid} gaps filled)")
            
            # Post-spline SavGol
            n_points = len(df_full)
            if n_points >= 5:
                window_length = min(CONFIG['SAVGOL_WINDOW'], n_points // 2 * 2 + 1)
                try:
                    df_full['cx'] = savgol_filter(df_full['cx'].values.astype(float), window_length=window_length, polyorder=CONFIG['SAVGOL_POLYORDER'])
                    df_full['cy'] = savgol_filter(df_full['cy'].values.astype(float), window_length=window_length, polyorder=CONFIG['SAVGOL_POLYORDER'])
                    print(f"Applied SavGol: window={window_length}, order={CONFIG['SAVGOL_POLYORDER']} on {n_points} points")
                except Exception as e:
                    print(f"SavGol error: {e}, skipping")
            
            # Fill remaining NaNs
            df_full['cx'] = df_full['cx'].fillna(df_full['cx'].mean())
            df_full['cy'] = df_full['cy'].fillna(df_full['cy'].mean())
            df_full['conf'] = df_full['conf'].fillna(0.0)
            
            # Enforce float64 dtype to prevent object issues downstream
            df_full['frame'] = pd.to_numeric(df_full['frame'], errors='coerce').astype('float64')
            df_full['cx'] = pd.to_numeric(df_full['cx'], errors='coerce').astype('float64')
            df_full['cy'] = pd.to_numeric(df_full['cy'], errors='coerce').astype('float64')
            df_full['conf'] = pd.to_numeric(df_full['conf'], errors='coerce').astype('float64')
            
            # Store without temp columns
            self.ball_detections_df = df_full[['frame', 'cx', 'cy', 'method', 'conf', 'is_original']].copy()
            print(f"Trajectory smoothing complete: {len(self.ball_detections_df)} points (originals: {df_full['is_original'].sum()}).")
            return self.ball_detections_df.copy()
            
        except Exception as e:
            print(f"Step 4 Error: {e}")
            raise

    def step5_analyze_pitching_impact_hitting(self, df: pd.DataFrame) -> dict:
        """
        Step 5: Analyze pitching, impact, and compute centralized projected hitting details.
        Returns: dict with frames and points (no rendering)
        """
        try:
            detection_result = detect_pitch_and_impact(df, **CONFIG)
            pitching_frame = detection_result['pitching_frame']
            impact_frame = detection_result['impact_frame']
            is_full_toss = detection_result['is_full_toss']
            self.PITCH_FRAME = pitching_frame or 0
            self.IMPACT_FRAME = impact_frame or 0
            self.FULL_TOSS_FLAG = is_full_toss
            self.HITTING_FRAME = impact_frame + 2 if impact_frame else 0
            
            if pitching_frame is None and impact_frame is None:
                raise TrajectoryError("No pitching or impact detected")
            
            print(f"Analysis: Pitching {pitching_frame}, Impact {impact_frame}, Full toss: {is_full_toss}")
            
            # Set points (use conf for tie-break if needed, but single row)
            self.PITCH_BOUNCE = bool(pitching_frame is not None)
            pitch_row = df[df['frame'] == pitching_frame] if pitching_frame else pd.DataFrame()
            impact_row = df[df['frame'] == impact_frame]
            
            if not pitch_row.empty:
                self.PITCH_POINT = (int(pitch_row.iloc[0]['cx']), int(pitch_row.iloc[0]['cy']))
            else:
                self.PITCH_POINT = None
            
            if not impact_row.empty:
                self.IMPACT_POINT = (int(impact_row.iloc[0]['cx']), int(impact_row.iloc[0]['cy']))
                # Compute velocity (handle same frame)
                if not pitch_row.empty and pitching_frame != impact_frame:
                    self.last_dx = float(impact_row.iloc[0]['cx'] - pitch_row.iloc[0]['cx'])
                    self.last_dy = float(impact_row.iloc[0]['cy'] - pitch_row.iloc[0]['cy'])
                else:
                    self.last_dx = 0.0  # No motion if same frame
                    self.last_dy = 0.0
            else:
                self.IMPACT_POINT = self.PITCH_POINT
                self.last_dx = 0.0
                self.last_dy = 0.0
            
            # Rebuild positions_per_frame from smoothed df (use selected/original)
            total_frames = len(self.frames)
            self.positions_per_frame = [None] * total_frames
            for _, row in df.iterrows():
                if pd.isna(row['cx']) or pd.isna(row['cy']):
                    continue
                frame_idx = int(row['frame']) - 1
                if 0 <= frame_idx < total_frames:
                    self.positions_per_frame[frame_idx] = [(int(row['cx']), int(row['cy']))]
            
            # Compute seaming and split (if not full toss)
            if not is_full_toss and pitching_frame and impact_frame:
                self._compute_seaming_and_split_trajectories(pitching_frame, impact_frame)
            
            # Compute y_limit and centralized projected hitting details
            y_limit = None
            start_point = self.PITCH_POINT if self.PITCH_POINT else self.IMPACT_POINT
            if start_point and self.DETECTED_BOXES and self.frames:
                _, self.y_limit = self.prediction_extention_point(self.DETECTED_BOXES, self.frames[-1].copy(), start_point)
                y_limit = float(self.y_limit) if self.y_limit is not None else None
            
            # Unified projected hitting computation (forward spline extrapolation from impact)
            self.projected_hitting_frame = self.IMPACT_FRAME + CONFIG['DEFAULT_EXTRAP_FRAMES']
            if self.y_limit is not None and not df.empty and len(df) > 1:
                # Filter to post-impact points for forward projection (or whole if no post)
                post_impact_df = df[df['frame'] >= self.IMPACT_FRAME].copy()
                if len(post_impact_df) < 2:
                    post_impact_df = df.copy()  # Fallback to whole trajectory
                frames_post = post_impact_df['frame'].astype(float).values
                cy_post = post_impact_df['cy'].astype(float).values
                cx_post = post_impact_df['cx'].astype(float).values
                if len(frames_post) >= 2 and np.all(np.diff(frames_post) > 0):
                    try:
                        spline_y = CubicSpline(frames_post, cy_post)
                        # Find frame where y >= y_limit by extrapolating forward
                        if y_limit > cy_post[-1]:  # Extrapolate if needed
                            # Estimate steps: assume avg dy per frame
                            avg_dy = np.mean(np.diff(cy_post)) if len(cy_post) > 1 else 10.0
                            steps_needed = math.ceil((y_limit - cy_post[-1]) / abs(avg_dy))
                            proj_frame_est = frames_post[-1] + steps_needed
                            self.projected_hitting_frame = max(self.IMPACT_FRAME, int(proj_frame_est))
                        else:
                            # Interp within post-impact (increasing frames, assume y increasing post-bounce)
                            self.projected_hitting_frame = int(np.interp(y_limit, cy_post, frames_post))
                        # Clamp to >= impact
                        self.projected_hitting_frame = max(self.IMPACT_FRAME, self.projected_hitting_frame)
                    except Exception as interp_err:
                        print(f"Projection interp error: {interp_err}, using default")
                        self.projected_hitting_frame = max(self.IMPACT_FRAME, self.IMPACT_FRAME + CONFIG['DEFAULT_EXTRAP_FRAMES'])
                # Compute projected point via spline
                if len(frames_post) >= 2:
                    spline_x = CubicSpline(frames_post, cx_post)
                    proj_cx = spline_x(self.projected_hitting_frame)
                    proj_cy = y_limit  # Use y_limit as target y
                    self.projected_hitting_point = (float(proj_cx), float(proj_cy))
                else:
                    self.projected_hitting_point = self.IMPACT_POINT
            else:
                self.projected_hitting_point = self.IMPACT_POINT
            
            print(f"Projected hitting: frame {self.projected_hitting_frame}, point {self.projected_hitting_point}")
            
            return {
                'pitching_frame': pitching_frame,
                'impact_frame': impact_frame,
                'projected_hitting_frame': self.projected_hitting_frame,
                'projected_hitting_point': self.projected_hitting_point,
                'is_full_toss': is_full_toss,
                'seaming': self.seaming
            }
            
        except Exception as e:
            print(f"Step 5 Error: {e}")
            raise

    def step6_analyze_verdicts(self, righty: bool = True) -> None:
        """
        Step 6: Analyze verdicts for pitching, impact, and hitting (using centralized projection).
        Updates instance attributes: PITCHING_RESULT, IMPACT_RESULT, HITTING_RESULT.
        """
        try:
            if self.IMPACT_POINT is None:
                raise ValueError("Missing impact point for verdicts")
            
            if len(self.DETECTED_BOXES) != 2:
                raise ValueError("Invalid stumps for verdicts")
            
            # Pitching verdict
            if self.PITCH_POINT is not None:
                pitching = self.check_point_in_polygon_or_side(self.DETECTED_BOXES, self.PITCH_POINT, righty)
                if pitching == "OUTSIDE OFF":
                    self.PITCHING_RESULT = 0
                elif pitching == "INLINE":
                    self.PITCHING_RESULT = 1
                elif pitching == "OUTSIDE LEG":
                    self.PITCHING_RESULT = 2
                else:
                    self.PITCHING_RESULT = -1
            else:
                self.PITCHING_RESULT = -1  # No pitch for full toss
            
            # Impact verdict
            impact = self.check_point_in_polygon(self.DETECTED_BOXES, self.IMPACT_POINT)
            if impact == 1:
                self.IMPACT_RESULT = 0  # INLINE
            elif impact == 0:
                self.IMPACT_RESULT = 2  # UMPIRE'S CALL
            else:
                self.IMPACT_RESULT = 1  # OUTSIDE
            
            # Hitting verdict (reuse centralized projected point)
            hitting_point = self.projected_hitting_point
            hitting = self.hitting_stumps(self.DETECTED_BOXES, hitting_point)
            if hitting == "HITTING":
                self.HITTING_RESULT = 0
            else:
                self.HITTING_RESULT = 1  # MISSING or UMPIRE'S CALL
            
            print(f"Verdicts: Pitching {self.PITCHING_RESULT}, Impact {self.IMPACT_RESULT}, Hitting {self.HITTING_RESULT}")
            
        except Exception as e:
            print(f"Step 6 Error: {e}")
            self.PITCHING_RESULT = -1
            self.IMPACT_RESULT = None
            self.HITTING_RESULT = None

    def step7_return_results(self) -> tuple:
        """
        Step 7: Return results in memory. Builds FINAL_TRAJECTORY_POINTS with full real trajectory up to max_frame/impact, + extrapolated post-impact.
        Always preserves up to max(projected_hitting_frame, max_frame); predicted=1 only post-impact.
        Returns: tuple of analysis data.
        """
        try:
            df_smoothed = self.ball_detections_df.copy()  # Full smoothed (46 points)
            min_frame, max_frame = float(df_smoothed['frame'].min()), float(df_smoothed['frame'].max())
            
            # Base: All smoothed points (real trajectory up to max_frame)
            df_export = df_smoothed[['frame', 'cx', 'cy', 'is_original']].copy()
            df_export['predicted'] = 0
            # Mark predicted=1 for frames > impact (simulation post-bounce)
            if self.IMPACT_FRAME > 0:
                df_export.loc[df_export["frame"] > self.IMPACT_FRAME, "predicted"] = 1
            
            # Extend to projected_hitting_frame if > max_frame (add extrapolated hitting points)
            final_max_frame = max(max_frame, float(self.projected_hitting_frame))
            if self.projected_hitting_frame > max_frame and len(df_smoothed) >= 3:
                valid_smoothed = df_smoothed.dropna(subset=['cx', 'cy']).sort_values('frame')
                frames_fit = valid_smoothed['frame'].values.astype(float)
                cx_fit = valid_smoothed['cx'].values.astype(float)
                cy_fit = valid_smoothed['cy'].values.astype(float)
                if np.all(np.diff(frames_fit) > 0):
                    spline_x = CubicSpline(frames_fit, cx_fit)
                    spline_y = CubicSpline(frames_fit, cy_fit)
                    
                    extrap_frames = np.arange(max_frame + CONFIG['EXTRAP_STEPS'], 
                                              self.projected_hitting_frame + CONFIG['EXTRAP_STEPS'], 
                                              CONFIG['EXTRAP_STEPS'])
                    for ef in extrap_frames:
                        if ef > self.projected_hitting_frame:
                            break
                        ex_cx = spline_x(ef)
                        ex_cy = spline_y(ef)
                        new_row = pd.DataFrame({
                            'frame': [float(ef)], 'cx': [float(ex_cx)], 'cy': [float(ex_cy)], 
                            'is_original': [False], 'predicted': [1]
                        })
                        df_export = pd.concat([df_export, new_row], ignore_index=True)
            # No truncation: Always keep up to final_max_frame
            df_export = df_export[df_export['frame'] <= final_max_frame].copy()
            
            # Ensure projected point if not present
            if self.projected_hitting_point and not df_export.empty:
                proj_frame = float(self.projected_hitting_frame)
                proj_x, proj_y = float(self.projected_hitting_point[0]), float(self.projected_hitting_point[1])
                if proj_frame > df_export['frame'].max():
                    new_row = pd.DataFrame({
                        'frame': [proj_frame], 'cx': [proj_x], 'cy': [proj_y], 
                        'is_original': [False], 'predicted': [1]
                    })
                    df_export = pd.concat([df_export, new_row], ignore_index=True)
                else:
                    # Override last if close
                    last_row = df_export.iloc[-1]
                    if abs(float(last_row['frame']) - proj_frame) < 1 and abs(float(last_row['cy']) - proj_y) > 5:
                        df_export.iloc[-1, df_export.columns.get_loc('cx')] = proj_x
                        df_export.iloc[-1, df_export.columns.get_loc('cy')] = proj_y
            
            # Sanitize (enforce float64)
            df_export = df_export.sort_values('frame').reset_index(drop=True)
            df_export.dropna(subset=["cx", "cy"], inplace=True)
            df_export["frame"] = pd.to_numeric(df_export["frame"], errors='coerce').astype('float64')
            df_export["cx"] = pd.to_numeric(df_export["cx"], errors='coerce').clip(lower=0).round(2).astype('float64')
            df_export["cy"] = pd.to_numeric(df_export["cy"], errors='coerce').clip(lower=0).round(2).astype('float64')
            self.FINAL_TRAJECTORY_POINTS = df_export[['frame', 'cx', 'cy', 'predicted', 'is_original']]
            
            # Cleanup
            if self.TEMP_DIR and os.path.exists(self.TEMP_DIR):
                shutil.rmtree(self.TEMP_DIR)
                self.TEMP_DIR = None
            
            num_originals = int(df_export['is_original'].sum())
            num_extrapolated = int(((df_export['predicted'] == 1) & (~df_export['is_original'])).sum())
            num_real_up_to_impact = int(len(df_export[df_export['frame'] <= self.IMPACT_FRAME]))
            print(f"FINAL_TRAJECTORY_POINTS: {len(df_export)} points (real up to impact: {num_real_up_to_impact}, originals: {num_originals}, extrapolated post-impact: {num_extrapolated})")
            
            return (
                self.input_video_path,  # No output image
                self.stump_img_path,  # No output video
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
            print(f"Step 7 Error: {e}")
            exc_type, exc_obj, exc_tb = sys.exc_info()
            line_number = exc_tb.tb_lineno
            func_name = exc_tb.tb_frame.f_code.co_name
            return f"Error in '{func_name}' at line {line_number}: {str(e)}"

    # Helper methods (updated prediction_extention_point for better default)
    def _compute_seaming_and_split_trajectories(self, pitching_frame: int, impact_frame: int) -> None:
        if pitching_frame is None:
            pitching_frame = 1
        total = len(self.positions_per_frame)
        
        pre_indices = [f - 1 for f in range(1, pitching_frame) if 0 <= f - 1 < total]
        self.pre_positions = [self.positions_per_frame[i] for i in pre_indices if self.positions_per_frame[i] is not None]
        
        post_indices = [f - 1 for f in range(pitching_frame + 1, impact_frame + 3) if 0 <= f - 1 < total]
        self.post_detected_positions = [self.positions_per_frame[i] for i in post_indices if self.positions_per_frame[i] is not None]
        
        self.impact_pos = None
        if self.post_detected_positions:
            self.impact_pos = self.post_detected_positions[-1][0] if self.post_detected_positions[-1] else None
        elif self.pre_positions:
            self.impact_pos = self.pre_positions[-1][0] if self.pre_positions[-1] else None
        
        self.seaming = None
        if len(self.post_detected_positions) > 1 and self.post_detected_positions[-1] and self.post_detected_positions[-2]:
            last_x = self.post_detected_positions[-1][0][0]
            prev_x = self.post_detected_positions[-2][0][0]
            if last_x < prev_x:
                self.seaming = "Right"
            elif last_x > prev_x:
                self.seaming = "Left"
        print(f"Pre positions: {len(self.pre_positions)}, Post: {len(self.post_detected_positions)}, Impact pos: {self.impact_pos}")

    def prediction_extention_point(self, detected_boxes: list, Image: np.ndarray, Pitchpoint: tuple) -> tuple[np.ndarray, float]:
        """
        Compute extension y_limit using last velocity for better projection.
        Returns: (Image - unused, y_limit: float)
        """
        try:
            frame_height = Image.shape[0]
            start_x, start_y = Pitchpoint
            if self.FULL_TOSS_FLAG:
                y_limit = start_y * CONFIG['FULL_TOSS_PORTION']
            else:
                # Use last_dy for extension (approx 5 frames forward; default if 0)
                extend_dist = abs(self.last_dy * 5) if self.last_dy != 0 else frame_height * CONFIG['EXTRAP_Y_PORTION']
                y_limit = min(frame_height - 10, start_y + extend_dist)
                if self.impact_pos:
                    y_limit = min(y_limit, self.impact_pos[1] + extend_dist)
            
            y_limit = max(0, min(y_limit, frame_height))  # Clamp
            return Image, float(y_limit)
        except Exception:
            return Image, float(frame_height * 0.8)  # Fallback

    def check_point_in_polygon(self, detected_boxes: list, point: tuple) -> int:
        """
        Check if point is inside stump polygon (0: umpire's call, 1: inline, 2: outside).
        """
        if len(detected_boxes) < 2 or point is None:
            return 2
        box1, box2 = detected_boxes
        x1 = box1[0]; y1_top = min(box1[1], box1[3]); x1_bot = max(box1[1], box1[3])
        x2 = box2[0]; y2_top = min(box2[1], box2[3]); y2_bot = max(box2[1], box2[3])
        px, py = point
        
        if min(x1, x2) - 10 <= px <= max(x1, x2) + 10 and min(y1_top, y2_top) <= py <= max(x1_bot, y2_bot):
            return 1  # INLINE
        elif abs(px - (x1 + x2)/2) < 20:  # Near center
            return 0  # UMPIRE'S CALL
        return 2  # OUTSIDE

    def check_point_in_polygon_or_side(self, detected_boxes: list, point: tuple, righty: bool = True) -> str:
        """
        Check pitching side (INLINE, OUTSIDE OFF, OUTSIDE LEG).
        """
        if point is None:
            return "INVALID"
        side_check = self.check_point_in_polygon(detected_boxes, point)
        if side_check == 1:
            return "INLINE"
        min_x = min(b[0] for b in detected_boxes)
        if righty:
            return "OUTSIDE LEG" if point[0] < min_x else "OUTSIDE OFF"
        else:
            return "OUTSIDE OFF" if point[0] < min_x else "OUTSIDE LEG"

    def hitting_stumps(self, stump_coordinates: list, point: tuple) -> str:
        """
        Check if projected point hits stumps (HITTING, MISSING, UMPIRE'S CALL).
        """
        if point is None:
            return "MISSING"
        hit_check = self.check_point_in_polygon(stump_coordinates, point)
        if hit_check == 1:
            return "HITTING"
        elif hit_check == 0:
            return "UMPIRE'S CALL"
        return "MISSING"

    def process_video(self, righty: bool = True) -> tuple:
        """
        Orchestrates all steps; entry point similar to original get_result.
        Returns: results tuple or error message.
        """
        try:
            # Reset running trajectory
            self.running_trajectory_frames = []
            self.running_trajectory_cx = []
            self.running_trajectory_cy = []
            
            # Step 1
            success, msg = self.step1_read_inputs_and_sanity_checks(self.input_video_path, self.stump_img_path)
            if not success:
                return self.oops_message_img, msg
            
            # Step 2
            if not self.step2_run_stump_detection():
                return self.oops_message_img, "Stump detection failed"
            
            # Step 3
            raw_df = self.step3_run_ball_recognition()
            
            # Step 4
            smoothed_df = self.step4_trajectory_smoothening_and_outlier_removal(raw_df)
            
            # Step 5
            analysis = self.step5_analyze_pitching_impact_hitting(smoothed_df)
            if not analysis['pitching_frame'] and not analysis['impact_frame']:
                return self.oops_message_img, "No trajectory events detected"
            
            # Step 6
            self.step6_analyze_verdicts(righty)
            
            # Step 7
            return self.step7_return_results()
            
        except Exception as e:
            exc_type, exc_obj, exc_tb = sys.exc_info()
            line_number = exc_tb.tb_lineno
            func_name = exc_tb.tb_frame.f_code.co_name
            print(traceback.format_exc())
            return f"Error in '{func_name}' at line {line_number}: {str(e)}"

    def get_result(self, input_video_path: str, stump_img_path: str, righty: bool = True) -> tuple:
        """Main entry point: Calls process_video with inputs."""
        self.input_video_path = input_video_path
        self.stump_img_path = stump_img_path
        return self.process_video(righty)

    def check_stumps(self, stump_img_path: str) -> bool:
        """Utility to check stumps independently."""
        try:
            self.stump_img_path = stump_img_path
            self.DETECTED_BOXES = []
            stump_img = cv2.imread(stump_img_path)
            results = self.stump_detection_model(stump_img)[0]
            for i, box in enumerate(results.boxes.xyxy):
                cls = int(results.boxes.cls[i])
                if results.names[cls] == 'stumps':
                    x1, y1, x2, y2 = map(int, box)
                    self.DETECTED_BOXES.append((x1, y1, x2, y2))
            return len(self.DETECTED_BOXES) == 2
        except Exception as e:
            print(f"Stump check error: {e}")
            return False