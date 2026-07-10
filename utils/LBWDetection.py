import os
import json
import time
import sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import traceback
import logging
import torch
import cv2
import numpy as np
import tempfile
from ultralytics import YOLO
import shutil
import math
import pandas as pd
pd.set_option('display.max_rows', None)
from scipy.signal import savgol_filter, find_peaks
from sklearn.preprocessing import robust_scale
from scipy.interpolate import CubicSpline, PchipInterpolator  # FIXED: Added PCHIP for segment-aware smoothing
from scipy.optimize import curve_fit
import warnings
from utils.track_net_v2.track_net_v2 import collect_data_tracknet_v2
from utils.track_net_v3.track_net_v3 import collect_data_tracknet_v3
from utils.track_net_v4.tracknet_collect_v4 import collect_data_tracknet_v4
from utils.track_net_v4_modified.tracknet_collect_v4 import collect_data_tracknet_v4_modified
from utils.track_net_v4_modified_onnx.tracknet_collect_v4 import collect_data_tracknet_v4_modified_onnx
from utils.track_net_v4_modified_openvino.tracknet_collect_v4 import collect_data_tracknet_v4_modified_openvino
from utils.track_net_v5.tracknet_v5_runner import collect_data_tracknet_v5
from utils.track_net_v5_onnx.tracknet_v5_runner_onnx import collect_data_tracknet_v5_onnx
from utils.track_net_v5_openvino.tracknet_v5_runner import collect_data_tracknet_v5_openvino
from utils.yolo.yolo_run import collect_data_yolo
from datetime import datetime
from utils.masker import extract_masked_region_video_and_image
from utils.motion_trim import trimmer
from filterpy.kalman import KalmanFilter
from scipy.linalg import inv
from sklearn.covariance import EmpiricalCovariance
warnings.filterwarnings('ignore')
from utils.annotate import annotate_image
from utils.ball_length import ball_length
from utils.stump_size  import get_stump_size
from utils.stump_height import get_stump_height
from utils.delivery_service import save_delivery_from_lbw



# RT-DETR inference is no longer required for delivery trimming; the
# motion_trim6 module operates directly on the raw input video.  The import
# is kept here for reference but not actually used.
# from utils.rtdetrv4_results import run_rtdetr_on_video
# delivery trimming logic was previously in rtdetr_ball_release_validator.
# now use motion_trim6 which uses pose/YOLO heuristics.
# from utils.motion_trim6 import validate_and_trim
# Configure the root logger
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


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))  # go to project root
OUTPUT_DIR = os.path.join(ROOT_DIR, "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

from dotenv import load_dotenv
load_dotenv()

MODEL_VERSION = os.getenv("MODEL_VERSION", "yolo")  # default 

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

from utils.annotation_server_state import annotation_state

@handle_exception_and_logging
def send_annotated_image_for_check(annotated_image_path: str, input_video_path: str):
    load_dotenv()
    review_timeout = int(os.getenv("REVIEW_TIMEOUT", "15"))  # Phase 1: brief timeout for approve/reject decision

    frame = cv2.imread(annotated_image_path)

    success, buffer = cv2.imencode(".jpg", frame)
    if not success:
        return None, None

    image_bytes = buffer.tobytes()

    # Send frame + video path into the in-process review server state.
    annotation_state.start_annotation(image_bytes)
    annotation_state.set_video_path(input_video_path)

    # Phase 1: Wait for approve OR reject (with timeout)
    print("📌 Phase 1: Waiting for reviewer decision (approve/reject)...")
    start_time = time.time()

    while True:
        try:
            snap = annotation_state.snapshot()
            decision = snap.get("decision")

            # ✅ APPROVE → exit immediately
            if decision == "approve":
                print("✅ Reviewer approved.")
                return "approve", None

            # ✅ REJECT BUTTON PRESSED → switch to infinite wait for annotation submission
            if decision == "reject":
                print("❌ Reviewer rejected. Waiting for annotation submission...")
                break

        except Exception as e:
            print(f"Error in Phase 1: {e}")
            pass

        # Only enforce timeout in Phase 1 (review decision)
        if time.time() - start_time > review_timeout:
            print("⌛ Timeout waiting for reviewer decision.")
            return None, None

        time.sleep(1)

    # Phase 2: Wait for user to submit annotations (INFINITE wait - no timeout)
    print("📌 Phase 2: Waiting for annotated dataframe submission...")

    while True:
        try:
            snap = annotation_state.snapshot()
            decision = snap.get("decision")

            # ✅ ANNOTATION SUBMITTED - Retrieve the dataframe
            if decision == "annotation_complete":
                annotated_json = annotation_state.get_annotated_df()
                
                if annotated_json:
                    try:
                        # Parse JSON back to DataFrame
                        df_list = json.loads(annotated_json)
                        new_df = pd.DataFrame(df_list)
                        
                        # VALIDATION: Ensure required columns present
                        required_cols = ["frame", "cx", "cy", "method"]
                        if not all(col in new_df.columns for col in required_cols):
                            print(f"❌ Invalid dataframe columns: {list(new_df.columns)}. Expected: {required_cols}")
                            return None, None
                        
                        # Enforce column order and types
                        new_df = new_df[["frame", "cx", "cy", "method"]]
                        new_df["frame"] = new_df["frame"].astype(int)
                        new_df["cx"] = new_df["cx"].astype(float)
                        new_df["cy"] = new_df["cy"].astype(float)
                        new_df["method"] = new_df["method"].astype(str)
                        
                        print(f"✅ Annotation Completed: Retrieved {len(new_df)} annotated frames")
                        print(f"   Columns: {list(new_df.columns)}")
                        print(f"   Frame range: {new_df['frame'].min()} - {new_df['frame'].max()}")
                        
                        # Return dataframe for assignment to self.ball_detections_df in _collect_data_from_video
                        return "reject_with_annotation", new_df
                    except Exception as e:
                        print(f"❌ Error parsing annotated dataframe: {e}")
                        import traceback
                        traceback.print_exc()
                        return None, None
                
        except Exception as e:
            print(f"Error in Phase 2: {e}")
            pass

        # No timeout in Phase 2 - wait indefinitely for user annotation submission
        time.sleep(1)

@handle_exception_and_logging
def mad(x):
    """ Median absolute deviation (robust σ-estimator). """
    return np.median(np.abs(x - np.median(x)))

@handle_exception_and_logging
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

@handle_exception_and_logging
def remove_outliers_kalman_mahalanobis(df, thresh=12.0, min_points=5):
    """
    Fixed version: Proper Kalman smoothing + Mahalanobis on residuals.
    """
    if len(df) < min_points:
        return df.copy(), np.ones(len(df), dtype=bool)
    
    frames = df['frame'].values
    pos = np.column_stack([df['cx'].values, df['cy'].values])
    
    dt = np.median(np.diff(frames)) if len(frames) > 1 else 1.0
    
    # Forward Kalman Filter
    kf_fwd = KalmanFilter(dim_x=4, dim_z=2)
    kf_fwd.F = np.array([[1,dt,0,0], [0,1,0,0], [0,0,1,dt], [0,0,0,1]], dtype=float)
    kf_fwd.H = np.array([[1,0,0,0], [0,0,1,0]], dtype=float)
    kf_fwd.P *= 100
    kf_fwd.R = np.eye(2) * 25  # 2D measurement noise
    kf_fwd.Q = np.eye(4) * 0.1
    
    smoothed_fwd = np.zeros_like(pos)
    kf_fwd.x = np.array([pos[0,0], 0, pos[0,1], 0])
    
    for i, z in enumerate(pos):
        kf_fwd.predict()
        kf_fwd.update(z)
        smoothed_fwd[i] = kf_fwd.x[:2]
    
    # Simple smoothing: use forward pass (most stable)
    # Backward pass is complex with filterpy; forward is sufficient for outlier detection
    smoothed = smoothed_fwd
    
    # Residuals: measurement - smoothed state
    residuals = pos - smoothed
    
    # Mahalanobis distance on residuals
    if len(residuals) < min_points:
        return df.copy(), np.ones(len(df), dtype=bool)
    
    cov = EmpiricalCovariance().fit(residuals)
    mahal_dist = cov.mahalanobis(residuals)
    
    outlier_mask = mahal_dist > thresh
    df_clean = df[~outlier_mask].copy()
    df_clean = df_clean.reset_index(drop=True)
    print(f"Removed {outlier_mask.sum()} outliers (Mahalanobis > {thresh})")
    # print(f"Frame 19 Mahalanobis: {mahal_dist[15] if len(df) > 15 else 'N/A':.2f}")
    print(f"Max Mahalanobis: {mahal_dist.max():.2f}")
    
    return df_clean, ~outlier_mask

@handle_exception_and_logging
def remove_interpolation_outliers(
    df,
    residual_factor=2.5,
    min_residual=15,
):
    """
    Removes trajectory points that deviate strongly from the interpolation
    between their neighbors.

    Parameters
    ----------
    df : DataFrame
        Must contain ['frame', 'cx', 'cy'].
    residual_factor : float
        Residual must exceed this multiple of the local segment length.
    min_residual : float
        Absolute minimum residual (pixels).

    Returns
    -------
    filtered_df : DataFrame
    removed_df : DataFrame
    """

    df = df.sort_values("frame").reset_index(drop=True).copy()

    remove_idx = []

    for i in range(1, len(df) - 1):

        p0 = df.loc[i - 1]
        p1 = df.loc[i]
        p2 = df.loc[i + 1]

        f0, f1, f2 = p0.frame, p1.frame, p2.frame

        # Skip duplicate frames
        if f2 == f0:
            continue

        # interpolation weight according to frame number
        t = (f1 - f0) / (f2 - f0)

        expected_x = p0.cx + t * (p2.cx - p0.cx)
        expected_y = p0.cy + t * (p2.cy - p0.cy)

        residual = np.hypot(
            p1.cx - expected_x,
            p1.cy - expected_y,
        )

        local_motion = np.hypot(
            p2.cx - p0.cx,
            p2.cy - p0.cy,
        )

        threshold = max(min_residual, residual_factor * local_motion)

        if residual > threshold:
            remove_idx.append(i)

    removed_df = df.loc[remove_idx].copy()
    filtered_df = df.drop(remove_idx).reset_index(drop=True)

    return filtered_df, removed_df

from scipy.optimize import curve_fit
from scipy.stats import pearsonr, median_abs_deviation
from typing import Tuple, Optional

def clean_tracknet_trajectory(
    df: pd.DataFrame,
    fps: float = 25.0,
    conf_thresh: float = 0.7,
    min_frames_buffer: int = 5,
    disp_thresh: float = 8.0,
    vel_thresh: float = 200.0,
    residual_thresh_mult: float = 3.0,
    parabola_r2_thresh: float = 0.85,
    min_traj_len: int = 6
) -> pd.DataFrame:
    """
    Complete cleaning: Filters pre-release, outliers, validates trajectory.

    Args:
        df: TrackNetV4 detections (frame, cx, cy, conf).
        fps: Video FPS for velocity scaling.
        ... (tunable params for cricket deliveries)

    Returns:
        Cleaned df or empty if invalid.
    """
    if df.empty or 'frame' not in df.columns:
        return pd.DataFrame(columns=['frame', 'cx', 'cy', 'conf'])

    df = df.sort_values('frame').reset_index(drop=True).copy()
    positions = df[['cx', 'cy']].values
    confs = df['conf'].fillna(0).values
    frames = df['frame'].values.astype(float)

    if len(positions) < min_frames_buffer + 2:
        return pd.DataFrame(columns=['frame', 'cx', 'cy', 'conf'])

    # Step 1: Velocity-based pre-release filter
    filtered_idx = []
    for t in range(min_frames_buffer, len(positions)):
        delta = np.linalg.norm(positions[t] - positions[t-1])
        vel = delta * fps
        if (confs[t] > conf_thresh and
            delta >= disp_thresh and
            vel >= vel_thresh):
            filtered_idx.append(t)

    if len(filtered_idx) < min_traj_len:
        return pd.DataFrame(columns=['frame', 'cx', 'cy', 'conf'])

    # Extract filtered
    filtered_df = df.iloc[filtered_idx].reset_index(drop=True)
    positions_f = filtered_df[['cx', 'cy']].values
    frames_f = filtered_df['frame'].values.astype(float)
    confs_f = filtered_df['conf'].values

    # Step 2: Outlier removal via spline residuals + velocity MAD
    velocities = np.sqrt(np.sum(np.diff(positions_f, axis=0)**2, axis=1)) * fps
    vel_mad = median_abs_deviation(velocities)
    vel_thresh_mad = np.median(velocities) + residual_thresh_mult * vel_mad

    # Spline residuals
    try:
        spline_cx = CubicSpline(frames_f, positions_f[:, 0])
        spline_cy = CubicSpline(frames_f, positions_f[:, 1])
        residuals = np.sqrt(
            (positions_f[:, 0] - spline_cx(frames_f))**2 +
            (positions_f[:, 1] - spline_cy(frames_f))**2
        )
        res_mad = median_abs_deviation(residuals)
        outlier_mask = (
            (residuals <= residual_thresh_mult * res_mad) &
            (velocities[:-1] <= vel_thresh_mad)  # Check prev vel
        )

        filtered_df = filtered_df[outlier_mask].reset_index(drop=True)
        positions_f = filtered_df[['cx', 'cy']].values
        frames_f = filtered_df['frame'].values.astype(float)
        confs_f = filtered_df['conf'].values
    except:
        pass  # Fallback to velocity-only

    if len(filtered_df) < min_traj_len:
        return pd.DataFrame(columns=['frame', 'cx', 'cy', 'conf'])

    # Step 3: Parabola validation (full traj)
    def parabola(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
        return a * x**2 + b * x + c

    xdata = np.arange(len(positions_f))  # Normalized frames
    ydata = positions_f[:, 1]  # cy for drop

    try:
        popt, _ = curve_fit(parabola, xdata, ydata, p0=[-0.1, 0, np.mean(ydata)])
        y_fit = parabola(xdata, *popt)
        corr = pearsonr(ydata, y_fit)[0]
        if corr**2 > parabola_r2_thresh:
            return filtered_df[['frame', 'cx', 'cy', 'conf']]
    except:
        pass

    return pd.DataFrame(columns=['frame', 'cx', 'cy', 'conf'])

# Example: clean_df = clean_tracknet_trajectory(ball_detections_df)

# ============================================================================
# HELPER FUNCTIONS FOR HAWKEYE-GRADE SMOOTHING (Five Recommendations)
# ============================================================================

def reject_outliers_iqr(df, col='cy', window=5, threshold=2.5):
    """
    Recommendation 2: Outlier detection before PCHIP using IQR-based method.
    
    Detect outliers in a column using a rolling IQR approach.
    
    Args:
        df: DataFrame with detections
        col: Column name to filter ('cy' or 'cx')
        window: Rolling window size for median/MAD computation
        threshold: Multiplier for MAD threshold (typically 2.5)
    
    Returns:
        df_clean: DataFrame with outliers removed
        mask_outliers: Boolean mask of rejected rows
    """
    if df.empty or col not in df.columns:
        return df, pd.Series([False] * len(df))
    
    # Compute rolling median and deviation
    rolling_med = df[col].rolling(window, center=True, min_periods=1).median()
    deviation = (df[col] - rolling_med).abs()
    
    # Compute rolling MAD (Median Absolute Deviation)
    mad = deviation.rolling(window, center=True, min_periods=1).median()
    
    # Outlier mask: deviation > threshold * MAD
    mask_outliers = deviation > (threshold * (mad + 1e-9))
    
    df_clean = df[~mask_outliers].copy().reset_index(drop=True)
    
    if mask_outliers.sum() > 0:
        print(f"  → IQR outlier filter removed {mask_outliers.sum()} points from {col}")
    
    return df_clean, mask_outliers


def fit_ballistic_parabola(df, col_x='cx', col_y='cy', col_frame='frame'):
    """
    Recommendation 3: Weighted parabolic fit for pre-bounce segment (physics-grounded).
    
    Fit a parabola y = a*x^2 + b*x + c using confidence-weighted least squares.
    Represents the projectile motion equation.
    
    Args:
        df: DataFrame with detections (should have 'conf' column)
        col_x: Horizontal position column
        col_y: Vertical position column
        col_frame: Frame number column
    
    Returns:
        popt: Parabola coefficients [a, b, c]
        pchip_x, pchip_y: PCHIP interpolators for smooth evaluation
    """
    if len(df) < 3:
        return None, None, None
    
    x_vals = df[col_x].values.astype(float)
    y_vals = df[col_y].values.astype(float)
    frames = df[col_frame].values.astype(float)
    
    # Use confidence as weights (add small constant to avoid zero weights)
    weights = getattr(df, 'conf', pd.Series([1.0] * len(df)))
    if hasattr(weights, 'values'):
        weights = weights.values
    weights = np.maximum(weights + 0.1, 0.1)
    
    try:
        # Define ballistic parabola (gravity-dominated)
        def ballistic_y(x, a, b, c):
            return a * x**2 + b * x + c
        
        # Fit with weighted least-squares
        popt, _ = curve_fit(
            ballistic_y, x_vals, y_vals,
            sigma=1.0 / weights,
            absolute_sigma=True,
            p0=[-0.01, 0, np.mean(y_vals)]
        )
        
        # Create PCHIP interpolators for smooth evaluation
        pchip_x = PchipInterpolator(frames, x_vals)
        pchip_y = PchipInterpolator(frames, y_vals)
        
        return popt, pchip_x, pchip_y
    
    except Exception as e:
        print(f"  ⚠ Parabola fit failed: {e}")
        return None, None, None


def apply_kalman_filter_trajectory(df, fps=25.0, process_noise_pos=1.0, process_noise_vel=10.0, measurement_noise=5.0):
    """
    Recommendation 4: Kalman filter with velocity state for robust trajectory smoothing.
    
    Uses a 4-state Kalman filter: [cx, cy, vx, vy]
    Process model includes gravity and constant velocity.
    Automatically handles sparse detections (missing frames) via prediction.
    
    Args:
        df: DataFrame with detections [frame, cx, cy, conf, ...]
        fps: Frame rate for time stepping
        process_noise_pos: Position process noise (σ²)
        process_noise_vel: Velocity process noise (σ²)
        measurement_noise: Measurement noise (σ²)
    
    Returns:
        df_smoothed: DataFrame with Kalman-filtered positions
    """
    if df.empty or len(df) < 2:
        return df
    
    dt = 1.0 / fps
    
    # Initialize Kalman filter
    kf = KalmanFilter(dim_x=4, dim_z=2)
    
    # State transition: [cx, cy, vx, vy]
    # cx(t+1) = cx(t) + vx*dt
    # cy(t+1) = cy(t) + vy*dt - 0.5*g*dt^2 (gravity in y)
    # vx(t+1) = vx(t)
    # vy(t+1) = vy(t) - g*dt
    g = 9.81 * (fps / 1000)  # gravity scaled to frame rate (pixels/frame)
    
    kf.F = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])
    
    # Measurement matrix: observe only position [cx, cy]
    kf.H = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ])
    
    # Measurement noise covariance
    kf.R = np.eye(2) * measurement_noise
    
    # Process noise covariance
    kf.Q = np.diag([
        process_noise_pos,      # cx noise
        process_noise_pos,      # cy noise
        process_noise_vel,      # vx noise
        process_noise_vel       # vy noise
    ])
    
    # Initial state estimate from first detection
    first_row = df.iloc[0]
    kf.x = np.array([[first_row['cx']], [first_row['cy']], [0], [0]], dtype=float)
    
    # Initial estimate error covariance
    kf.P = np.eye(4) * 100
    
    # Store results
    results = []
    prev_time = 0
    
    for idx, (_, row) in enumerate(df.iterrows()):
        frame = row['frame']
        measurement = np.array([[row['cx']], [row['cy']]])
        
        # Predict step
        kf.predict()
        
        # Update step with measurement
        kf.update(measurement)
        
        # Store smoothed position
        results.append({
            'frame': frame,
            'cx': kf.x[0, 0],
            'cy': kf.x[1, 0],
            'vx': kf.x[2, 0],
            'vy': kf.x[3, 0],
            'conf': row.get('conf', 1.0)
        })
    
    df_smoothed = pd.DataFrame(results)
    print(f"  → Applied Kalman filter: {len(df_smoothed)} positions smoothed")
    
    return df_smoothed


def upsample_trajectory_for_rendering(df, upsample_factor=4):
    """
    Recommendation 5: Trajectory upsampling for visual smoothness.
    
    Upsample smoothed trajectory to intermediate frames using PCHIP interpolation.
    At 10 fps, this creates 40 fps equivalent visualization for fluid trails.
    
    Args:
        df: Smoothed DataFrame [frame, cx, cy, ...]
        upsample_factor: Number of intermediate points between frames (default 4 → 40 fps at 10 fps input)
    
    Returns:
        df_upsampled: DataFrame with interpolated positions at sub-frame intervals
    """
    if len(df) < 2:
        return df
    
    frames = df['frame'].values.astype(float)
    cx_vals = df['cx'].values
    cy_vals = df['cy'].values
    
    # Create PCHIP interpolators for smooth sub-frame interpolation
    try:
        pchip_x = PchipInterpolator(frames, cx_vals)
        pchip_y = PchipInterpolator(frames, cy_vals)
        
        # Generate upsampled frame numbers
        frame_min, frame_max = frames[0], frames[-1]
        num_upsampled = int((frame_max - frame_min) * upsample_factor) + 1
        upsampled_frames = np.linspace(frame_min, frame_max, num_upsampled)
        
        # Evaluate PCHIP at upsampled positions
        cx_upsampled = pchip_x(upsampled_frames)
        cy_upsampled = pchip_y(upsampled_frames)
        
        df_upsampled = pd.DataFrame({
            'frame': upsampled_frames,
            'cx': cx_upsampled,
            'cy': cy_upsampled
        })
        
        print(f"  → Trajectory upsampled: {len(df)} → {len(df_upsampled)} points (factor {upsample_factor}x)")
        
        return df_upsampled
    
    except Exception as e:
        print(f"  ⚠ Upsampling failed: {e}, returning original")
        return df


# @handle_exception_and_logging
# def detect_pitch_and_impact(df, min_decrease_frames=1, vel_win=5, prom_mult=1.0, scale_method='mad', use_second_candidate=False):
#     """
#     Detects pitching (apex) and impact (first or second sudden change post-pitch; first overall for full toss).
#     df: DataFrame with 'frame', 'cx', 'cy', 'method' (filtered for 'YOLO').
#     Returns: dict with 'pitching_frame', 'impact_frame', 'is_full_toss', 'dynamic_threshold'.
#     """
#     # Filter for YOLO and no NaNs (already done in pipeline, but reinforce)
#     # df = df[df['method'] == 'YOLO'].dropna(subset=['cx', 'cy']).copy()
#     df = df.dropna(subset=['cx', 'cy']).copy()
#     cy = df['cy'].values
#     max_y = np.argmax(cy)
#     # Filter out constant regions
#     df['cx_diff'] = df['cx'].diff()
#     df['cy_diff'] = df['cy'].diff()
#     df = df[ ~( (df['cx_diff'] == 0) & (df['cy_diff'] == 0) ) ].dropna(subset=['cx_diff', 'cy_diff'])
#     df = df.drop(['cx_diff', 'cy_diff'], axis=1)

#     if df.empty:
#         return {'pitching_frame': None, 'impact_frame': None, 'is_full_toss': False, 'dynamic_threshold': 0.0}

#     # print(df)
#     frames = df['frame'].values
#     cx = df['cx'].values
#     cy = df['cy'].values
#     # max_y = np.argmax(cy)

#     n = len(cx)
    
#     cx_smooth = np.zeros_like(cx, dtype=float)
#     cy_smooth = np.zeros_like(cy, dtype=float)
    
#     def get_window(length):
#         if length <= 7:
#             w = 3
#         elif length <= 15:
#             w = 5
#         elif length <= 25:
#             w = 7
#         else:
#             w = 9
#         # ensure odd and valid
#         if w >= length:
#             w = length if length % 2 == 1 else length - 1
#         return max(w, 3)
    
#     # -------- Part 1: 0 → max_y (inclusive) --------
#     len1 = max_y + 1
#     if len1 >= 3:
#         w1 = get_window(len1)
#         cx_smooth[:len1] = savgol_filter(cx[:len1], w1, polyorder=2)
#         cy_smooth[:len1] = savgol_filter(cy[:len1], w1, polyorder=2)
#     else:
#         cx_smooth[:len1] = cx[:len1]
#         cy_smooth[:len1] = cy[:len1]
    
#     # -------- Part 2: max_y → end --------
#     len2 = n - max_y
#     if len2 >= 3:
#         w2 = get_window(len2)
#         cx_smooth[max_y:] = savgol_filter(cx[max_y:], w2, polyorder=2)
#         cy_smooth[max_y:] = savgol_filter(cy[max_y:], w2, polyorder=2)
#     else:
#         cx_smooth[max_y:] = cx[max_y:]
#         cy_smooth[max_y:] = cy[max_y:]
#     # max_y = np.argmax(cy)
#     # n = len(cx)

#     # if n <= 7:
#     #     window_length = 3
#     # elif n <= 15:
#     #     window_length = 5
#     # elif n <= 25:
#     #     window_length = 7
#     # else:
#     #     window_length = 9  # good for longer, smooth sequences

#     # # Ensure odd and <= n
#     # if window_length >= n:
#     #     window_length = n if n % 2 == 1 else n - 1
#     # cx_smooth = savgol_filter(cx, window_length=window_length, polyorder=2)
#     # cy_smooth = savgol_filter(cy, window_length=window_length, polyorder=2)
#     # print(cx_smooth)
#     # print(cy_smooth)


#     # Pitching detection
#     peaks, _ = find_peaks(cy_smooth, height=np.percentile(cy_smooth, 80), distance=2)
#     pitching_frame = None
#     pitch_idx = 0
#     for peak_idx in peaks:
#         if peak_idx + min_decrease_frames < len(cy_smooth):
#             slice_vals = cy_smooth[peak_idx: peak_idx + min_decrease_frames + 1]
#             decrease_check = np.all(slice_vals[1:] < slice_vals[:-1])
#             if decrease_check:
#                 pitching_frame = int(frames[peak_idx])
#                 pitch_idx = peak_idx
#                 break

#     is_full_toss = False
#     if pitching_frame is None:
#         max_idx = np.argmax(cy_smooth)
#         if max_idx + 1 < len(cy_smooth) and cy_smooth[max_idx + 1] < cy_smooth[max_idx]:
#             pitching_frame = int(frames[max_idx])
#             pitch_idx = max_idx
#         else:
#             pitch_idx = 0
#             is_full_toss = True
#     print("Pitch Index", pitch_idx, "Max y obtained at:", max_y)
#     n = len(cx)

#     if n <= 7:
#         window_length = 3
#     elif n <= 15:
#         window_length = 5
#     elif n <= 25:
#         window_length = 7
#     else:
#         window_length = 9  # good for longer, smooth sequences

#     # Ensure odd and <= n
#     if window_length >= n:
#         window_length = n if n % 2 == 1 else n - 1
#     cx_smooth = savgol_filter(cx, window_length=window_length, polyorder=1)
#     cy_smooth = savgol_filter(cy, window_length=window_length, polyorder=1)
#     # print(cx)
#     # print(cy)
#     # Impact detection
#     raw_disp = np.sqrt(np.diff(cx_smooth)**2 + np.diff(cy_smooth)**2)
#     print("Raw Displacement:", raw_disp)
#     scale_est = robust_scale(raw_disp, method=scale_method)
#     print("After scaling:", scale_est)
#     dynamic_threshold = np.median(raw_disp) + prom_mult * scale_est
#     print("Dynamic Thresholds:", dynamic_threshold)
#     candidates = np.where(raw_disp > dynamic_threshold)[0] + 1
#     print("Candidates:", candidates)
#     post_candidates = [c for c in candidates if int(frames[c]) > (pitching_frame or 0)]
#     # print("Post candidates:", post_candidates)
    
#     impact_frame = pitching_frame
#     if is_full_toss:
#         if len(candidates) > 0:
#             impact_frame = int(frames[candidates[0]])
#     else:
#         if use_second_candidate and len(post_candidates) >= 2:
#             impact_frame = int(frames[post_candidates[1]])
#         else:
#             if len(post_candidates) >= 1:
#                 impact_frame = int(frames[post_candidates[0]])

#     # Optional polynomial validation (as before)
#     if pitch_idx > 2:
#         try:
#             pre_frames = frames[:pitch_idx]
#             pre_cy = cy_smooth[:pitch_idx]
#             if len(pre_frames) > 2:
#                 p_y = np.polyfit(pre_frames, pre_cy, 2)
#                 y_fit = np.polyval(p_y, pre_frames)
#                 residuals_y = np.abs(pre_cy - y_fit)
#         except:
#             pass
#     if pitching_frame is None or pitching_frame == impact_frame:
#         is_full_toss = True
#     return {
#         'pitching_frame': pitching_frame,
#         'impact_frame': impact_frame,
#         'is_full_toss': is_full_toss,
#         'dynamic_threshold': dynamic_threshold
#     }

# @handle_exception_and_logging
# def detect_pitch_and_impact(
#     df,
#     min_decrease_frames=2,
#     vel_win=None,
#     use_second_candidate = False,
#     prom_mult=1.0,
#     scale_method="mad",
#     jerk_mult=2.0,
#     impact_mode="bat",   # "bounce" or "bat"
#     vy_stable_thresh=-1.0,
#     debug=False,
# ):
#     """
#     Detect pitch (apex) and impact.
    
#     impact_mode:
#         "bounce" → first ground impact
#         "bat"    → first re-acceleration AFTER bounce damping (default)

#     Returns:
#         {
#             pitching_frame,
#             impact_frame,
#             is_full_toss,
#             pitch_confidence,
#             dynamic_threshold
#         }
#     """

#     # ------------------------------
#     # 0. Guard
#     # ------------------------------
#     if df is None or len(df) < 5:
#         return _empty_result()

#     # ------------------------------
#     # 1. Clean + single signal
#     # ------------------------------
#     df = df.dropna(subset=["cx", "cy"]).copy()

#     dxy = df[["cx", "cy"]].diff()
#     df = df[~((dxy["cx"] == 0) & (dxy["cy"] == 0))].dropna()

#     if len(df) < 5:
#         return _empty_result()

#     frames = df["frame"].to_numpy()
#     cx = df["cx"].to_numpy()
#     cy = df["cy"].to_numpy()
#     n = len(cx)

#     # ------------------------------
#     # 2. Savitzky–Golay smoothing
#     # ------------------------------
#     def win(n):
#         if n <= 7:
#             w = 3
#         elif n <= 15:
#             w = 5
#         elif n <= 25:
#             w = 7
#         else:
#             w = 9
#         return max(3, w if w < n else (n if n % 2 else n - 1))

#     w = win(n)
#     cx_s = savgol_filter(cx, w, polyorder=2)
#     cy_s = savgol_filter(cy, w, polyorder=2)

#     # ------------------------------
#     # 3. Pitch (apex) detection
#     # ------------------------------
#     peaks, props = find_peaks(
#         cy_s,
#         height=np.percentile(cy_s, 80),
#         distance=2,
#     )

#     pitch_idx = None
#     peak_strength = 0.0

#     for p in peaks:
#         if p + min_decrease_frames < n:
#             post = cy_s[p : p + min_decrease_frames + 1]
#             if np.all(post[1:] < post[:-1]):
#                 pitch_idx = p
#                 peak_strength = props["peak_heights"][list(peaks).index(p)]
#                 break

#     is_full_toss = False

#     if pitch_idx is None:
#         max_idx = np.argmax(cy_s)
#         if max_idx + 1 < n and cy_s[max_idx + 1] < cy_s[max_idx]:
#             pitch_idx = max_idx
#             peak_strength = cy_s[max_idx]
#         else:
#             pitch_idx = 0
#             is_full_toss = True

#     pitching_frame = int(frames[pitch_idx])

#     # ------------------------------
#     # 4. Pitch confidence
#     # ------------------------------
#     y_range = np.ptp(cy_s) + 1e-6
#     local_drop = cy_s[pitch_idx] - cy_s[min(pitch_idx + min_decrease_frames, n - 1)]

#     pitch_confidence = float(
#         np.clip(
#             0.5 * (peak_strength / y_range)
#             + 0.5 * (local_drop / y_range),
#             0,
#             1,
#         )
#     )

#     # ------------------------------
#     # 5. Velocity + jerk
#     # ------------------------------
#     vel = np.sqrt(np.diff(cx_s) ** 2 + np.diff(cy_s) ** 2)
#     jerk = np.abs(np.diff(vel))
#     vy = np.diff(cy_s)

#     vel_scale = max(robust_scale(vel, method=scale_method), 1e-6)
#     jerk_scale = max(robust_scale(jerk, method=scale_method), 1e-6)

#     dynamic_threshold = np.median(vel) + prom_mult * vel_scale
#     jerk_threshold = np.median(jerk) + jerk_mult * jerk_scale

#     vel_candidates = np.where(vel > dynamic_threshold)[0] + 1
#     jerk_candidates = np.where(jerk > jerk_threshold)[0] + 2

#     candidates = sorted(set(vel_candidates) & set(jerk_candidates))

#     # ------------------------------
#     # 6. Vertical stabilization (CRITICAL FIX)
#     # ------------------------------
#     stable_idx = None
#     for i in range(pitch_idx + 1, len(vy)):
#         if vy[i] > vy_stable_thresh:
#             stable_idx = i + 1
#             break

#     # ------------------------------
#     # 7. Impact selection (FIXED)
#     # ------------------------------
#     impact_idx = None

#     if is_full_toss:
#         impact_idx = candidates[0] if candidates else None

#     else:
#         if impact_mode == "bounce":
#             post = [c for c in candidates if c > pitch_idx]
#             impact_idx = post[0] if post else None

#         elif impact_mode == "bat":
#             # PRIMARY: kinematic impact (vertical sign change)
#             for i in range(pitch_idx + 1, len(vy)):
#                 if vy[i - 1] < 0 and vy[i] > 0:
#                     impact_idx = i
#                     break
#             # FINAL fallback: strongest downward impulse (no rebound case)
#             # TERTIARY: terminal contact / occlusion impact
#         if impact_idx is None:
#             for i in range(pitch_idx + 1, len(cy_s) - 1):
#                 # near-zero vertical velocity
#                 if abs(vy[i]) < 1.0:
#                     # followed by large displacement or frame gap
#                     dy_next = abs(cy_s[i + 1] - cy_s[i])
#                     frame_gap = frames[i + 1] - frames[i]
        
#                     if dy_next > 30 or frame_gap > 1:
#                         impact_idx = i
#                         break



#             # SECONDARY fallback: jerk/velocity based
#             if impact_idx is None and stable_idx is not None:
#                 post = [c for c in candidates if c >= stable_idx]
#                 impact_idx = post[0] if post else None

#     impact_frame = int(frames[impact_idx]) if impact_idx is not None else None

#     # ------------------------------
#     # 8. Debug plots
#     # ------------------------------
#     if debug:
#         import matplotlib.pyplot as plt

#         fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

#         ax[0].plot(frames, cy_s, label="cy (smoothed)")
#         ax[0].axvline(frames[pitch_idx], color="g", label="Pitch")
#         if impact_idx:
#             ax[0].axvline(frames[impact_idx], color="r", label="Impact")
#         ax[0].legend()
#         ax[0].set_title("Vertical trajectory")

#         ax[1].plot(frames[1:], vel, label="Velocity")
#         ax[1].axhline(dynamic_threshold, linestyle="--", label="Vel threshold")
#         ax[1].legend()

#         ax[2].plot(frames[2:], jerk, label="Jerk")
#         ax[2].axhline(jerk_threshold, linestyle="--", label="Jerk threshold")
#         ax[2].legend()

#         plt.tight_layout()
#         plt.show()

#     # ------------------------------
#     # 9. Return
#     # ------------------------------
#     if not impact_frame:
#         impact_frame = pitching_frame
#     return {
#         "pitching_frame": pitching_frame,
#         "impact_frame": impact_frame,
#         "is_full_toss": is_full_toss,
#         "pitch_confidence": pitch_confidence,
#         "dynamic_threshold": float(dynamic_threshold),
#     }


# def _empty_result():
#     return {
#         "pitching_frame": None,
#         "impact_frame": None,
#         "is_full_toss": False,
#         "pitch_confidence": 0.0,
#         "dynamic_threshold": 0.0,
#     }


@handle_exception_and_logging
def detect_pitch_and_impact(
    df,
    min_decrease_frames=1,
    vel_win=None,
    use_second_candidate = False,
    prom_mult=1.0,
    scale_method="mad",
    jerk_mult=2.0,
    impact_mode="bat",   # "bounce" or "bat"
    vy_stable_thresh=-1.0,
    debug=False,
):
    """
    Detect pitch (apex) and impact.

    impact_mode:
        "bounce" → first ground impact (velocity+jerk)
        "bat"    → first re-acceleration AFTER bounce damping (kinematic), with robust fallbacks

    Returns:
        {
            'pitching_frame': int | None,
            'impact_frame': int | None,
            'is_full_toss': bool,
            'pitch_confidence': float,
            'dynamic_threshold': float
        }
    """

    # ------------------------------
    # 0. Guards
    # ------------------------------
    if df is None or len(df) < 5:
        return _empty_result()

    # # ------------------------------
    # # 1. Clean + single signal
    # # ------------------------------
    # df = df.dropna(subset=["cx", "cy"]).copy()
    # if len(df) < 5:
    #     return _empty_result()

    # dxy = df[["cx", "cy"]].diff()
    # df = df[~((dxy["cx"] == 0) & (dxy["cy"] == 0))].dropna()
    # if len(df) < 5:
    #     return _empty_result()

    # df['dx'] = df['cx'].diff()
    # df['dy'] = df['cy'].diff()
    # df['speed'] = np.sqrt(df['dx']**2 + df['dy']**2)
    
    # # Remove speed outliers (MAD threshold)
    # speed_med = df['speed'].median()
    # speed_mad = np.median(np.abs(df['speed'] - speed_med))
    # speed_thresh = speed_med + 5 * speed_mad
    # df = df[df['speed'] < speed_thresh].drop(['dx','dy','speed'], axis=1).reset_index(drop=True)
    
    # print(f"Removed {orig_n - len(df)} speed outliers")

    # frames = df["frame"].to_numpy()
    # cx = df["cx"].to_numpy()
    # cy = df["cy"].to_numpy()
    # 

    # ------------------------------
    # 1. Clean + single signal + OUTLIER FILTER
    # ------------------------------
    df = df.dropna(subset=["cx", "cy"]).copy()
    if len(df) < 5:
        return _empty_result()
    
    dxy = df[["cx", "cy"]].diff()
    df = df[~((dxy["cx"] == 0) & (dxy["cy"] == 0))].dropna()
    if len(df) < 5:
        return _empty_result()
    
    # *** SPEED OUTLIER FILTER ***
    df['dx'] = df['cx'].astype(float).diff()
    df['dy'] = df['cy'].astype(float).diff()
    df['speed'] = np.sqrt(df['dx'].fillna(0)**2 + df['dy'].fillna(0)**2)
    df['angle'] = np.degrees(np.arctan2(df['dy'], df['dx']))
    df['angle_change'] = df['angle'].diff()

    # Normalize to [-180, 180]
    df['angle_change'] = (df['angle_change'] + 180) % 360 - 180
    df['angle_change'] = df['angle_change'].shift(-1)

    # Robust threshold (MAD)
    speed_med = df['speed'].median()
    speed_mad = np.median(np.abs(df['speed'] - speed_med))
    speed_thresh = speed_med + 5 * speed_mad
    
    orig_n = len(df)
    #df = df[df['speed'] < speed_thresh].drop(['dx','dy','speed'], axis=1).reset_index(drop=True)
    #print(f"Removed {orig_n - len(df)} speed outliers")
    print(df)
    # Continue with frames, cx, cy...
    frames = df["frame"].to_numpy()
    cx = df["cx"].to_numpy()
    cy = df["cy"].to_numpy()
    n = len(cx)
    max_y_raw = np.argmax(cy)  # Raw apex FIRST
    print(max_y_raw, cy)
    print(f"Raw apex: frame {frames[max_y_raw]}, cy={cy[max_y_raw]}")

    # ------------------------------
    # 2. Smooth positions (single pass)
    # ------------------------------
    def win(n):
        if n <= 7:
            w = 3
        elif n <= 15:
            w = 5
        elif n <= 25:
            w = 7
        else:
            w = 9
        return max(3, w if w < n else (n if n % 2 else n - 1))

    w = win(n)
    cx_s = savgol_filter(cx, w, polyorder=2)
    cy_s = savgol_filter(cy, w, polyorder=2)

    
    # max_y_raw = np.argmax(cy)  # Raw apex FIRST
    # print(max_y_raw, cy)
    # print(f"Raw apex: frame {frames[max_y_raw]}, cy={cy[max_y_raw]}")
    
    def win(length):
        if length <= 7: w = 3
        elif length <= 15: w = 5
        elif length <= 25: w = 7
        else: w = 9
        return max(3, w if w < length else (length if length % 2 else length - 1))
    
    # Pre-apex smoothing
    len1 = max_y_raw + 1
    w1 = min(win(len1), len1) if len1 >= 3 else 1
    if len1 >= 3 and w1 % 2 == 1:  # Must be odd
        cx_s[:len1] = savgol_filter(cx[:len1], w1, 2)
        cy_s[:len1] = savgol_filter(cy[:len1], w1, 2)
    else:
        cx_s[:len1] = cx[:len1]
        cy_s[:len1] = cy[:len1]
    
    # Post-apex smoothing  
    len2 = n - max_y_raw
    w2 = min(win(len2), len2) if len2 >= 3 else 1
    if len2 >= 3 and w2 % 2 == 1:
        cx_s[max_y_raw:] = savgol_filter(cx[max_y_raw:], w2, 2)
        cy_s[max_y_raw:] = savgol_filter(cy[max_y_raw:], w2, 2)
    else:
        cx_s[max_y_raw:] = cx[max_y_raw:]
        cy_s[max_y_raw:] = cy[max_y_raw:]
    
    print(f"Smoothed apex: frame {frames[max_y_raw]}, cy_s={cy_s[max_y_raw]:.1f}")


    # ------------------------------
    # 3. Pitch detection
    # ------------------------------
    peaks, props = find_peaks(
        cy_s,
        height=np.percentile(cy_s, 80),
        distance=2,
    )

    if (max_y_raw + 1 < n and cy[max_y_raw + 1] < cy[max_y_raw]):  # Raw decrease ✓
        pitch_idx = max_y_raw
        pitching_frame = int(frames[max_y_raw])  # Frame 22 ✓
        print(f"Raw apex validated: frame {pitching_frame}")
    else:
        pitch_idx = None
        peak_strength = 0.0
        for p in peaks:
            if p + min_decrease_frames < n:
                post = cy_s[p : p + min_decrease_frames + 1]
                if np.all(post[1:] < post[:-1]):
                    pitch_idx = int(p)
                    peak_strength = float(props["peak_heights"][list(peaks).index(p)])
                    break

    is_full_toss = False
    if pitch_idx is None:
        max_idx = int(np.argmax(cy_s))
        if max_idx + 1 < n and cy_s[max_idx + 1] < cy_s[max_idx]:
            pitch_idx = max_idx
            peak_strength = float(cy_s[max_idx])
        else:
            pitch_idx = None
            is_full_toss = True

    ## Pitch Re-check
    # if abs(df.loc[df.index == pitch_idx]["angle_change"].values[0]) > 90:
    #     df_pitch_check = df.loc[df.index < pitch_idx]
    #     print("df_pitch_check:", df_pitch_check)
    #     # df_pitch_check,_ = remove_motion_outliers(df_pitch_check)
    #     # print("df_pitch_check:", df_pitch_check)
    #     # sorted_df_pitch_check = df_pitch_check.sort_values(by="angle_change", ascending=False)
    #     for idx, row in df_pitch_check.iterrows():
    #         if abs(row["angle_change"]) > abs(df.loc[df.index == pitch_idx]["angle_change"].values[0]):
    #             pitch_idx = idx
    #             print(f"Pitch index updated to {pitch_idx} based on angular change")
    #             break



    if pitch_idx:
        pitching_frame = int(frames[pitch_idx])
    else:
        pitching_frame = None
    mask = df.index >= pitch_idx

    segment = df.loc[mask].copy()

    new_df, repaired_pts, old_score, new_score = greedy_repair_trajectory(
        segment,
        min_improvement=0.05,
    )

    # Update only the repaired columns
    df.loc[mask, ["cx", "cy"]] = new_df[["cx", "cy"]].values

    print(f"Original score : {old_score:.3f}")
    print(f"Final score    : {new_score:.3f}")
    print("Repaired rows  :", repaired_pts)
    # ------------------------------
    # 4. Pitch confidence
    # ------------------------------
    # y_range = np.ptp(cy_s) + 1e-6
    # local_drop = float(cy_s[pitch_idx] - cy_s[min(pitch_idx + min_decrease_frames, n - 1)])
    # pitch_confidence = float(
    #     np.clip(0.5 * (peak_strength / y_range) + 0.5 * (local_drop / y_range), 0, 1)
    # )

    # ------------------------------
    # 5. Velocity & jerk
    # ------------------------------
    vel = np.sqrt(np.diff(cx_s) ** 2 + np.diff(cy_s) ** 2)/np.diff(frames)      # len = n-1
    jerk = np.abs(np.diff(vel))                                # len = n-2
    vy = np.diff(cy_s)/np.diff(frames)                                         # len = n-1
    vx = np.diff(cx_s)/np.diff(frames)
    def robust_scale(arr, method='mad'):
        arr = np.asarray(arr)
        if arr.size == 0:
            return 0.0
        if method == 'mad':
            med = np.median(arr)
            mad = np.median(np.abs(arr - med))
            return mad * 1.4826
        return float(np.std(arr))

    vel_scale = max(robust_scale(vel, method=scale_method), 1e-6)
    jerk_scale = max(robust_scale(jerk, method=scale_method), 1e-6)

    dynamic_threshold = float(np.median(vel) + prom_mult * vel_scale)
    jerk_threshold = float(np.median(jerk) + jerk_mult * jerk_scale)

    vel_candidates = np.where(vel > dynamic_threshold)[0] + 1    # map to frame indices in pos arrays
    jerk_candidates = np.where(jerk > jerk_threshold)[0] + 2
    # strict validated candidates = intersection (keeps strong events)
    validated_candidates = sorted(set(vel_candidates).intersection(set(jerk_candidates)))

    # ------------------------------
    # 6. Vertical stabilization index
    # ------------------------------
    stable_idx = None
    K = 2  # require 2 consecutive stable frames
    start_checking = 0
    print("Current Pitching Frame:",pitching_frame)
    if pitch_idx:
        if np.abs(cy[pitch_idx] - cy[pitch_idx + 1]) < 3:
            start_checking = pitch_idx + 2
            # pitch_idx += 1
            pitching_frame = int(frames[pitch_idx])
            print("New Pitching Frame:",pitching_frame)
        else:
            if pitch_idx + 1 < len(cy):
                start_checking = pitch_idx + 1
    print("Checking starts at: ",frames[start_checking])
    for i in range(start_checking, len(vy) - K + 1):
        if np.all(np.abs(vy[i:i+K]) < 1.0):
            stable_idx = i + K
            break
    print("Stable_idx: ", stable_idx)

    # ------------------------------
    # 7. Impact selection (with robust fallbacks)
    # ------------------------------
    impact_idx = None

    if is_full_toss:
        # Full toss: impact = largest vertical jump near the END
        abs_dy = np.abs(np.diff(cy_s))  # length n-1
    
        if abs_dy.size > 0:
            i = int(np.argmax(abs_dy))
            impact_idx = i + 1           # <-- CRITICAL FIX
        else:
            impact_idx = None


    else:
        if impact_mode == "bounce":
            post = [c for c in validated_candidates if c > start_checking]
            if post:
                impact_idx = post[0]
            else:
                # fallback to any vel candidate after pitch
                post2 = [c for c in vel_candidates if c > start_checking]
                impact_idx = post2[0] if post2 else None

        elif impact_mode == "bat":
            # New Check: For Angular change
            if impact_idx is None:
                df_check = df.loc[df.index > start_checking]
                print(df_check)
                df_check = df_check.loc[(abs(df_check['angle_change']) > 20)] 
                print("df_check:", df_check)

                if not df_check.empty:
                    # impact_idx = df_check['angle_change'].idxmax()
                    impact_idx = df_check.index[0]
                    impact_detection_method="angular"
                    print("Angular Impact Detected at:", frames[impact_idx])

            # print(frames, np.diff(frames), cx, cy, vx, vy, jerk)
            # PRIMARY: kinematic sign-change (choose last negative before sign change)
            # for i in range(start_checking, len(vy)):
            #     if (vy[i - 1] < 0 and vy[i] > 0) or (vx[i - 1] * vx[i] < 0):
            #         print(f"Sign change detected at index {i}: vy {vy[i-1]:.1f}→{vy[i]:.1f}, vx {vx[i-1]:.1f}→{vx[i]:.1f}")
            #         impact_idx = i #+ 1                   # timestamp at last negative sample (index i)
            #         print("Primary Impact Detected at:", frames[impact_idx])
            #         break
            if impact_idx is None:
                for i in range(start_checking, len(df)):
                    if (df['dy'][i - 1] < 0 and df['dy'][i] > 0) or (df['dx'][i - 1] * df['dx'][i] < 0) :
                        print(f"Sign change detected at index {i}: dy {df['dy'][i-1]:.1f}→{df['dy'][i]:.1f}, dx {df['dx'][i-1]:.1f}→{df['dx'][i]:.1f}")
                        impact_idx = i#+ 1                   # timestamp at last negative sample (index i)
                        if (df['dx'][i - 1] > 0 and df['dx'][i] == 0):
                            impact_idx = i - 1
                        if abs(df['dx'][impact_idx]) > 50 or abs(df['dy'][impact_idx]) > 50:
                            impact_idx = i - 1
                            print(f"Large jump detected at impact_idx {impact_idx}, adjusting to previous frame.")
                        print("Primary Impact Detected at:", frames[impact_idx])
                        break
                


            # SECONDARY: if no sign-change, use validated candidates after stabilized period
            if impact_idx is None and stable_idx is not None:
                post = [c for c in validated_candidates if c >= stable_idx]
                if post:
                    impact_idx = post[0]
                    print("Secondary Impact Detected:", frames[impact_idx])
            # TERTIARY: looser fallback — any velocity candidate after stable_idx
            if impact_idx is None and stable_idx is not None:
                post = [c for c in vel_candidates if c >= stable_idx]
                if post:
                    impact_idx = post[0]
                    print("Tertiary Impact Detected:", frames[impact_idx])

            # QUATERNARY fallback — largest vertical jump AFTER pitch (stricter + pre-jump timestamp)
            if impact_idx is None:
                abs_dy = np.abs(np.diff(cy_s))  # length n-1
                # choose a robust threshold using MAD (stricter)
                if abs_dy.size > 0:
                    dy_med = np.median(abs_dy)
                    dy_mad = np.median(np.abs(abs_dy - dy_med)) * 1.4826
                    dy_thresh = dy_med - 0.5 * dy_mad   # tune (2.5 recommended)

                    # consider only after 'start' (either stable_idx or pitch_idx+1)
                    start = stable_idx if stable_idx is not None else start_checking# if pitch_idx is not None else 0)
                    print("Stable_idx: ", stable_idx)
                    print("Start:", start)
                    start = int(start)
                    if start < 0:
                        start = 0
                    if start < len(abs_dy):
                        post_abs = abs_dy[start:]
                        # gather candidates that are both big and preceded by downward motion
                        candidates = []
                        for rel_i, val in enumerate(post_abs):
                            i = start + rel_i + 1
                            print(f"Index {i}, abs_dy: {val}, dy_thresh: {dy_thresh}")
                            # require that vertical velocity just before the jump was downward (vy[i-1] < 0)
                            # vy has length n-1, and vy[i-1] corresponds to motion before the jump at abs_dy[i]
                            vy_ok = (i - 1 >= 0 and i - 1 < len(vy) and vy[i - 1] < 0)
                            if val > dy_thresh and vy_ok:
                                candidates.append(i)
                        # if multiple, choose the last (latest) candidate -> more likely bat contact
                        print(candidates)
                        if candidates:
                            # rel = candidates[-1] - start
                            # IMPACT TIMESTAMP = the frame BEFORE the jump => pre-jump sample
                            # if  candidates[-1] - 1 in  candidates:
                            #     impact_idx = candidates[-1] - 1
                            # else:
                            impact_idx = candidates[-1] - 1
                            if np.sqrt((cy[impact_idx] - cy[candidates[-1]])**2 + (cx[impact_idx] - cx[candidates[-1]])**2) < 50:
                                 impact_idx = candidates[-1]
                            
                            print("Impact Index", impact_idx)
                        else:
                            # fallback: if nothing passes strict test, fall back to the largest post-start jump but still timestamp pre-jump
                            rel = int(np.argmax(post_abs))
                            print(f"Fallback candidate at index {start + rel + 1} with abs_dy {post_abs[rel]:.1f} below threshold {dy_thresh:.1f}")
                            impact_idx = start + rel - 1
                        print("Quaternary Impact Detected:", frames[impact_idx])
    # DEFINE impact_frame (ensure not NameError)
    impact_frame = int(frames[impact_idx]) if (impact_idx is not None and 0 <= impact_idx < len(frames)) else None
    impact_frame = int(df['frame'][impact_idx]) if (impact_idx is not None and 0 <= impact_idx < len(df)) else None
    # ------------------------------
    # 8. Debug plotting (optional)
    # ------------------------------
    if debug:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
        ax[0].plot(frames, cy_s, label="cy (smoothed)")
        ax[0].axvline(frames[pitch_idx], color="g", label="Pitch")
        if impact_frame is not None:
            ax[0].axvline(impact_frame, color="r", label="Impact")
        ax[0].legend()
        ax[0].set_title("Vertical trajectory")

        ax[1].plot(frames[1:], vel, label="Velocity")
        ax[1].axhline(dynamic_threshold, linestyle="--", label="Vel threshold")
        ax[1].legend()

        ax[2].plot(frames[2:], jerk, label="Jerk")
        ax[2].axhline(jerk_threshold, linestyle="--", label="Jerk threshold")
        ax[2].legend()
        plt.tight_layout()
        plt.show()

    # ------------------------------
    # 9. Return
    # ------------------------------
    if not impact_frame:
        if len(df[df["frame"] > pitching_frame]) == 1:
            impact_frame = int(df[df["frame"] > pitching_frame]["frame"].iloc[0])
            print("Only one frame after pitching frame, setting impact to:", impact_frame)
        else:
            print("No impact detected, defaulting to pitching frame")
            impact_frame = pitching_frame

    # 10. Seaming detection
    if df['dx'].mean() > 0:
        seaming = True # Seaming (moving right)
    else:
        seaming = False # Seaming (moving left)

    return {
        "pitching_frame": pitching_frame,
        "impact_frame": impact_frame,
        "is_full_toss": is_full_toss,
        #"pitch_confidence": pitch_confidence,
        "dynamic_threshold": dynamic_threshold,
        "seaming": seaming
    }


def _empty_result():
    return {
        "pitching_frame": None,
        "impact_frame": None,
        "is_full_toss": False,
        "pitch_confidence": 0.0,
        "dynamic_threshold": 0.0,
        "seaming": True # Seaming (moving right)
    }

@handle_exception_and_logging
def second_difference_energy(df, columns=("cx", "cy"), rms=False):
    """
    Compute second difference energy of a trajectory.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing trajectory columns.
    columns : tuple[str]
        Columns to evaluate (e.g. ("cy",), ("cx",), or ("cx", "cy")).
    rms : bool
        If True, return RMS of second differences instead of mean squared energy.

    Returns
    -------
    float
        Second difference energy (lower = smoother).
    """

    energies = []

    for col in columns:
        values = df[col].to_numpy(dtype=float)

        if len(values) < 3:
            continue

        d2 = np.diff(values, n=2)

        if rms:
            energies.append(np.sqrt(np.mean(d2**2)))
        else:
            energies.append(np.mean(d2**2))

    if not energies:
        return np.nan

    return float(np.mean(energies))


from itertools import combinations
# import numpy as np

import numpy as np

@handle_exception_and_logging
def greedy_repair_trajectory(
    df,
    columns=("cx","cy",),
    rms=False,
    protect_endpoints=True,
    min_improvement=0.05,
    max_repairs=None,
):
    """
    Iteratively repair trajectory points by replacing each candidate with the
    mean of its neighboring points.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns 'cx' and 'cy'.
    columns : tuple
        Columns used by second_difference_energy().
    rms : bool
        Passed to second_difference_energy().
    protect_endpoints : bool
        If True, first and last points are never modified.
    min_improvement : float
        Minimum fractional improvement required to accept a repair.
        Example: 0.05 = 5%.
    max_repairs : int or None
        Maximum number of repairs. None = unlimited.

    Returns
    -------
    repaired_df : DataFrame
    repaired_indices : list
        Original dataframe indices that were repaired.
    original_score : float
    final_score : float
    """

    repaired = df.copy()

    original_score = second_difference_energy(
        repaired,
        columns=columns,
        rms=rms,
    )

    current_score = original_score

    repaired_indices = []

    if protect_endpoints:
        candidates = list(range(1, len(repaired) - 1))
    else:
        candidates = list(range(len(repaired)))

    while True:

        if max_repairs is not None and len(repaired_indices) >= max_repairs:
            break

        best_score = current_score
        best_point = None
        best_df = None

        for i in candidates:

            if repaired.index[i] in repaired_indices:
                continue

            test = repaired.copy()

            prev = repaired.iloc[i - 1][["cx", "cy"]].to_numpy(dtype=float)
            nxt = repaired.iloc[i + 1][["cx", "cy"]].to_numpy(dtype=float)

            mean = (prev + nxt) / 2.0

            test.iloc[i, test.columns.get_loc("cx")] = mean[0]
            test.iloc[i, test.columns.get_loc("cy")] = mean[1]

            score = second_difference_energy(
                test,
                columns=columns,
                rms=rms,
            )

            if score < best_score:
                best_score = score
                best_point = i
                best_df = test

        if best_point is None:
            break

        improvement = (current_score - best_score) / current_score

        if improvement < min_improvement:
            break

        repaired = best_df
        current_score = best_score
        repaired_indices.append(repaired.index[best_point])

    return (
        repaired,
        repaired_indices,
        original_score,
        current_score,
    )

@handle_exception_and_logging
def remove_best_two_points(df,
                           columns=("cx","cy"),
                           protect_endpoints=True,
                           rms=False):
    """
    Find the best two points to remove to minimize second difference energy.

    Parameters
    ----------
    df : pandas.DataFrame
    columns : tuple
        Passed to second_difference_energy().
    protect_endpoints : bool
        If True, first and last rows cannot be removed.
    rms : bool
        Passed to second_difference_energy().

    Returns
    -------
    best_df : DataFrame
        DataFrame with the two best points removed.
    removed_indices : tuple
        Original DataFrame indices that were removed.
    original_score : float
    best_score : float
    """

    original_score = second_difference_energy(df, columns=columns, rms=rms)

    if protect_endpoints:
        candidates = list(df.index[1:-1])
    else:
        candidates = list(df.index)

    best_score = np.inf
    best_pair = None
    best_df = df.copy()

    for idx1, idx2 in combinations(candidates, 2):

        df_test = df.drop([idx1, idx2])

        score = second_difference_energy(
            df_test,
            columns=columns,
            rms=rms
        )

        if score < best_score:
            best_score = score
            best_pair = (idx1, idx2)
            best_df = df_test

    return best_df, best_pair, original_score, best_score

@handle_exception_and_logging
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

    @handle_exception_and_logging 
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


@handle_exception_and_logging
def apply_pinch_smoothing(df, sharpness=0.9):
    """
    Apply pinch curve smoothing to pandas DataFrame.
    
    Parameters:
    df: pandas DataFrame with columns ['frame', 'cx', 'cy', 'predicted']
    sharpness: cusp sharpness parameter (default 0.2 for production)
    
    Returns:
    Same structured DataFrame with smoothed 'cy' values
    """
    # Validate input
    required_cols = ['frame', 'cx', 'cy', 'predicted']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"DataFrame must contain columns: {required_cols}")
    
    # Work on copy to preserve original
    result_df = df.copy()
    
    # Group by 'predicted' (assuming multiple trajectories)
    for pred_group, group_df in df.groupby('predicted'):
        if len(group_df) < 3:  # Skip short trajectories
            continue
            
        x = group_df['cx'].values
        y = group_df['cy'].values
        
        # Apply pinch smoothing to cy only
        new_x, new_y, peak_idx = create_pinch_curve(x, y, sharpness)
        
        # Update only cy column for this group
        result_df.loc[group_df.index, 'cy'] = new_y
    
    return result_df

@handle_exception_and_logging 
def create_pinch_curve(x, y, sharpness=0.9):
    """Core pinch curve function (production optimized)"""
    new_x = x.copy()
    new_y = np.zeros_like(x)
    
    peak_idx = np.argmax(y)
    start_x, start_y = x[0], y[0]
    peak_x, peak_y = x[peak_idx], y[peak_idx]
    end_x, end_y = x[-1], y[-1]
    
    LEFT_POINTS = peak_idx - 1
    RIGHT_POINTS = len(x) - peak_idx - 1
    
    # FIXED POINTS
    new_y[0] = start_y
    new_y[peak_idx] = peak_y
    new_y[-1] = end_y
    
    # LEFT SIDE
    # if LEFT_POINTS > 0:
    #     t_left = np.linspace(0.1, 0.9, LEFT_POINTS)
    #     dist_left = 1 - t_left
    #     cusp_left = dist_left ** sharpness
    #     new_y[1:peak_idx] = start_y + (peak_y - start_y) * (1 - cusp_left)
    
    # RIGHT SIDE
    if RIGHT_POINTS > 0:
        t_right = np.linspace(0.05, 0.95, RIGHT_POINTS)
        cusp_right = t_right ** sharpness
        new_y[peak_idx+1:-1] = peak_y - (peak_y - end_y) * cusp_right[:-1] if RIGHT_POINTS > 1 else []
        if RIGHT_POINTS > 1:
            new_y[-2] = peak_y - (peak_y - end_y) * (0.95 ** sharpness)
    
    return new_x, new_y, peak_idx

class LBWDetectionModel:
    @handle_exception_and_logging 
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # yolo_model_path_stump = os.path.join("AI_models", "stump_detection.pt")
        yolo_model_path_stump = os.path.join(os.getenv("STUMP_DETECTION_MODEL_PATH", "AI_models/stump-detection"), "stump_detection.pt")
        print("➡ Using Stump Model:", yolo_model_path_stump)
        self.stump_detection_model = YOLO(yolo_model_path_stump).to(self.device)
        print("Stump detection Model is:", self.stump_detection_model.info())
        self.stump_img_path = None
        self.input_video_path = None
        self.output_video_path = 'output_video.mp4'
        self.output_dir = None
        self.percentageDetections = 0.0
        self.second_stump_detection = False
        # Create random file name for output image
        name = "output_image" + str(np.random.randint(0, 1000)) + ".jpg"
        self.output_image_path = name
        self.overlayed_stump_image = None
        self.masked_video = None
        self.MODEL = 'yolo'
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

##############################################
        # # Initialize delivery history
        # self.delivery_history = DeliveryHistory()
##################################################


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
        self.total_frames = 0
        self.stump_annotated_template = None  # Pre-annotated stump frame template
        self.selected_stump = None  # Batting stump coords
        self.has_ball_below_stump = False  # Cumulative flag for BELOW_STUMP
        self.seaming = None  # Will be computed post-detection

        self.pre_positions = []
        self.post_detected_positions = []
        self.impact_pos = None
        self.two_boxes_image = None
       
    @handle_exception_and_logging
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
    @handle_exception_and_logging
    def overlay_image(self, background, foreground, coords, alpha=0.5):
        x1, y1, x2, y2 = coords
        resized_fg = cv2.resize(foreground, (x2 - x1, y2 - y1))
        roi = background[y1:y2, x1:x2]
        blended = cv2.addWeighted(roi, 1 - alpha, resized_fg, alpha, 0)
        background[y1:y2, x1:x2] = blended

    @handle_exception_and_logging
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
        # annotated_image = image
        annotated_image = image.copy()
        # print("Second stump detection flag is:", self.second_stump_detection)
        if not self.second_stump_detection:
            print("Detecting stumps on image:", self.stump_img_path)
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


    @handle_exception_and_logging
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

    @handle_exception_and_logging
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

    @handle_exception_and_logging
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

    @handle_exception_and_logging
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
    
    @handle_exception_and_logging
    def keep_only_two_boxes(self):
        """
        Keeps only the regions inside the two bounding boxes and saves
        the result next to self.input_video. Returns the saved file path.
        """
        img = self.overlayed_stump_image
        boxes = self.DETECTED_BOXES

        if img is None or len(boxes) != 2:
            return None

        h, w = img.shape[:2]

        # Create mask
        mask = np.zeros((h, w), dtype=np.uint8)

        for (x1, y1, x2, y2) in boxes:
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w, int(x2)), min(h, int(y2))
            mask[y1:y2, x1:x2] = 255

        result = cv2.bitwise_and(img, img, mask=mask)

        # --- Build output path ---
        video_path = self.input_video_path
        base_dir = os.path.dirname(video_path)
        video_name = os.path.splitext(os.path.basename(video_path))[0]

        output_path = os.path.join(base_dir, f"{video_name}_two_boxes.png")

        # Save image
        cv2.imwrite(output_path, result)

        return output_path

    @handle_exception_and_logging
    def preprocess_video(self):
        print("Old Stump image path:", self.stump_img_path)
        self.masked_video, self.stump_img_path = extract_masked_region_video_and_image(self)
        self.input_video_path = self.masked_video
        print("➡ Masked video path:", self.masked_video)
        print("➡ Input video path:", self.input_video_path)
        print("➡ Stump image path:", self.stump_img_path)
        print("Old detected boxes:", self.DETECTED_BOXES)
        print("🔍 Detecting new stumps in converted stump image...")
        self.overlayed_stump_image = self.detect_and_draw_boxes_with_overlay(cv2.imread(self.stump_img_path), stump_img=cv2.imread(self.stump_img_path), class_name='stumps', draw=False)
        self.second_stump_detection = True
        self.two_boxes_image = self.keep_only_two_boxes()
        if self.DETECTED_BOXES: #self.check_stumps():
            print("New Stumps detected successfully:", self.DETECTED_BOXES)
        else:
            raise RuntimeError("Stump detection failed. Ensure the stump image is clear and properly framed.")
        ## Trimming video
        #self.input_video_path = trimmer(self)
        #self.masked_video = self.input_video_path
        #print("➡ Trimmed video path:", self.input_video_path)
        # exit()
        # We are no longer running RT-DETR in the loop; the motion_trim6
        # module will operate directly on the input video.  Keep the
        # previous code above for reference but bypass it entirely.
        base_dir = os.path.dirname(self.input_video_path)
        # deliverables will still land in same output root
        deliveries_dir = os.path.join(base_dir, "deliveries_rtdetr")

        print("\n[LBW] *** skipping RT-DETR stage and using motion_trim6 (raw input) ***")
        print("[LBW] Input video:", self.input_video_path)
        print("[LBW] Delivery validator dir:", deliveries_dir)

        # trim directly from input video instead of RT-DETR output
        # if we detected stumps earlier in the pipeline we can reuse
        # the coordinates instead of letting motion_trim6 run its own
        # detector.  pass all detected boxes for suppression.
        stump_bboxes = None
        if self.DETECTED_BOXES:
            stump_bboxes = list(self.DETECTED_BOXES)  # copy list of tuples
            _ = stump_bboxes  # debugger
        print("Passing stump boxes to motion_trim6:", stump_bboxes)

        # prepare annotated output video path inside results directory
        annotated_path = None
        if self.output_dir:
            annotated_path = os.path.join(self.output_dir, "annotated_delivery.mp4")

        # attempt to trim using the new biomechanical algorithm
        try:
            base_dir = os.path.dirname(self.input_video_path)
            rtdetr_out_dir = os.path.join(base_dir, "intermediate_rtdetr_results")
        
            print("\n[LBW] Starting RT-DETR stage")
            print("[LBW] Input video:", self.input_video_path)
            print("[LBW] RT-DETR output dir:", rtdetr_out_dir)
        
            # --------------------------------------------------
            # 1. Run RT-DETR inference
            # --------------------------------------------------
            csv_path, rtdetr_video = run_rtdetr_on_video(
                self.input_video_path,
                output_dir=rtdetr_out_dir
            )
        
            print("\n[LBW] After RT-DETR inference:")
            print("  CSV exists:", os.path.exists(csv_path), csv_path)
            print("  VIS exists:", os.path.exists(rtdetr_video), rtdetr_video)
        
            print("[LBW] Files in RT-DETR dir:")
            for f in sorted(os.listdir(rtdetr_out_dir)):
                print("   -", f)
        
            # --------------------------------------------------
            # 2. Validate + trim delivery
            # --------------------------------------------------
            deliveries_dir = os.path.join(base_dir, "deliveries_rtdetr")
            print("\n[LBW] Running delivery validator")
            print("[LBW] Deliveries dir:", deliveries_dir)
        
            # trimmed = validate_and_trim(
            #     rtdetr_video,
            #     output_dir=deliveries_dir
            # )
            trimmed = validate_and_trim(
                analysis_video=self.input_video_path,
                clean_video=self.input_video_path,
                output_dir=self.output_dir,
                stump_bboxes=stump_bboxes,
                annotate_output=annotated_path,
            )
            if annotated_path:
                print(f"📹 Annotated delivery video will be saved to: {annotated_path}")

            print("\n[LBW] motion_trim6 output:", trimmed)

            if trimmed and os.path.exists(trimmed):
                # success – use the clip produced by motion_trim6
                self.input_video_path = trimmed
                self.masked_video = self.input_video_path
                print("➡ motion_trim6 trimmed video selected:", self.input_video_path)
            else:
                # new algorithm failed; keep original video but do not
                # automatically fall back to legacy trimmer.
                # The caller may choose to rerun trimming separately.
                print("⚠️ motion_trim6 returned no clip; keeping raw input")
        except Exception as e:
            logger.warning(f"motion_trim6 failed ({e}); keeping original video")

        # NOTE: legacy trimmer is no longer invoked automatically.  If the
        # older algorithm is desired it can be called explicitly from
        # outside this method (e.g. `trimmer(self)`).
        return

    @handle_exception_and_logging
    def _collect_data_from_video(self, draw_bboxes=False, model_loaded = None, session=None, input_name=None, output_name=None):
        """
        First pass: Collects all data (frames, positions, flags) without trajectory drawing.
        Assumes stumps are detected once.
        """
        # Detect stumps once (no drawing)
        # stump_img = cv2.imread(self.stump_img_path)
        # _ = self.detect_and_draw_boxes_with_overlay(stump_img, stump_img, draw=True)
        # if len(self.DETECTED_BOXES) == 2:
        #     self.selected_stump = min(self.DETECTED_BOXES, key=lambda stump: stump[1])
        # self.detect_and_crop(stump_img, class_name='stumps')
        cap = cv2.VideoCapture(self.input_video_path)

        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print("Total Frames:", self.total_frames)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            self.frames.append(frame.copy())
        cap.release()

        # self.masked_video = mask_video_except_roi(self)

        if self.MODEL == "v2":
            print("🔁 Using TrackNet v2 pipeline")
            collect_data_tracknet_v2(self, draw_bboxes)
        elif self.MODEL == "v3":
            print("🔁 Using TrackNet v3 (CSV) pipeline")
            collect_data_tracknet_v3(self, draw_bboxes)
        elif self.MODEL == "v4":
            from utils.track_net_v4.tracknet_collect_v4 import collect_data_tracknet_v4
            print("🔁 Using Run TrackNet v4 pipeline")
            collect_data_tracknet_v4(self, draw_bboxes)
        elif self.MODEL == "v4_modified":
            from utils.track_net_v4_modified.tracknet_collect_v4 import collect_data_tracknet_v4_modified
            print("🔁 Using Run TrackNet v4 modified pipeline")
            collect_data_tracknet_v4_modified(self, model = model_loaded)  
        elif self.MODEL == "v4_modified_onnx":
            print("🔁 Using Run TrackNet v4 modified ONNX pipeline")
            collect_data_tracknet_v4_modified_onnx(self, session=session, input_name=input_name, output_name=output_name)
        elif self.MODEL == "v4_modified_openvino":
            print("🔁 Using Run TrackNet v4 modified OpenVINO pipeline")
            collect_data_tracknet_v4_modified_openvino(self, session=session)#, input_name=input_name, output_name=output_name)
        elif self.MODEL == "v5":
            print("🔁 Using Run TrackNet v5 pipeline")
            collect_data_tracknet_v5(self, draw_bboxes)
        elif self.MODEL == "v5_onnx":
            print("🔁 Using Run TrackNet v5 ONNX pipeline")
            collect_data_tracknet_v5_onnx(self, session=session, input_name=input_name, output_name=output_name)
        elif self.MODEL == "v5_openvino":
            print("🔁 Using Run TrackNet v5 OpenVINO pipeline")
            collect_data_tracknet_v5_openvino(self, draw_bboxes)
        elif self.MODEL == "yolo":
            print("🔁 Using YOLO  pipeline")
            collect_data_yolo(self, draw_bboxes)

        # print(self.total_frames, self.ball_detections_df)
        print(self.ball_detections_df)
        self.percentageDetections = len(self.ball_detections_df) / self.total_frames * 100.0
        print(f"✅ Detection Summary: {len(self.ball_detections_df)} / {self.total_frames} frames ({self.percentageDetections:.2f}%)")
        
        # Send the detections for review:
        self.annotated_image = annotate_image(self.stump_img_path, self.ball_detections_df)
        print("This how the detections look right now:", self.annotated_image)

        # Use abstracted annotation portal
        
        # result = send_annotated_image_for_check(self.annotated_image, self.input_video_path)

        # if result is None:
        #     decision, new_df = None, None
        # else:
        #     decision, new_df = result

        # if decision is None:
        #     print("⌛ No review response received. Continuing normal flow.")
        # elif decision == "reject_with_annotation":
        #     print(f"New Ball detections: {new_df}")
        #     print("❌ Reviewer rejected.")
        #     self.ball_detections_df = new_df
        # elif decision == "approve":
        #     print("✅ Reviewer approved.")
        return

    @handle_exception_and_logging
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

    @handle_exception_and_logging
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
        self.output_video_path = os.path.join(self.output_dir,"intermediate_output_" + os.path.basename(self.input_video_path))
        print("Intermediate Output video will be saved to:", self.output_video_path)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.output_video_path, fourcc, fps, (frame_width, frame_height))

        # Pre-compute stump overlays (same for all frames)
        print("Overlaying stump images on all frames using detected boxes...",self.DETECTED_BOXES,"from:", self.stump_img_path)
        stump_img = cv2.imread(self.stump_img_path)
        stump_annotated = self.overlayed_stump_image #self.detect_and_draw_boxes_with_overlay(stump_img, stump_img, draw=True)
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

    @handle_exception_and_logging
    def process_video(self, model_loaded=None, session=None, input_name=None, output_name=None):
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
        self._collect_data_from_video(draw_bboxes=False, model_loaded=model_loaded, session=session, input_name=input_name, output_name=output_name)  # Set True if want bboxes in output
        print(f"Total frames processed: {self.total_frames}")
        if len(self.ball_detections_df) < 3:
            return (False, "Insufficient ball detections")

        # FIXED: Validate DETECTED_BOXES before proceeding
        if len(self.DETECTED_BOXES) != 2 or len(self.DETECTED_BOXES[0]) != 4 or len(self.DETECTED_BOXES[1]) != 4:
            print("Warning: Invalid stump detection. DETECTED_BOXES:", self.DETECTED_BOXES)
            return (False, "Stump detection failed")

        # FIXED: Pre-detection smoothing within detection span (no outside addition)
        # original_df = self.ball_detections_df.copy()  # Original detections only
        # num_original = len(original_df)
        
        # if num_original < 2:
        #     return (False, "Too few detections for smoothing")
        # # # Integrate outlier removal here
        # # original_df, outliers_removed = remove_outliers_hybrid(original_df)
        # # num_outliers = outliers_removed.sum()
        # # print(f"Removed {num_outliers} outliers using hybrid method")
        # # num_original -= num_outliers  # Update count after removal
        # # min_frame = int(original_df['frame'].min())
        # # max_frame = int(original_df['frame'].max())
        # # span_frames = max_frame - min_frame + 1
        # # print(f"Detection span: frames {min_frame} to {max_frame} ({num_original} original points after outlier removal)")

        # min_frame = int(original_df['frame'].min())
        # max_frame = int(original_df['frame'].max())
        # span_frames = max_frame - min_frame + 1
        # print(f"Detection span: frames {min_frame} to {max_frame} ({num_original} original points)")

        # # FIXED: Track original frames for rendering control
        # self.original_frames = sorted(original_df['frame'].unique().tolist())
        # print(f"Original YOLO frames: {self.original_frames}")

        # # Create base df_full for span frames (will fill all within span)
        # span_frames_list = list(range(min_frame, max_frame + 1))
        # df_full = pd.DataFrame({'frame': span_frames_list})

        # # Merge original to df_full (NaNs for gaps within span)
        # df_full = df_full.merge(original_df[['frame', 'cx', 'cy', 'method']], on='frame', how='left')
        # df_full = df_full.sort_values('frame').reset_index(drop=True)  # FIXED: Ensure ordered for interp/SavGol

        # # FIXED: Fit and evaluate CubicSpline on original for smoothing before detection
        # orig_sorted = original_df.sort_values('frame').drop_duplicates(subset=['frame'], keep='first')  # FIXED: Drop dups for strict increasing
        # num_unique = len(orig_sorted)
        # if num_unique >= 3:
        #     frames_orig = orig_sorted['frame'].values
        #     cx_orig = orig_sorted['cx'].values
        #     cy_orig = orig_sorted['cy'].values
        #     try:
        #         if len(np.unique(frames_orig)) == len(frames_orig):  # Confirm strict increasing
        #             spline_x = CubicSpline(frames_orig, cx_orig)
        #             spline_y = CubicSpline(frames_orig, cy_orig)
        #             # FIXED: Always evaluate spline at all frames (override originals for smooth curve, no kinks)
        #             df_full['cx'] = [spline_x(f) for f in df_full['frame']]
        #             df_full['cy'] = [spline_y(f) for f in df_full['frame']]
        #             # Set method='YOLO' for all (smoothed)
        #             df_full['method'] = 'YOLO'
        #             smoothing_method = "CubicSpline"
        #             print(f"Smoothed within span using {smoothing_method} on {num_unique} unique original points ({span_frames - num_original} gaps filled)")
        #         else:
        #             raise ValueError("Frames not strictly increasing after dedup")
        #     except Exception as e:
        #         print(f"CubicSpline fit error: {e}, falling back to linear")
        #         smoothing_method = "linear"
        # else:
        #     # Fallback: linear interp within span (now on sorted)
        #     df_full['cx'] = df_full['cx'].interpolate(method='linear')
        #     df_full['cy'] = df_full['cy'].interpolate(method='linear')
        #     # FIXED: Limited ffill/bfill to fill end NaNs (1 step, within span; no extrapolation)
        #     df_full['cx'] = df_full['cx'].ffill(limit=1).bfill(limit=1)
        #     df_full['cy'] = df_full['cy'].ffill(limit=1).bfill(limit=1)
        #     df_full['method'] = df_full['method'].fillna('YOLO')
        #     smoothing_method = "linear"
        #     print(f"Smoothed within span using {smoothing_method} ({span_frames - num_original} gaps filled)")

        # # FIXED: Post-spline SavGol filter to reduce kinks (applied after spline for final smoothness)
        # df_for_detection = df_full.copy()  # Spline-only for accurate peak detection
        # n_points = len(df_full)
        # nan_before_savgol = df_full[['cx', 'cy']].isna().sum().sum()
        # if nan_before_savgol > 0:
        #     print(f"Warning: {nan_before_savgol} NaNs before SavGol; filling with linear first")
        #     df_full['cx'] = df_full['cx'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
        #     df_full['cy'] = df_full['cy'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
        # if n_points >= 5:  # Min for reasonable SavGol
        #     window_length = min(11, n_points // 2 * 2 + 1)  # Odd, default 11 or adaptive
        #     polyorder = 2
        #     try:
        #         df_full['cx'] = savgol_filter(df_full['cx'].values, window_length=window_length, polyorder=polyorder)
        #         df_full['cy'] = savgol_filter(df_full['cy'].values, window_length=window_length, polyorder=polyorder)
        #         print(f"Applied SavGol filter: window={window_length}, order={polyorder} on {n_points} points")
        #     except Exception as e:
        #         print(f"SavGol filter error: {e}, skipping")
        # else:
        #     print("Skipped SavGol: too few points")
        # print(df_full)
        # # FIXED: Check and handle remaining NaNs post-SavGol
        # nan_after = df_full[['cx', 'cy']].isna().sum().sum()
        # if nan_after > 0:
        #     print(f"Warning: {nan_after} NaNs after SavGol at frames: {df_full[df_full['cx'].isna() | df_full['cy'].isna()]['frame'].tolist()}")
        #     # Fill last resort: mean of non-NaN
        #     df_full['cx'] = df_full['cx'].fillna(df_full['cx'].mean())
        #     df_full['cy'] = df_full['cy'].fillna(df_full['cy'].mean())
        # print(f"Final NaNs in df_full: {df_full[['cx', 'cy']].isna().sum().sum()}")

        # # FIXED: Update ball_detections_df to SavGol-smoothed within-span DF (no dropna, all filled)
        # self.ball_detections_df = df_full.copy()
        # print(f"Pre-detection DF: {len(self.ball_detections_df)} points (smoothed)")
        #### Filter Outliers #####
        self.ball_detections_df,_ = remove_outliers_kalman_mahalanobis(self.ball_detections_df)
        print("After Outlier removal 1:", self.ball_detections_df)
        # self.ball_detections_df = clean_tracknet_trajectory(self.ball_detections_df)
        # print("After Initial FP removal:", self.ball_detections_df)
        min_frame = int(self.ball_detections_df['frame'].min())
        max_frame = int(self.ball_detections_df['frame'].max())
        span_frames = max_frame - min_frame + 1
        print(f"Detection span: frames {min_frame} to {max_frame}")
        # print("Ball Detection Dataframe:",self.ball_detections_df)
        
        # Detect pitching and impact (now on pre-smoothed DF within span)
        detection_result = detect_pitch_and_impact(
            self.ball_detections_df, 
            min_decrease_frames=1, 
            vel_win=5, 
            prom_mult=1.0, 
            scale_method='mad',
            use_second_candidate=False  # Adjust as needed
        )
        
        pitching_frame = detection_result['pitching_frame']
        impact_frame = detection_result['impact_frame']
        is_full_toss = detection_result['is_full_toss']
        dynamic_threshold = detection_result['dynamic_threshold']
        self.seaming = detection_result['seaming']
        self.PITCH_FRAME = pitching_frame
        self.IMPACT_FRAME = impact_frame
        self.HITTING_FRAME = impact_frame + 2 if impact_frame else 0
        self.FULL_TOSS_FLAG = is_full_toss
        # print("Here")          
        if pitching_frame is None and impact_frame is None:
            return (False, "Pitching or impact not detected")
        
        print(f"Detected: Pitching frame {pitching_frame}, Impact frame {impact_frame}, Full toss: {is_full_toss}, Threshold: {dynamic_threshold}, Seaming: {self.seaming}")

        # FIXED: Rebuild positions_per_frame: Only within span (None/empty outside [min_frame, max_frame])
        # Reset to full total_frames
        self.positions_per_frame = [None] * self.total_frames
        dropped_rows = 0
        # FIXED: Clean loop over iterrows() with NaN guard
        for _, row in self.ball_detections_df.iterrows():
            if pd.isna(row['cx']) or pd.isna(row['cy']):
                dropped_rows += 1
                continue  # Skip NaN (should be 0 now)
            frame_idx = int(row['frame']) - 1  # 0-based
            if 0 <= frame_idx < self.total_frames:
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
        # self.render_video_with_trajectories(pitching_frame_for_render if 'pitching_frame_for_render' in locals() else pitching_frame, impact_frame, y_limit)
        # FIXED: Success if smoothed points exist; for full toss, skip pitching checks (only impact in span)
        if len(self.ball_detections_df) < 3:
            return (False, "Insufficient smoothed points")
        if not is_full_toss and (pitching_frame is None or pitching_frame < min_frame or impact_frame > max_frame):
            return (False, "Pitch Bounce or post trajectory not detected")
        if is_full_toss and (impact_frame is None or impact_frame > max_frame):
            return (False, "Impact not detected for full toss")

        # FIXED: Compute temp for seaming deviation (skip for full toss or no post)
        # temp = []
        # if not is_full_toss and pitching_frame and impact_frame:
        #     post_positions = [self.positions_per_frame[f-1] for f in range(pitching_frame + 1, impact_frame + 1) if f-1 < self.total_frames and self.positions_per_frame[f-1]]
        #     prev = 0
        #     for pos in post_positions:
        #         if pos:
        #             curr_x = pos[0][0]
        #             if prev != 0:
        #                 temp.append(abs(prev - curr_x))
        #             prev = curr_x
        #     self.seaming = np.mean(temp) if temp else None  # Set seaming
        # else:
        #     self.seaming = None
        # print("temp", temp)
        return (True, "successfully done")

    @handle_exception_and_logging
    def smoothing(self, polyorder=1):
        cutoff_frame = (
            self.PITCH_FRAME
            if self.PITCH_FRAME is not None
            else self.IMPACT_FRAME
        )
        original_df = self.FINAL_TRAJECTORY_POINTS[self.FINAL_TRAJECTORY_POINTS["frame"] < cutoff_frame].copy()
        num_original = len(original_df)

        # df_upsampled = upsample_trajectory_for_rendering(original_df)
        # original_df = df_upsampled.copy()  # Use upsampled for smoothing to enhance density
        # print(f"Original post-pitch detections: {(original_df)} points after upsampling")

        if num_original < 2:
            return (False, "Too few detections for smoothing")
        
        min_frame = int(original_df['frame'].min())
        max_frame = int(original_df['frame'].max())
        span_frames = max_frame - min_frame + 1
        print(f"Detection span: frames {min_frame} to {max_frame} ({num_original} original points)")
    
        # Track original frames for rendering control
        self.original_frames = sorted(original_df['frame'].unique().tolist())
    
        # Create base df_full for span frames (will fill all within span)
        span_frames_list = list(range(min_frame, max_frame + 1))
        df_full = pd.DataFrame({'frame': span_frames_list})
    
        # Merge original to df_full (NaNs for gaps within span)
        df_full = df_full.merge(original_df[['frame', 'cx', 'cy']], on='frame', how='left')
        df_full = df_full.sort_values('frame').reset_index(drop=True)
    
        # Primary smoothing: CubicSpline preferred, linear fallback
        orig_sorted = original_df.sort_values('frame').drop_duplicates(subset=['frame'], keep='first')
        num_unique = len(orig_sorted)
        smoothing_method = "linear"  # Default fallback
        
        if num_unique >= 3:
            frames_orig = orig_sorted['frame'].values
            cx_orig = orig_sorted['cx'].values
            cy_orig = orig_sorted['cy'].values
            try:
                if len(np.unique(frames_orig)) == len(frames_orig):  # Strict increasing
                    spline_x = PchipInterpolator(frames_orig, cx_orig)#, bc_type='natural')
                    spline_y = PchipInterpolator(frames_orig, cy_orig)#, bc_type='natural')
                    df_full['cx'] = [spline_x(f) for f in df_full['frame']]
                    df_full['cy'] = [spline_y(f) for f in df_full['frame']]
                    smoothing_method = "Pchip"
                    print(f"Smoothed within span using {smoothing_method} on {num_unique} unique original points ({span_frames - num_original} gaps filled)")
                else:
                    raise ValueError("Frames not strictly increasing after dedup")
            except Exception as e:
                print(f"CubicSpline fit error: {e}, falling back to linear")
        else:
            print(f"Insufficient unique points ({num_unique}), using linear")
    
        # Fallback/Linear case (handles both insufficient points and spline failure)
        if smoothing_method == "linear":
            df_full['cx'] = pd.to_numeric(df_full['cx'], errors='coerce').interpolate(method='linear', limit_direction='both')
            df_full['cy'] = pd.to_numeric(df_full['cy'], errors='coerce').interpolate(method='linear', limit_direction='both')
            # df_full['cx'] = df_full['cx'].interpolate(method='linear')
            # df_full['cy'] = df_full['cy'].interpolate(method='linear')
            df_full['cx'] = df_full['cx'].ffill(limit=1).bfill(limit=1)
            df_full['cy'] = df_full['cy'].ffill(limit=1).bfill(limit=1)
            print(f"Smoothed within span using {smoothing_method} ({span_frames - num_original} gaps filled)")
    
        # Preserve spline-only copy for accurate peak detection
        df_for_detection = df_full.copy()
    
        # Post-smoothing SavGol filter for final refinement
        n_points = len(df_full)
        nan_before_savgol = df_full[['cx', 'cy']].isna().sum().sum()
        if nan_before_savgol > 0:
            print(f"Warning: {nan_before_savgol} NaNs before SavGol; filling with linear first")
            df_full['cx'] = df_full['cx'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
            df_full['cy'] = df_full['cy'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
        
        if n_points >= 5:
            window_length = min(51, n_points // 2 * 2 - 1)  # Odd window
            #polyorder = 1
            try:
                df_full['cx'] = savgol_filter(df_full['cx'].values, window_length=window_length, polyorder=polyorder)
                df_full['cy'] = savgol_filter(df_full['cy'].values, window_length=window_length, polyorder=polyorder)
                print(f"Applied SavGol filter: window={window_length}, order={polyorder} on {n_points} points")
            except Exception as e:
                print(f"SavGol filter error: {e}, skipping")
        else:
            print("Skipped SavGol: too few points")
        
        print(df_full)
        
        # Final NaN handling
        nan_after = df_full[['cx', 'cy']].isna().sum().sum()
        if nan_after > 0:
            print(f"Warning: {nan_after} NaNs after SavGol at frames: {df_full[df_full['cx'].isna() | df_full['cy'].isna()]['frame'].tolist()}")
            df_full['cx'] = df_full['cx'].fillna(df_full['cx'].mean())
            df_full['cy'] = df_full['cy'].fillna(df_full['cy'].mean())
        print(f"Final NaNs in df_full: {df_full[['cx', 'cy']].isna().sum().sum()}")

        # Match by frame column and insert/add new points while maintaining sorted order
        mask = self.FINAL_TRAJECTORY_POINTS["frame"] < cutoff_frame
        pre_pitch_frames = self.FINAL_TRAJECTORY_POINTS[mask]["frame"].values
        
        for _, row in df_full.iterrows():
            frame_val = row['frame']
            
            # Check if frame already exists in ENTIRE trajectory (not just pre-pitch mask)
            existing_mask = self.FINAL_TRAJECTORY_POINTS["frame"] == frame_val
            
            if existing_mask.any():
                # Update existing frame row
                existing_idx = self.FINAL_TRAJECTORY_POINTS[existing_mask].index[0]
                self.FINAL_TRAJECTORY_POINTS.loc[existing_idx, 'cx'] = row['cx']
                self.FINAL_TRAJECTORY_POINTS.loc[existing_idx, 'cy'] = row['cy']
            else:
                # Find correct insertion point in the sorted frame sequence
                all_frames = self.FINAL_TRAJECTORY_POINTS["frame"].values
                insert_pos = np.searchsorted(all_frames, frame_val)
                
                # Create new row with proper positioning
                new_row = pd.DataFrame([{
                    'frame': frame_val,
                    'cx': row['cx'],
                    'cy': row['cy']
                }])
                
                # Insert at correct position using pd.concat
                if insert_pos == 0:
                    # Insert at beginning
                    self.FINAL_TRAJECTORY_POINTS = pd.concat([new_row, self.FINAL_TRAJECTORY_POINTS], ignore_index=True)
                elif insert_pos == len(self.FINAL_TRAJECTORY_POINTS):
                    # Append to end
                    self.FINAL_TRAJECTORY_POINTS = pd.concat([self.FINAL_TRAJECTORY_POINTS, new_row], ignore_index=True)
                else:
                    # Insert in middle
                    self.FINAL_TRAJECTORY_POINTS = pd.concat([
                        self.FINAL_TRAJECTORY_POINTS.iloc[:insert_pos],
                        new_row,
                        self.FINAL_TRAJECTORY_POINTS.iloc[insert_pos:]
                    ], ignore_index=True)
        
        # Final sort ensures frame order (safe operation)
        self.FINAL_TRAJECTORY_POINTS = self.FINAL_TRAJECTORY_POINTS.sort_values('frame', ignore_index=True)
        self.FINAL_TRAJECTORY_POINTS['predicted'] = self.FINAL_TRAJECTORY_POINTS['predicted'].fillna(0.0)
        # # FIXED: Safe update - align indices and assign column-by-column to avoid shape mismatch
        # mask = self.FINAL_TRAJECTORY_POINTS["frame"] < cutoff_frame
        # pre_pitch_indices = self.FINAL_TRAJECTORY_POINTS[mask].index
        
        # # Ensure df_full has matching length (pad/truncate if needed)
        # if len(df_full) != len(pre_pitch_indices):
        #     print(f"Length mismatch: df_full={len(df_full)}, mask={len(pre_pitch_indices)}. Adjusting df_full.")
        #     if len(df_full) < len(pre_pitch_indices):
        #         # Pad df_full with last values
        #         pad_rows = pd.DataFrame({
        #             'frame': range(df_full['frame'].max() + 1, min_frame + len(pre_pitch_indices)),
        #             'cx': [df_full['cx'].iloc[-1]] * (len(pre_pitch_indices) - len(df_full)),
        #             'cy': [df_full['cy'].iloc[-1]] * (len(pre_pitch_indices) - len(df_full))
        #         })
        #         df_full = pd.concat([df_full, pad_rows], ignore_index=True)
        #     else:
        #         # Truncate df_full
        #         df_full = df_full.iloc[:len(pre_pitch_indices)].reset_index(drop=True)
        
        # # Assign column-by-column using iloc for safety
        # self.FINAL_TRAJECTORY_POINTS.loc[pre_pitch_indices, 'frame'] = df_full['frame'].values
        # self.FINAL_TRAJECTORY_POINTS.loc[pre_pitch_indices, 'cx'] = df_full['cx'].values
        # self.FINAL_TRAJECTORY_POINTS.loc[pre_pitch_indices, 'cy'] = df_full['cy'].values
        
        print(f"Pre-detection DF updated: {len(df_full)} smoothed points in pre-pitch span")

    @handle_exception_and_logging 
    def smoothing_after(self, polyorder=1):
        print("Smoothing post-Pitching:",self.PITCH_FRAME)
        if self.PITCH_FRAME is not None:
            cutoff_frame1 = self.PITCH_FRAME
        else:
            return (False, "No PITCH_FRAME available")
        if self.IMPACT_FRAME is not None:
            cutoff_frame2 = self.IMPACT_FRAME
        else:
            return (False, "No IMPACT_FRAME available")
        print("Cut-off after :",cutoff_frame1, "and before:",cutoff_frame2)
        # Get post-pitch section (frames > cutoff_frame)
        # mask = self.FINAL_TRAJECTORY_POINTS["frame"] > cutoff_frame
        # Get ALL post-pitch detections (including PITCH_FRAME for boundary)
        post_pitch_original = self.ball_detections_df[self.ball_detections_df["frame"] >= cutoff_frame1][self.ball_detections_df["frame"] <= cutoff_frame2 ].copy()
        
        if len(post_pitch_original) < 2:
            return (False, "Too few post-pitch detections")
        
        # CRITICAL: Define span from PITCH_FRAME+1 to LAST detection (fills ALL gaps)
        first_frame_after_pitch = cutoff_frame1 + 1
        last_frame = cutoff_frame2 - 1#int(post_pitch_original['frame'].max())
        span_frames_list = list(range(first_frame_after_pitch, last_frame + 1))
        
        print(f"Filling span: frames {first_frame_after_pitch} to {last_frame}")
        
        # Original detections STRICTLY AFTER PITCH_FRAME for smoothing
        original_df = self.ball_detections_df[self.ball_detections_df["frame"] > cutoff_frame1][self.ball_detections_df["frame"] < cutoff_frame2].copy()
        # original_df = self.ball_detections_df[self.ball_detections_df["frame"] >= cutoff_frame].copy()

        # df_upsampled = upsample_trajectory_for_rendering(original_df, upsample_factor=4)
        # original_df = df_upsampled.copy()  # Use upsampled for smoothing to enhance density

        num_original = len(original_df)
        
        if num_original < 2:
            return (False, "Too few detections for smoothing")
        print("Working on :",original_df)
        min_frame = int(original_df['frame'].min())
        max_frame = int(original_df['frame'].max())
        span_frames = max_frame - min_frame + 1
        print(f"Detection span: frames {min_frame} to {max_frame} ({num_original} original points)")
        
        # Track original frames for rendering control
        self.original_frames = sorted(original_df['frame'].unique().tolist())
        
        # Create base df_full for span frames (will fill all within span)
        span_frames_list = list(range(min_frame, max_frame + 1))
        df_full = pd.DataFrame({'frame': span_frames_list})
        
        # Merge original to df_full (NaNs for gaps within span)
        df_full = df_full.merge(original_df[['frame', 'cx', 'cy']], on='frame', how='left')
        df_full = df_full.sort_values('frame').reset_index(drop=True)
        
        # Primary smoothing: CubicSpline preferred, linear fallback
        orig_sorted = original_df.sort_values('frame').drop_duplicates(subset=['frame'], keep='first')
        num_unique = len(orig_sorted)
        smoothing_method = "linear"  # Default fallback
        
        if num_unique >= 3:
            frames_orig = orig_sorted['frame'].values
            cx_orig = orig_sorted['cx'].values
            cy_orig = orig_sorted['cy'].values
            try:
                if len(np.unique(frames_orig)) == len(frames_orig):  # Strictly increasing
                    from scipy.interpolate import CubicSpline
                    spline_x = PchipInterpolator(frames_orig, cx_orig)#, bc_type='natural')
                    spline_y = PchipInterpolator(frames_orig, cy_orig)#, bc_type='natural')
                    df_full['cx'] = [spline_x(f) for f in df_full['frame']]
                    df_full['cy'] = [spline_y(f) for f in df_full['frame']]
                    print(df_full)
                    print("PchipInterpolator evaluated on full span")
                    smoothing_method = "PchipInterpolator"
                    print(f"Smoothed within span using {smoothing_method} on {num_unique} unique original points ({span_frames - num_original} gaps filled)")
                else:
                    raise ValueError("Frames not strictly increasing after dedup")
            except Exception as e:
                print(f"PchipInterpolator fit error: {e}, falling back to linear")
        else:
            print(f"Insufficient unique points ({num_unique}), using linear")
        
        # Fallback/Linear case (handles both insufficient points and spline failure)
        if smoothing_method == "linear":
            df_full['cx'] = pd.to_numeric(df_full['cx'], errors='coerce').interpolate(method='linear', limit_direction='both')
            df_full['cy'] = pd.to_numeric(df_full['cy'], errors='coerce').interpolate(method='linear', limit_direction='both')
            # df_full['cx'] = df_full['cx'].interpolate(method='linear')
            # df_full['cy'] = df_full['cy'].interpolate(method='linear')
            df_full['cx'] = df_full['cx'].ffill(limit=1).bfill(limit=1)
            df_full['cy'] = df_full['cy'].ffill(limit=1).bfill(limit=1)
            print(f"Smoothed within span using {smoothing_method} ({span_frames - num_original} gaps filled)")
        
        # Preserve spline-only copy for accurate peak detection
        df_for_detection = df_full.copy()
        
        # Post-smoothing SavGol filter for final refinement
        n_points = len(df_full)
        nan_before_savgol = df_full[['cx', 'cy']].isna().sum().sum()
        if nan_before_savgol > 0:
            print(f"Warning: {nan_before_savgol} NaNs before SavGol; filling with linear first")
            df_full['cx'] = df_full['cx'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
            df_full['cy'] = df_full['cy'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
        
        if n_points >= 5:
            from scipy.signal import savgol_filter
            window_length = min(51, n_points // 2 * 2 - 1)  # Odd window
            polyorder = 1
            try:
                df_full['cx'] = savgol_filter(df_full['cx'].values, window_length=window_length, polyorder=polyorder)
                df_full['cy'] = savgol_filter(df_full['cy'].values, window_length=window_length, polyorder=polyorder)
                print(f"Applied SavGol filter: window={window_length}, order={polyorder} on {n_points} points")
            except Exception as e:
                print(f"SavGol filter error: {e}, skipping")
        else:
            print("Skipped SavGol: too few points")
        
        print(df_full)
        
        # Final NaN handling
        nan_after = df_full[['cx', 'cy']].isna().sum().sum()
        if nan_after > 0:
            print(f"Warning: {nan_after} NaNs after SavGol at frames: {df_full[df_full['cx'].isna() | df_full['cy'].isna()]['frame'].tolist()}")
            # df_full['cx'] = df_full['cx'].fillna(df_full['cx'].mean())
            # df_full['cy'] = df_full['cy'].fillna(df_full['cy'].mean())
            df_full['cx'] = df_full['cx'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
            df_full['cy'] = df_full['cy'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
        print(f"Final NaNs in df_full: {df_full[['cx', 'cy']].isna().sum().sum()}")
        
        # FRAME-BASED MERGING: Update/insert smoothed values into main trajectory
        # post_pitch_mask1 = self.ball_detections_df["frame"] > cutoff_frame1
        # post_pitch_mask2 = self.ball_detections_df["frame"] < cutoff_frame2
        
        for _, row in df_full.iterrows():
            frame_val = row['frame']
            
            # Check if frame already exists in entire trajectory
            existing_mask = self.ball_detections_df["frame"] == frame_val
            
            if existing_mask.any():
                # Update existing frame with smoothed values
                existing_idx = self.ball_detections_df[existing_mask].index[0]
                self.ball_detections_df.loc[existing_idx, 'cx'] = row['cx']
                self.ball_detections_df.loc[existing_idx, 'cy'] = row['cy']
            else:
                # Insert new frame at correct position to maintain order
                all_frames = self.ball_detections_df["frame"].values
                insert_pos = np.searchsorted(all_frames, frame_val)
                
                new_row = pd.DataFrame([{
                    'frame': frame_val,
                    'cx': row['cx'],
                    'cy': row['cy']
                }])
                
                # Insert at correct position
                if insert_pos == 0:
                    self.ball_detections_df = pd.concat([new_row, self.ball_detections_df], ignore_index=True)
                elif insert_pos == len(self.ball_detections_df):
                    self.ball_detections_df = pd.concat([self.ball_detections_df, new_row], ignore_index=True)
                else:
                    self.ball_detections_df = pd.concat([
                        self.ball_detections_df.iloc[:insert_pos],
                        new_row,
                        self.ball_detections_df.iloc[insert_pos:]
                    ], ignore_index=True)
        
        # Ensure final trajectory remains sorted by frame
        self.ball_detections_df = self.ball_detections_df.sort_values('frame', ignore_index=True)
        #self.FINAL_TRAJECTORY_POINTS['predicted'] = self.FINAL_TRAJECTORY_POINTS['predicted'].fillna(0.0)
        print(f"Pre-detection DF updated: {len(df_full)} smoothed points merged into post-pitch span")
        return (True, f"Smoothing completed: {smoothing_method} on frames {min_frame}-{max_frame}")

    @handle_exception_and_logging 
    def smoothing_after1(self):
        """
        HAWKEYE-GRADE POST-BOUNCE SMOOTHING: Five Recommendations Implemented
        
        1. SEGMENT-AWARE PHYSICS MODEL: Splits trajectory at bounce point, fits separate
           parabolas pre and post-bounce with physics-enforced angle of incidence/reflection.
        
        2. OUTLIER DETECTION: IQR-based filtering before PCHIP to protect anchors.
        
        3. WEIGHTED PARABOLIC FIT: Pre-bounce uses confidence-weighted ballistic parabola.
        
        4. KALMAN FILTER: 4-state position+velocity filter handles sparse detections.
        
        5. TRAJECTORY UPSAMPLING: Interpolates to 4x density for fluid rendering at 10fps.
        """
        print("🏏 HAWKEYE-GRADE Smoothing post-Pitching:", self.PITCH_FRAME)
        

        


        if self.PITCH_FRAME is None:
            return (False, "No PITCH_FRAME available")
        if self.IMPACT_FRAME is None:
            return (False, "No IMPACT_FRAME available")
        
        cutoff_frame1 = self.PITCH_FRAME
        cutoff_frame2 = self.IMPACT_FRAME
        print(f"  Pitch frame: {cutoff_frame1}, Impact frame: {cutoff_frame2}")
        
        # Extract post-pitch detections (from PITCH_FRAME to IMPACT_FRAME)
        post_pitch_original = self.ball_detections_df[
            (self.ball_detections_df["frame"] >= cutoff_frame1) &
            (self.ball_detections_df["frame"] <= cutoff_frame2)
        ].copy()

        
        if len(post_pitch_original) < 2:
            return (False, "Too few post-pitch detections for smoothing")
        
        # Get full post-pitch range including boundary points for smooth edges
        original_df = self.ball_detections_df[
            (self.ball_detections_df["frame"] > cutoff_frame1) &
            (self.ball_detections_df["frame"] <= cutoff_frame2)
        ].copy()
        
        df_upsampled = upsample_trajectory_for_rendering(original_df)#, upsample_factor=4)
        original_df = df_upsampled.copy()  # Use upsampled for smoothing to enhance density
        print(f"Original post-pitch detections: {(original_df)} points after upsampling")
        num_original = len(original_df)
        if num_original < 2:
            return (False, "Too few detections for segment fitting")
        
        min_frame = int(original_df['frame'].min())
        max_frame = int(original_df['frame'].max())
        span_frames = max_frame - min_frame + 1
        print(f"  Detection span: frames {min_frame}-{max_frame} ({num_original} original points)")
        
        # ============================================================================
        # RECOMMENDATION 2: OUTLIER DETECTION BEFORE PCHIP
        # ============================================================================
        print("\n✓ RECOMMENDATION 2: IQR-based outlier detection")
        original_df_clean, outlier_mask = reject_outliers_iqr(original_df, col='cy', window=5, threshold=2.5)
        
        if len(original_df_clean) < 2:
            print("  ⚠ All detections marked as outliers; using original")
            original_df_clean = original_df.copy()
        else:
            original_df = original_df_clean.copy()
            num_original = len(original_df)
            print(f"  Remaining after filtering: {num_original} points")
        
        # ============================================================================
        # RECOMMENDATION 1: SEGMENT-AWARE PHYSICS MODEL (Bounce Detection)
        # ============================================================================
        # print("\n✓ RECOMMENDATION 1: Segment-aware physics model")
        
        # # Detect bounce frame (raw apex of cy trajectory)
        # cy_vals = original_df['cy'].values
        # bounce_frame_idx = cutoff_frame1 #np.argmax(cy_vals)
        # bounce_frame = int(original_df.iloc[bounce_frame_idx]['frame'])
        # print(f"  Detected bounce apex at frame {bounce_frame} (cy={cy_vals[bounce_frame_idx]:.1f})")
        
        # # Split into pre-bounce and post-bounce segments
        # pre_bounce_df = original_df[original_df['frame'] <= bounce_frame].copy()
        # post_bounce_df = original_df[original_df['frame'] >= bounce_frame].copy()
        
        # print(f"  Pre-bounce: {len(pre_bounce_df)} points")
        # print(f"  Post-bounce: {len(post_bounce_df)} points")
        bounce_frame = cutoff_frame1  # Use PITCH_FRAME as bounce point for cricket
        # pre_bounce_df = original_df[original_df['frame'] <= bounce_frame].copy()
        post_bounce_df = original_df[original_df['frame'] > bounce_frame].copy()
        print(f"  Using PITCH_FRAME as bounce point: {bounce_frame}")
        # print(f"  Pre-bounce: {len(pre_bounce_df)} points")
        print(f"  Post-bounce: {len(post_bounce_df)} points")
        # ============================================================================
        # RECOMMENDATION 3: WEIGHTED PARABOLIC FIT FOR PRE-BOUNCE
        # ============================================================================
        # print("\n✓ RECOMMENDATION 3: Weighted parabolic fit (pre-bounce)")
        
        # if len(pre_bounce_df) >= 3:
        #     popt_pre, pchip_pre_x, pchip_pre_y = fit_ballistic_parabola(
        #         pre_bounce_df, col_x='cx', col_y='cy', col_frame='frame'
        #     )
        #     if popt_pre is not None:
        #         print(f"  Parabola fit (pre): a={popt_pre[0]:.6f}, b={popt_pre[1]:.4f}, c={popt_pre[2]:.2f}")
        #     else:
        #         pchip_pre_x = None
        #         pchip_pre_y = None
        #         print("  ⚠ Parabola fit failed; using PCHIP")
        # else:
        #     pchip_pre_x = None
        #     pchip_pre_y = None
        
        # ============================================================================
        # CREATE SPAN DATAFRAME WITH PRIMARY SMOOTHING (AKIMA FOR SMOOTH BOUNDARIES)
        # ============================================================================
        print("\n✓ Primary smoothing (CubicSpline interpolation for smooth boundaries)")
        
        # Extend evaluation range slightly beyond boundaries for smoother edges
        # eval_min_frame = min_frame  # Extend 2 frames before
        # eval_max_frame = max_frame  # Extend 2 frames after
        # span_frames_list = list(range(eval_min_frame, eval_max_frame + 1))
        # df_full = pd.DataFrame({'frame': span_frames_list})
        
        # Merge detections (will have NaNs in gaps and extensions)
        # df_full = df_full.merge(
        #     original_df[['frame', 'cx', 'cy']],
        #     on='frame',
        #     how='left'
        # )
        df_full = post_bounce_df[['frame', 'cx', 'cy']].copy()  # Focus on post-bounce segment for smoothing
        df_full = df_full.sort_values('frame')#.reset_index(drop=True)
        
        # Sort detected points for interpolation
        df_sorted = original_df.sort_values('frame').drop_duplicates(subset=['frame'], keep='first')
        frames_det = df_sorted['frame'].values.astype(float)
        cx_det = df_sorted['cx'].values
        cy_det = df_sorted['cy'].values
        
        try:
            # Use CubicSpline with natural boundary conditions (zero 2nd derivative at boundaries)
            # This preserves endpoints while providing smooth curves
            pchip_x_all = CubicSpline(frames_det, cx_det, bc_type='natural')
            pchip_y_all = CubicSpline(frames_det, cy_det, bc_type='natural')
            
            # Evaluate on extended span
            df_full['cx'] = pchip_x_all(df_full['frame'])
            df_full['cy'] = pchip_y_all(df_full['frame'])
            
            print(f"  CubicSpline (natural BC, endpoints preserved) evaluated on {len(df_full)} frames")
            smoothing_method = "CubicSpline_natural"
        
        except Exception as e:
            print(f"  ⚠ CubicSpline failed: {e}; falling back to linear")
            # Linear interpolation fallback
            df_full['cx'] = df_full['cx'].interpolate(method='linear', limit_direction='both')
            df_full['cy'] = df_full['cy'].interpolate(method='linear', limit_direction='both')
            df_full['cx'] = df_full['cx'].ffill(limit=1).bfill(limit=1)
            df_full['cy'] = df_full['cy'].ffill(limit=1).bfill(limit=1)
            smoothing_method = "Linear"
        print(df_full)
        # Physics constraint: enforce reflection at bounce
        # Compute incoming slope at bounce (pre-bounce derivative)
        # if len(pre_bounce_df) >= 2 and bounce_frame_idx >= 1:
        #     pre_bounce_indexed = original_df[original_df['frame'] <= bounce_frame].reset_index(drop=True)
        #     if len(pre_bounce_indexed) >= 2:
        #         dy_incoming = cy_vals[bounce_frame_idx] - cy_vals[bounce_frame_idx - 1]
        #         dx_incoming = 1.0  # 1 frame unit
        #         incoming_slope = dy_incoming / (dx_incoming + 1e-9)
                
        #         # Coefficient of restitution for cricket ~ 0.65
        #         CoR = 0.65
        #         outgoing_slope_target = -CoR * incoming_slope
                
        #         print(f"  Physics constraint: incoming_slope={incoming_slope:.4f}, CoR={CoR}, outgoing={outgoing_slope_target:.4f}")
                
                # Apply reflection constraint to post-bounce (optional damping)
                # This would be used to adjust post-bounce trajectory angles
        
        # ============================================================================
        # RECOMMENDATION 4: KALMAN FILTER FOR FINAL SMOOTHING
        # ============================================================================
        print("\n✓ RECOMMENDATION 4: Kalman filter (4-state: position + velocity)")
        
        df_full_clean = df_full.dropna(subset=['cx', 'cy']).copy()
        df_kalman = apply_kalman_filter_trajectory(
            df_full_clean,
            fps=self.FPS,
            process_noise_pos=1.0,
            process_noise_vel=10.0,
            measurement_noise=5.0
        )
        
        # Replace cx, cy with Kalman-smoothed values
        df_full = df_full.merge(
            df_kalman[['frame', 'cx', 'cy']],
            on='frame',
            how='left',
            suffixes=('_old', '')
        )
        # Remove old columns if they exist
        if 'cx_old' in df_full.columns:
            df_full = df_full.drop(columns=['cx_old', 'cy_old'])
        
        df_full = df_full.sort_values('frame')#.reset_index(drop=True)
        print(f"  Kalman-smoothed trajectory: {len(df_full)} points")
        print(df_full)
        # ============================================================================
        # RECOMMENDATION 5: TRAJECTORY UPSAMPLING FOR RENDERING
        # ============================================================================
        # print("\n✓ RECOMMENDATION 5: Trajectory upsampling (4x) for fluid rendering")
        
        # df_upsampled = upsample_trajectory_for_rendering(df_full, upsample_factor=4)
        
        # Store upsampled trajectory for rendering (optional high-density version)
        # self.trajectory_upsampled = df_upsampled.copy()
        # print(f"  Upsampled trajectory: {(df_upsampled)} points (4x density)")
        # df_full = self.trajectory_upsampled.copy()  # Use upsampled for merging back
        
        # ============================================================================
        # MERGE BACK INTO MAIN TRAJECTORY
        # ============================================================================
        print("\n✓ Merging smoothed post-pitch trajectory back into ball_detections_df")
        
        # Track original frames
        self.original_frames = sorted(original_df['frame'].unique().tolist())
        print(f"  Original frames for rendering control: {self.original_frames}")
        # OPTIMIZED: preserve upsampled point cloud (including subframe coordinates) and replace originals
        # Merge keys using outer join to keep all values from df_full and existing set
        merged = pd.merge(
            self.ball_detections_df,
            df_full[['frame', 'cx', 'cy']],
            on='frame',
            how='outer',
            suffixes=('', '_smooth')
        )
        print(f"  Merged trajectory has {len(merged)} points (original {len(self.ball_detections_df)}, smoothed {len(df_full)})")
        # Prefer smoothed values where available
        merged['cx'] = merged['cx_smooth'].combine_first(merged['cx'])
        merged['cy'] = merged['cy_smooth'].combine_first(merged['cy'])
        merged = merged.drop(columns=['cx_smooth', 'cy_smooth'])

        # Sort and dedupe by frame (last entry wins for any duplicates)
        self.ball_detections_df = merged.sort_values('frame', ignore_index=True)
        self.ball_detections_df = self.ball_detections_df.drop_duplicates(subset=['frame'], keep='last')

        # Final sort
        self.ball_detections_df = self.ball_detections_df.sort_values('frame', ignore_index=True)
        self.ball_detections_df = self.ball_detections_df.sort_values('frame', ignore_index=True)
        
        print(f"\n✅ Hawkeye-grade smoothing complete!")
        print(f"   • Bounce frame: {bounce_frame}")
        print(f"   • Smoothing method: {smoothing_method} + Kalman + Upsample 4x")
        print(f"   • Post-pitch span: {min_frame}-{max_frame} ({span_frames} frames, {num_original} orig → {len(df_full)} smoothed)")
        
        return (True, f"✅ Hawkeye smoothing: {smoothing_method}+Kalman on bounce@{bounce_frame}")

    @handle_exception_and_logging 
    def find_tangent_and_fit_line(self):
        print("Linear smoothing Pre-Pitching:",self.PITCH_FRAME)
        if self.PITCH_FRAME is None:
            return (False, "No PITCH_FRAME available")
        cutoff_frame1 = self.PITCH_FRAME
        print(f"  Pitch frame: {cutoff_frame1}")

        df = self.FINAL_TRAJECTORY_POINTS[(self.FINAL_TRAJECTORY_POINTS["frame"] <= cutoff_frame1)].copy()
        # Sort by frame
        df = df.sort_values('frame')#.reset_index(drop=True)
        
        # External point P (last frame)
        P = df.iloc[-1]
        x0, y0 = P['cx'], P['cy']
        
        # Curve points (exclude P)
        curve_df = df.iloc[:-1].reset_index(drop=True)
        n = len(curve_df)
        
        best_idx = None
        min_error = float('inf')
        
        # --- Step 1: Find tangent point using angle comparison ---
        for i in range(n-1, 0, -1):
            xi, yi = curve_df.loc[i, ['cx', 'cy']]
            
            # slope from P to current point
            if xi == x0:
                continue
            m_line = (yi - y0) / (xi - x0)
            theta_line = np.arctan(m_line)
            
            # curve slope (central diff preferred)
            if i > 0 and i < n-1:
                x_prev, y_prev = curve_df.loc[i-1, ['cx', 'cy']]
                x_next, y_next = curve_df.loc[i+1, ['cx', 'cy']]
                
                if (x_next - x_prev) == 0:
                    continue
                m_curve = (y_next - y_prev) / (x_next - x_prev)
            else:
                x_prev, y_prev = curve_df.loc[i-1, ['cx', 'cy']]
                if (xi - x_prev) == 0:
                    continue
                m_curve = (yi - y_prev) / (xi - x_prev)
            
            theta_curve = np.arctan(m_curve)
            
            error = abs(theta_line - theta_curve)
            
            if error < min_error:
                min_error = error
                best_idx = i
        
        if best_idx is None:
            return None
        
        # --- Step 2: Extract tangent point ---
        print(f"  Best tangent index: {best_idx}")
        # best_idx -= 1
        tangent_point = curve_df.loc[best_idx]

        print(f"  Tangent point found at frame {tangent_point['frame']} with angle error {min_error:.4f} radians")
        
        # --- Endpoints (STRICTLY preserved) ---
        start = df.iloc[best_idx]
        end = df.iloc[-1]

        f0, x0, y0 = start['frame'], start['cx'], start['cy']
        f1, x1, y1 = end['frame'], end['cx'], end['cy']

        if f1 == f0:
            raise ValueError("Invalid frame range")

        # --- Interpolation parameter ---
        # t = (self.ball_detections_df['frame'] - f0) / (f1 - f0)

        # Create mask for only the required frame range
        mask = (self.FINAL_TRAJECTORY_POINTS['frame'] >= f0) & (self.FINAL_TRAJECTORY_POINTS['frame'] <= f1)
        print("Before linear fit, frames in range:", self.FINAL_TRAJECTORY_POINTS[mask])
        # Compute t ONLY for masked frames
        frames = self.FINAL_TRAJECTORY_POINTS.loc[mask, 'frame']
        t = (frames - f0) / (f1 - f0)

        # Apply straight line ONLY within range
        self.FINAL_TRAJECTORY_POINTS.loc[mask, 'cx'] = x0 + t * (x1 - x0)
        self.FINAL_TRAJECTORY_POINTS.loc[mask, 'cy'] = y0 + t * (y1 - y0)
        print("After linear fit, frames in range:", self.FINAL_TRAJECTORY_POINTS[mask])
        return (True, "Pre-pitch tangential linear fit successful")

    @handle_exception_and_logging 
    def find_tangent_and_fit_line2(self):
        print("Linear smoothing Post-Pitching:",self.PITCH_FRAME)
        if self.PITCH_FRAME is None:
            return (False, "No PITCH_FRAME available")
        cutoff_frame1 = self.PITCH_FRAME
        print(f"  Pitch frame: {cutoff_frame1}")

        df = self.ball_detections_df[(self.ball_detections_df["frame"] >= cutoff_frame1)].copy()
        # Sort by frame
        df = df.sort_values('frame')#.reset_index(drop=True)
        
        # External point P (last frame)
        P = df.iloc[0]
        x0, y0 = P['cx'], P['cy']
        
        # Curve points (exclude P)
        curve_df = df.iloc[:-1].reset_index(drop=True)
        n = len(curve_df)
        
        best_idx = None
        min_error = float('inf')
        
        # --- Step 1: Find tangent point using angle comparison ---
        for i in range(1, n):
            xi, yi = curve_df.loc[i, ['cx', 'cy']]
            
            # slope from P to current point
            if xi == x0:
                continue
            m_line = (yi - y0) / (xi - x0)
            theta_line = np.arctan(m_line)
            
            # curve slope (central diff preferred)
            if i > 0 and i < n-1:
                x_prev, y_prev = curve_df.loc[i-1, ['cx', 'cy']]
                x_next, y_next = curve_df.loc[i+1, ['cx', 'cy']]
                
                if (x_next - x_prev) == 0:
                    continue
                m_curve = (y_next - y_prev) / (x_next - x_prev)
            else:
                x_prev, y_prev = curve_df.loc[i-1, ['cx', 'cy']]
                if (xi - x_prev) == 0:
                    continue
                m_curve = (yi - y_prev) / (xi - x_prev)
            
            theta_curve = np.arctan(m_curve)
            
            error = abs(theta_line - theta_curve)
            
            if error < min_error:
                min_error = error
                best_idx = i
        
        if best_idx is None:
            return None
        
        # --- Step 2: Extract tangent point ---
        print(f"  Best tangent index: {best_idx}")
        # best_idx -= 1
        tangent_point = curve_df.loc[best_idx]

        print(f"  Tangent point found at frame {tangent_point['frame']} with angle error {min_error:.4f} radians")
        
        # --- Endpoints (STRICTLY preserved) ---
        start = df.iloc[best_idx]
        end = df.iloc[-1]

        f0, x0, y0 = start['frame'], start['cx'], start['cy']
        f1, x1, y1 = end['frame'], end['cx'], end['cy']

        if f1 == f0:
            raise ValueError("Invalid frame range")

        # --- Interpolation parameter ---
        # t = (self.ball_detections_df['frame'] - f0) / (f1 - f0)

        # Create mask for only the required frame range
        mask = (self.ball_detections_df['frame'] >= f0) & (self.ball_detections_df['frame'] <= f1)
        print("Before linear fit, frames in range:", self.ball_detections_df[mask])
        # Compute t ONLY for masked frames
        frames = self.ball_detections_df.loc[mask, 'frame']
        t = (frames - f0) / (f1 - f0)

        # Apply straight line ONLY within range
        self.ball_detections_df.loc[mask, 'cx'] = x0 + t * (x1 - x0)
        self.ball_detections_df.loc[mask, 'cy'] = y0 + t * (y1 - y0)
        print("After linear fit, frames in range:", self.ball_detections_df[mask])
        return (True, "Post-pitch tangential linear fit successful")

    @handle_exception_and_logging 
    def find_tangent_and_fit_line3(self):
        print("Linear smoothing Pre-Impact:",self.IMPACT_FRAME)
        if self.IMPACT_FRAME is None:
            return (False, "No IMPACT_FRAME available")
        cutoff_frame1 = self.IMPACT_FRAME
        print(f"  Impact frame: {cutoff_frame1}")

        if self.PITCH_FRAME is None:
            return (False, "No PITCH_FRAME available")
        cutoff_frame2 = self.PITCH_FRAME
        print(f"  Pitch frame: {cutoff_frame2}")

        df = self.ball_detections_df[(self.ball_detections_df["frame"] <= cutoff_frame1) & (self.ball_detections_df["frame"] >= cutoff_frame2)].copy()
        # Sort by frame
        df = df.sort_values('frame')#.reset_index(drop=True)
        
        # External point P (last frame)
        P = df.iloc[-1]
        x0, y0 = P['cx'], P['cy']
        
        # Curve points (exclude P)
        curve_df = df.iloc[:-1].reset_index(drop=True)
        n = len(curve_df)
        
        best_idx = None
        min_error = float('inf')
        
        # --- Step 1: Find tangent point using angle comparison ---
        for i in range(n-1, 0, -1):
            xi, yi = curve_df.loc[i, ['cx', 'cy']]
            
            # slope from P to current point
            if xi == x0:
                continue
            m_line = (yi - y0) / (xi - x0)
            theta_line = np.arctan(m_line)
            
            # curve slope (central diff preferred)
            if i > 0 and i < n-1:
                x_prev, y_prev = curve_df.loc[i-1, ['cx', 'cy']]
                x_next, y_next = curve_df.loc[i+1, ['cx', 'cy']]
                
                if (x_next - x_prev) == 0:
                    continue
                m_curve = (y_next - y_prev) / (x_next - x_prev)
            else:
                x_prev, y_prev = curve_df.loc[i-1, ['cx', 'cy']]
                if (xi - x_prev) == 0:
                    continue
                m_curve = (yi - y_prev) / (xi - x_prev)
            
            theta_curve = np.arctan(m_curve)
            
            error = abs(theta_line - theta_curve)
            
            if error < min_error:
                min_error = error
                best_idx = i
        
        if best_idx is None:
            return None
        
        # --- Step 2: Extract tangent point ---
        print(f"  Best tangent index: {best_idx}")
        # best_idx -= 1
        tangent_point = curve_df.loc[best_idx]

        print(f"  Tangent point found at frame {tangent_point['frame']} with angle error {min_error:.4f} radians")
        
        # --- Endpoints (STRICTLY preserved) ---
        start = df.iloc[best_idx]
        end = df.iloc[-1]

        f0, x0, y0 = start['frame'], start['cx'], start['cy']
        f1, x1, y1 = end['frame'], end['cx'], end['cy']

        if f1 == f0:
            raise ValueError("Invalid frame range")

        # --- Interpolation parameter ---
        # t = (self.ball_detections_df['frame'] - f0) / (f1 - f0)

        # Create mask for only the required frame range
        mask = (self.ball_detections_df['frame'] >= f0) & (self.ball_detections_df['frame'] <= f1)
        print("Before linear fit, frames in range:", self.ball_detections_df[mask])
        # Compute t ONLY for masked frames
        frames = self.ball_detections_df.loc[mask, 'frame']
        t = (frames - f0) / (f1 - f0)

        # Apply straight line ONLY within range
        self.ball_detections_df.loc[mask, 'cx'] = x0 + t * (x1 - x0)
        self.ball_detections_df.loc[mask, 'cy'] = y0 + t * (y1 - y0)
        print("After linear fit, frames in range:", self.ball_detections_df[mask])
        return (True, "Post-pitch tangential linear fit successful")    

    @handle_exception_and_logging 
    def smoothing_linear(self):
        print("Linear interpolation post-Pitching:",self.PITCH_FRAME)
        if self.PITCH_FRAME is None:
            return (False, "No PITCH_FRAME available")
        if self.IMPACT_FRAME is None:
            return (False, "No IMPACT_FRAME available")
        if self.IMPACT_FRAME <= self.PITCH_FRAME:
            return (False, "IMPACT_FRAME must be greater than PITCH_FRAME")
        cutoff_frame1 = self.PITCH_FRAME
        cutoff_frame2 = self.IMPACT_FRAME
        print(f"  Pitch frame: {cutoff_frame1}, Impact frame: {cutoff_frame2}")
        
        # Extract post-pitch detections (from PITCH_FRAME to IMPACT_FRAME)
        post_pitch_original = self.ball_detections_df[
            (self.ball_detections_df["frame"] >= cutoff_frame1) &
            (self.ball_detections_df["frame"] <= cutoff_frame2)
        ].copy()

        # orig_sorted = (
        #     post_pitch_original
        #     .sort_values('frame')
        #     .drop_duplicates(subset=['frame'], keep='first')
        # )

        if len(post_pitch_original) < 2:
            raise ValueError("Too few points for straight line")

        # --- Endpoints (STRICTLY preserved) ---
        start = post_pitch_original.iloc[0]
        end = post_pitch_original.iloc[-1]

        f0, x0, y0 = start['frame'], start['cx'], start['cy']
        f1, x1, y1 = end['frame'], end['cx'], end['cy']

        if f1 == f0:
            raise ValueError("Invalid frame range")

        # --- Interpolation parameter ---
        # t = (self.ball_detections_df['frame'] - f0) / (f1 - f0)

        # Create mask for only the required frame range
        mask = (self.ball_detections_df['frame'] >= f0) & (self.ball_detections_df['frame'] <= f1)

        # Compute t ONLY for masked frames
        frames = self.ball_detections_df.loc[mask, 'frame']
        t = (frames - f0) / (f1 - f0)

        # Apply straight line ONLY within range
        self.ball_detections_df.loc[mask, 'cx'] = x0 + t * (x1 - x0)
        self.ball_detections_df.loc[mask, 'cy'] = y0 + t * (y1 - y0)

        return (True, "Linear interpolation applied between endpoints")


    @handle_exception_and_logging 
    def smoothing_after_impact(self):
        cutoff_frame = self.IMPACT_FRAME
        mask = self.FINAL_TRAJECTORY_POINTS["frame"] > cutoff_frame
        original_df = self.FINAL_TRAJECTORY_POINTS[mask].copy()
        
        if len(original_df) != 3:
            return (False, f"Expected exactly 3 points, got {len(original_df)}")
        
        # CRITICAL: Force numeric conversion FIRST
        df_smooth = original_df.sort_values('frame').reset_index(drop=True)
        frames = pd.to_numeric(df_smooth['frame'], errors='coerce').astype(float).values
        cx_orig = pd.to_numeric(df_smooth['cx'], errors='coerce').astype(float).values
        cy_orig = pd.to_numeric(df_smooth['cy'], errors='coerce').astype(float).values
        
        # Validate conversion
        if np.any(np.isnan(frames)) or np.any(np.isnan(cx_orig)) or np.any(np.isnan(cy_orig)):
            print(f"Data conversion failed. Raw types: frame={df_smooth['frame'].dtype}, cx={df_smooth['cx'].dtype}, cy={df_smooth['cy'].dtype}")
            return (False, "Non-numeric data detected")
        
        print(f"Original 3 points:\nframes: {frames.tolist()}\ncx: {cx_orig.tolist()}\ncy: {cy_orig.tolist()}")
        
        # Simple weighted smoothing - NO polyfit needed
        weights = np.array([0.25, 0.5, 0.25])  # Center-weighted
        cx_smooth = 0.2 * cx_orig + 0.8 * np.mean(cx_orig)  # 80% original + 20% mean pull
        cy_smooth = 0.2 * cy_orig + 0.8 * np.mean(cy_orig)
        
        # Assign back
        indices = self.FINAL_TRAJECTORY_POINTS[mask].index
        self.FINAL_TRAJECTORY_POINTS.loc[indices, 'cx'] = cx_smooth
        self.FINAL_TRAJECTORY_POINTS.loc[indices, 'cy'] = cy_smooth
        
        print(f"Smoothed:\ncx: {cx_smooth.tolist()}\ncy: {cy_smooth.tolist()}")
        return (True, "3 points smoothed successfully")

    # def smoothing_after_impact(self):
    #     cutoff_frame = self.IMPACT_FRAME
    #     original_df = self.FINAL_TRAJECTORY_POINTS[self.FINAL_TRAJECTORY_POINTS["frame"] > cutoff_frame].copy()
    #     num_original = len(original_df)
        
    #     if num_original < 2:
    #         return (False, "Too few detections for smoothing")
        
    #     min_frame = int(original_df['frame'].min())
    #     max_frame = int(original_df['frame'].max())
    #     span_frames = max_frame - min_frame + 1
    #     print(f"Detection span: frames {min_frame} to {max_frame} ({num_original} original points)")
    
    #     # Track original frames for rendering control
    #     self.original_frames = sorted(original_df['frame'].unique().tolist())
    
    #     # Create base df_full for span frames (will fill all within span)
    #     span_frames_list = list(range(min_frame, max_frame + 1))
    #     df_full = pd.DataFrame({'frame': span_frames_list})
    
    #     # Merge original to df_full (NaNs for gaps within span)
    #     df_full = df_full.merge(original_df[['frame', 'cx', 'cy']], on='frame', how='left')
    #     df_full = df_full.sort_values('frame').reset_index(drop=True)
    
    #     # Primary smoothing: CubicSpline preferred, linear fallback
    #     orig_sorted = original_df.sort_values('frame').drop_duplicates(subset=['frame'], keep='first')
    #     num_unique = len(orig_sorted)
    #     smoothing_method = "linear"  # Default fallback
        
    #     if num_unique >= 3:
    #         frames_orig = orig_sorted['frame'].values
    #         cx_orig = orig_sorted['cx'].values
    #         cy_orig = orig_sorted['cy'].values
    #         # try:
    #         #     if len(np.unique(frames_orig)) == len(frames_orig):  # Strict increasing
    #         #         spline_x = CubicSpline(frames_orig, cx_orig)
    #         #         spline_y = CubicSpline(frames_orig, cy_orig)
    #         #         df_full['cx'] = [spline_x(f) for f in df_full['frame']]
    #         #         df_full['cy'] = [spline_y(f) for f in df_full['frame']]
    #         #         smoothing_method = "CubicSpline"
    #         #         print(f"Smoothed within span using {smoothing_method} on {num_unique} unique original points ({span_frames - num_original} gaps filled)")
    #         #     else:
    #         #         raise ValueError("Frames not strictly increasing after dedup")
    #         # except Exception as e:
    #         #     print(f"CubicSpline fit error: {e}, falling back to linear")
    #     else:
    #         print(f"Insufficient unique points ({num_unique}), using linear")
    
    #     # Fallback/Linear case (handles both insufficient points and spline failure)
    #     if smoothing_method == "linear":
    #         df_full['cx'] = df_full['cx'].interpolate(method='linear')
    #         df_full['cy'] = df_full['cy'].interpolate(method='linear')
    #         df_full['cx'] = df_full['cx'].ffill(limit=1).bfill(limit=1)
    #         df_full['cy'] = df_full['cy'].ffill(limit=1).bfill(limit=1)
    #         print(f"Smoothed within span using {smoothing_method} ({span_frames - num_original} gaps filled)")
    
    #     # Preserve spline-only copy for accurate peak detection
    #     df_for_detection = df_full.copy()
    
    #     # Post-smoothing SavGol filter for final refinement
    #     n_points = len(df_full)
    #     nan_before_savgol = df_full[['cx', 'cy']].isna().sum().sum()
    #     if nan_before_savgol > 0:
    #         print(f"Warning: {nan_before_savgol} NaNs before SavGol; filling with linear first")
    #         df_full['cx'] = df_full['cx'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
    #         df_full['cy'] = df_full['cy'].interpolate(method='linear').ffill(limit=1).bfill(limit=1)
        
    #     if n_points >= 5:
    #         window_length = min(11, n_points // 2 * 2 + 1)  # Odd window
    #         polyorder = 1
    #         try:
    #             df_full['cx'] = savgol_filter(df_full['cx'].values, window_length=window_length, polyorder=polyorder)
    #             df_full['cy'] = savgol_filter(df_full['cy'].values, window_length=window_length, polyorder=polyorder)
    #             print(f"Applied SavGol filter: window={window_length}, order={polyorder} on {n_points} points")
    #         except Exception as e:
    #             print(f"SavGol filter error: {e}, skipping")
    #     else:
    #         print("Skipped SavGol: too few points")
        
    #     print(df_full)
        
    #     # Final NaN handling
    #     nan_after = df_full[['cx', 'cy']].isna().sum().sum()
    #     if nan_after > 0:
    #         print(f"Warning: {nan_after} NaNs after SavGol at frames: {df_full[df_full['cx'].isna() | df_full['cy'].isna()]['frame'].tolist()}")
    #         df_full['cx'] = df_full['cx'].fillna(df_full['cx'].mean())
    #         df_full['cy'] = df_full['cy'].fillna(df_full['cy'].mean())
    #     print(f"Final NaNs in df_full: {df_full[['cx', 'cy']].isna().sum().sum()}")
    
    #     # FIXED: Safe update - align indices and assign column-by-column to avoid shape mismatch
    #     mask = self.FINAL_TRAJECTORY_POINTS["frame"] > cutoff_frame
    #     pre_pitch_indices = self.FINAL_TRAJECTORY_POINTS[mask].index
        
    #     # Ensure df_full has matching length (pad/truncate if needed)
    #     if len(df_full) != len(pre_pitch_indices):
    #         print(f"Length mismatch: df_full={len(df_full)}, mask={len(pre_pitch_indices)}. Adjusting df_full.")
    #         if len(df_full) < len(pre_pitch_indices):
    #             # Pad df_full with last values
    #             pad_rows = pd.DataFrame({
    #                 'frame': range(df_full['frame'].max() + 1, min_frame + len(pre_pitch_indices)),
    #                 'cx': [df_full['cx'].iloc[-1]] * (len(pre_pitch_indices) - len(df_full)),
    #                 'cy': [df_full['cy'].iloc[-1]] * (len(pre_pitch_indices) - len(df_full))
    #             })
    #             df_full = pd.concat([df_full, pad_rows], ignore_index=True)
    #         else:
    #             # Truncate df_full
    #             df_full = df_full.iloc[:len(pre_pitch_indices)].reset_index(drop=True)
        
    #     # Assign column-by-column using iloc for safety
    #     self.FINAL_TRAJECTORY_POINTS.loc[pre_pitch_indices, 'frame'] = df_full['frame'].values
    #     self.FINAL_TRAJECTORY_POINTS.loc[pre_pitch_indices, 'cx'] = df_full['cx'].values
    #     self.FINAL_TRAJECTORY_POINTS.loc[pre_pitch_indices, 'cy'] = df_full['cy'].values
        
    #     print(f"Pre-detection DF updated: {len(df_full)} smoothed points in post-impact span")

    
    
    @handle_exception_and_logging 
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
    @handle_exception_and_logging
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
    
    @handle_exception_and_logging 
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
            new_point = tuple(v - 2 for v in point)
        elif x2a < x2b:
            polygon_points = [
                [x1a, y1a],  # Upper left of first box
                [x2a, y1a],  # Upper right of first box
                [x2b, y2b],  # Lower right of second box
                [x1b, y2b],  # Lower left of second box
                [x1a, y2a],  # Lower left of first box
            ]
            new_point = tuple((point[0] + 2, point[1] - 2))  # Swap and adjust for perspective
        else:
            polygon_points = [
                [x1a, y1a],  # Upper left of first box
                [x2a, y1a],  # Upper right of first box
                [x2a, y2a],  # Lower right of first box
                [x2b, y2b],  # Lower right of second box
                [x1b, y2b],  # Lower left of second box
                [x1a, y2a],  # Lower left of first box
            ]
            new_point = point
        
        polygon = np.array(polygon_points, np.int32).reshape((-1, 1, 2))
        result = cv2.pointPolygonTest(polygon, new_point, False)
        return result
    
    @handle_exception_and_logging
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

    @handle_exception_and_logging
    def hitting_stumps(self, stump_coordinates, point):
        avg_y = [((box[1] + box[3]) / 2) for box in self.DETECTED_BOXES]
        sort_idx = np.argsort(avg_y)
        batting_stump = self.DETECTED_BOXES[sort_idx[0]]  # Nearer stumps (higher avg y)
        bowling_stump = self.DETECTED_BOXES[sort_idx[1]]
        print("Batting stump for hitting check:", batting_stump)
        print("Bowling stump for hitting check:", bowling_stump)

        (x1, y1, x2, y2) = batting_stump
        
        polygon_points = np.array([
            [x1, y1],  # Upper left of stump A
            [x1, y2],  # Upper right of stump B
            [x2, y2],  # Lower right of stump B
            [x2, y1],  # Lower left of stump A
        ], np.int32).reshape((-1, 1, 2))

        print(f"Checking point {point} against stump polygon with points: {polygon_points.reshape(-1,2).tolist()}")
        point = (int(point[0]), int(point[1]))
        result = cv2.pointPolygonTest(polygon_points, point, False)
        # result = False
        print(f"[HittingCheck] Ball at {point}, stump box={polygon_points.reshape(-1,2).tolist()}, result={result}")


        if result > 0:
            return "HITTING"
        elif result == 0:
            return "UMPIRE'S CALL"
        else:
            return "MISSING"
        
    @handle_exception_and_logging
    def draw_result_pitching_impact(self, player = True, umpirecall = False):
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
        
        # impact_text = "INLINE" if impact else "OUTSIDE"
        impact_text = "INLINE" if impact == 1 else ("UMPIRE'S CALL" if impact == 0 else "OUTSIDE")
        print(f"Results - Pitching: {pitching_text}, Impact: {impact_text}")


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

    @handle_exception_and_logging    
    def draw_result_hitting(self, player = True, umpirecall = False):
        # FIXED: Handle invalid points/stumps gracefully
        hitting_text = self.hitting_stumps(self.DETECTED_BOXES, self.HITTING_STUMPS or self.IMPACT_POINT)  # Fallback to IMPACT if no extension
        # impact_text = "INLINE" if impact else "OUTSIDE"
        print(f"Results - Hitting: {hitting_text}")
        
        if hitting_text == "HITTING":
            self.HITTING_RESULT = 0
        elif hitting_text == "MISSING":
            self.HITTING_RESULT = 1
        elif hitting_text == "UMPIRE'S CALL":
            self.HITTING_RESULT = 2
        else:
            self.HITTING_RESULT = None

    @handle_exception_and_logging        
    def get_result(self, input_video_path, stump_img_path, output_dir, righty = True, model = 'yolo', model_loaded = None, session=None, input_name=None, output_name=None):
        try:
            self.MODEL = model
            self.SESSION = session
            self.INPUT_NAME = input_name
            self.OUTPUT_NAME = output_name

            ##############################check this######################3
            self.batsman_side = righty
            #######################################
            self.input_video_path = input_video_path
            print("Input video path:", self.input_video_path)
            self.stump_img_path = stump_img_path
            self.output_dir = output_dir
            # self.output_video_path = os.path.join(self.output_dir,"intermediate_output_" + os.path.basename(self.input_video_path))
            # print("Intermediate Output video will be saved to:", self.output_video_path)
            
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
            
            # self._convert_inputs_to_720p()
            self.overlayed_stump_image = self.detect_and_draw_boxes_with_overlay(cv2.imread(self.stump_img_path), stump_img=cv2.imread(self.stump_img_path), class_name='stumps', draw=False)
            if self.DETECTED_BOXES: #self.check_stumps():
                print("Stumps detected successfully:", self.DETECTED_BOXES)
            else:
                raise RuntimeError("Stump detection failed. Ensure the stump image is clear and properly framed.")
            # exit()

            self.preprocess_video()

            result = self.process_video(model_loaded, session, input_name, output_name)
            # print("Result:", result)total.
            if result[0] == False:
                return result[1]
            # if self.PITCH_FRAME:
            #     pitch_pos = self.ball_detections_df[self.ball_detections_df['frame'] == self.PITCH_FRAME][['cx', 'cy']].iloc[0].values
            #     pitch_next_pos = self.ball_detections_df[self.ball_detections_df['frame'] > self.PITCH_FRAME][['cx', 'cy']].iloc[0].values
            #     print(f"Pitching Position: {pitch_pos}, Next Frame Position: {pitch_next_pos}")
            #     if np.linalg.norm(np.array(pitch_pos) - np.array(pitch_next_pos)) < 15 and self.ball_detections_df[self.ball_detections_df['frame'] > self.PITCH_FRAME].shape[0] > 2:
            #         print("Pitching position is too close to next frame. Removing next frame.")
            #         self.ball_detections_df = self.ball_detections_df[self.ball_detections_df['frame'] != self.ball_detections_df[self.ball_detections_df['frame'] > self.PITCH_FRAME]['frame'].iloc[0]]

            #### Draw Results Pitching, Impact  ####
            self.draw_result_pitching_impact(righty)
            
            self.ball_detections_df = self.ball_detections_df[self.ball_detections_df['frame'] <= self.IMPACT_FRAME]
            
            # self.smoothing(2)
            # self.smoothing_linear()
            
        
            if self.PITCH_FRAME:
                if self.ball_detections_df[self.ball_detections_df['frame'] == self.IMPACT_FRAME].index[0] - self.ball_detections_df[self.ball_detections_df['frame'] == self.PITCH_FRAME].index[0] <= 2:
                    self.smoothing_linear()#self.smoothing_after1()
            else:
                self.smoothing_after(2)
                self.find_tangent_and_fit_line3()
                self.find_tangent_and_fit_line2()
                self.smoothing_after(2)
            if self.PITCH_FRAME and self.IMPACT_FRAME and self.IMPACT_FRAME > self.PITCH_FRAME:
                print(f"Second Difference Energy: {second_difference_energy(self.ball_detections_df[self.ball_detections_df['frame'] >= self.PITCH_FRAME][self.ball_detections_df['frame'] <= self.IMPACT_FRAME ].copy())}")
                mask = (
                    (self.ball_detections_df["frame"] >= self.PITCH_FRAME) &
                    (self.ball_detections_df["frame"] <= self.IMPACT_FRAME)
                )

                segment = self.ball_detections_df.loc[mask].copy()

                new_df, repaired_pts, old_score, new_score = greedy_repair_trajectory(
                    segment,
                    min_improvement=0.05,
                )

                # Update only the repaired columns
                self.ball_detections_df.loc[mask, ["cx", "cy"]] = new_df[["cx", "cy"]].values
                print(f"Original score : {old_score:.3f}")
                print(f"Final score    : {new_score:.3f}")
                print("Repaired rows  :", repaired_pts)
            print(f"Ball detections after smoothing\n{(self.ball_detections_df)}")

            ########### Smoothing Check ########################################################
            shape = None
            if self.PITCH_FRAME and self.IMPACT_FRAME and self.IMPACT_FRAME > self.PITCH_FRAME:
                df_segment = self.ball_detections_df[
                    (self.ball_detections_df['frame'] > self.PITCH_FRAME) & 
                    (self.ball_detections_df['frame'] < self.IMPACT_FRAME)
                ].copy()
                
                p1 = self.ball_detections_df[self.ball_detections_df['frame'] == self.PITCH_FRAME][['cx', 'cy']].iloc[0].values #df_segment[['cx', 'cy']].iloc[0].values.astype(float)
                p2 = self.ball_detections_df[self.ball_detections_df['frame'] == self.IMPACT_FRAME][['cx', 'cy']].iloc[0].values #df_segment[['cx', 'cy']].iloc[-1].values.astype(float)

                # 3. Line vector (direction of the straight path)
                line_vec = p2 - p1
                line_len = np.linalg.norm(line_vec)

                # 4. Calculate signed perpendicular distance for every point
                # Positive = point is to the left/above the line, Negative = right/below
                cx = df_segment['cx'].values
                cy = df_segment['cy'].values

                cross_product = (cx - p1[0]) * line_vec[1] - (cy - p1[1]) * line_vec[0]
                if line_len == 0:
                    signed_distances = np.zeros_like(cross_product)
                else:
                    signed_distances = cross_product / line_len

                # 5. Calculate Mean Error
                mean_error = np.mean(signed_distances)
                if not self.seaming:
                    mean_error = -mean_error  # Invert for left-handed batsman
                # 6. Evaluate the shape based on the sign of the Mean Error
                if np.abs(mean_error) < 1:  # Threshold close to 0
                    shape = "Straight Line"
                elif mean_error > 0:
                    shape = "Convex (Curving Upward/Left)"
                else:
                    shape = "Concave (Curving Downward/Right)"

                print(f"Mean Error: {mean_error:.4f}, Shape: {shape}")

                negative_idx = df_segment.index[signed_distances <= 0]

                self.ball_detections_df = self.ball_detections_df.drop(index=negative_idx)
                print(f"Removed {(negative_idx)} points that were on the 'wrong' side of the line based on Mean Error.")

            if shape and shape == "Concave (Curving Downward/Right)" or shape == "Straight Line" or not righty:
                self.smoothing_linear()
            #####################################################################################





            ############## Ball Length ########################################################
            self.frames_to_wicket = None
            if self.PITCH_FRAME is not None and self.IMPACT_FRAME is not None and self.IMPACT_FRAME > self.PITCH_FRAME:
                print("#" * 50)
                self.ball_length, self.ball_pitching_length = ball_length(self)
                print(f"Ball Length (metres): {self.ball_length:.2f}")
                print(f"Ball Pitching Length Category: {self.ball_pitching_length}")
                first_detection_frame = self.ball_detections_df['frame'].min()
                last_detection_frame = self.PITCH_FRAME#self.ball_detections_df['frame'].max()
                print(f"Ball detected from frame {first_detection_frame} to {last_detection_frame}")
                self.ball_speed = (20.12 - self.ball_length - 1.22) * 3.6/((last_detection_frame - first_detection_frame) / 50)  # Assuming 30 FPS, convert to m/s
                print(f"Estimated Ball Speed: {self.ball_speed:.2f} kmph")

                self.frames_to_wicket = math.ceil(self.ball_length * (last_detection_frame - first_detection_frame) / (20.12 - self.ball_length - 1.22)) + 1
                print(f"Estimated frames from Impact to Wicket: {self.frames_to_wicket:.2f} frames")
                print("#" * 50)
            ####################################################################################
                self.stump_size = get_stump_size(self)
                print(f"Stump Size: {self.stump_size}")
                self.stump_height = get_stump_height(self)
                print(f"Stump Height: {self.stump_height}")
                self.stump_height = get_stump_height(self)
                print(f"Stump Height: {self.stump_height}")

            # --------------------------------------------------------
                # Save this delivery for future pitch maps
            # --------------------------------------------------------
                # self.delivery_history.add_delivery(

                #     pitch_point=self.PITCH_POINT,

                #     ball_line_point=self.BALL_LINE_POINT,

                #     pitch_length=self.ball_length,

                #     pitch_zone=self.ball_pitching_length,

                #     stump_image=self.stump_img_path,

                #     batting_stump=self.stump_size["batting_stump"],

                #     bowling_stump=self.stump_size["bowling_stump"],

                #     ball_line=self.stump_size["ball_line"],

                #     speed=self.ball_speed,

                #     pitch_frame=self.PITCH_FRAME,

                #     impact_frame=self.IMPACT_FRAME
                # )


            ################## Trajectory Extension ########################################################
            def predict_ca_next_points(frames_df, future_frames, max_extension):

                train_f = frames_df["frame"].values.astype(float)
                train_x = frames_df["cx"].values.astype(float)
                train_y = frames_df["cy"].values.astype(float)

                if max_extension < 3:#len(train_f) < 3:
                    print(f"📈 Using LINEAR extension ({len(train_f)} points)")
                    px = np.polyfit(train_f, train_x, 1)
                    py = np.polyfit(train_f, train_y, 1)
                else:
                    print(f"📈 Using QUADRATIC extension ({len(train_f)} points)")
                    px = np.polyfit(train_f, train_x, 2)
                    py = np.polyfit(train_f, train_y, 2)

                pred_x = np.polyval(px, future_frames)
                pred_y = np.polyval(py, future_frames)

                return pred_x, pred_y
            # def predict_ca_next_points(frames_df, future_frames):
            #     """
            #     Quadratic trajectory extrapolation.

            #     Returns predicted cx, cy for future_frames.
            #     """

            #     train_f = frames_df["frame"].values.astype(float)
            #     train_x = frames_df["cx"].values.astype(float)
            #     train_y = frames_df["cy"].values.astype(float)

            #     deg_x = min(2, len(train_f) - 1)
            #     deg_y = min(2, len(train_f) - 1)

            #     px = np.polyfit(train_f, train_x, deg_x)
            #     py = np.polyfit(train_f, train_y, deg_y)

            #     pred_x = np.polyval(px, future_frames)
            #     pred_y = np.polyval(py, future_frames)

            #     return pred_x, pred_y

            if hasattr(self, "ball_detections_df") and not self.ball_detections_df.empty:
                df_export = self.ball_detections_df[['frame', 'cx', 'cy']].copy()
                df_export['predicted'] = 0
                
                # Get frame boundaries
                pitch_frame = int(getattr(self, "PITCH_FRAME", None) or 0)
                impact_frame = int(getattr(self, "IMPACT_FRAME", None) or 0)
                
                # Mark post-impact as predicted
                if impact_frame:
                    df_export.loc[df_export["frame"] > impact_frame, "predicted"] = 1
                
                # Determine extension base (PITCH_FRAME range or full trajectory)
                if pitch_frame and pitch_frame != impact_frame:
                    candidate_frames = df_export[df_export["frame"] >= pitch_frame]
                else:
                    candidate_frames = df_export.copy()
                
                if candidate_frames.empty:
                    self.FINAL_TRAJECTORY_POINTS = df_export
                    return

                # --- FIXED STUMP BOUNDING BOX ---
                avg_y = [((box[1] + box[3]) / 2) for box in self.DETECTED_BOXES]
                sort_idx = np.argsort(avg_y)
                batting_stump = self.DETECTED_BOXES[sort_idx[0]]
                
                stump_x1, stump_y1, stump_x2, stump_y2 = batting_stump
                stump_center_x = (stump_x1 + stump_x2) / 2
                stump_width = stump_x2 - stump_x1
                stump_height = stump_y2 - stump_y1
                box_width = 1.5 * stump_width
                box_height = 1.5 * stump_height
                
                stump_top = min(stump_y1, stump_y2)
                stump_bottom = max(stump_y1, stump_y2)
                box_left = stump_center_x - (box_width / 2)
                box_right = stump_center_x + (box_width / 2)
                box_top = stump_top - (box_height / 2)
                box_bottom = stump_bottom + (box_height / 2)
                
                print(f"🛡️ Stump box: x=[{box_left:.1f}, {box_right:.1f}], y=[{box_top:.1f}, {box_bottom:.1f}]")
                
                # =====================================================
                # QUADRATIC TRAJECTORY EXTENSION (CA MODEL)
                # =====================================================

                current_frame = int(candidate_frames.iloc[-1]["frame"])
                if self.frames_to_wicket:
                    max_extension = (
                        int(self.frames_to_wicket - (self.IMPACT_FRAME - self.PITCH_FRAME))
                        if self.PITCH_FRAME
                        else 2
                    )
                else:
                    max_extension = 2  # Default to 2 frames if no estimate
                future_frames = np.arange(
                    current_frame + 1,
                    current_frame + max_extension + 1
                )

                pred_x, pred_y = predict_ca_next_points(
                    candidate_frames,
                    future_frames,
                    max_extension
                )

                extended_count = 0

                for next_frame, next_cx, next_cy in zip(
                    future_frames,
                    pred_x,
                    pred_y
                ):

                    print(
                        f"📈 CA prediction frame {next_frame}: "
                        f"({next_cx:.1f}, {next_cy:.1f})"
                    )

                    # stop when trajectory leaves stump region
                    if not (
                        box_left <= next_cx <= box_right
                        and
                        box_top <= next_cy <= box_bottom
                    ):
                        print(
                            f"🛑 Stopped at frame {next_frame}: "
                            f"OUTSIDE ({next_cx:.1f}, {next_cy:.1f})"
                        )
                        break

                    new_row = pd.DataFrame({
                        "frame": [int(next_frame)],
                        "cx": [float(next_cx)],
                        "cy": [float(next_cy)],
                        "predicted": [1]
                    })

                    df_export = pd.concat(
                        [df_export, new_row],
                        ignore_index=True
                    )

                    extended_count += 1

                print(
                    f"✅ Extended {extended_count} points "
                    f"using quadratic trajectory model"
                )

                # # --- ROBUST VELOCITY FROM TRAJECTORY HISTORY ---
                # current_cx = float(candidate_frames.iloc[-1]['cx'])
                # current_cy = float(candidate_frames.iloc[-1]['cy'])
                # current_frame = int(candidate_frames.iloc[-1]['frame'])
                
                # # 🚀 CRITICAL FIX: Use last 5+ points for robust velocity (not just last 2)
                # def get_robust_velocity(frames_df, lookback=5):
                #     """Get velocity from multiple recent points, ignoring zero-motion"""
                #     recent = frames_df.tail(lookback).dropna(subset=['cx', 'cy'])
                #     if len(recent) < 2:
                #         return 0.0, 0.0
                    
                #     # Calculate all frame-pair velocities
                #     velocities_x = []
                #     velocities_y = []
                #     for i in range(1, len(recent)):
                #         dx = recent['cx'].iloc[i] - recent['cx'].iloc[i-1]
                #         dy = recent['cy'].iloc[i] - recent['cy'].iloc[i-1]
                #         dt = recent['frame'].iloc[i] - recent['frame'].iloc[i-1]
                #         if dt > 0:  # Valid frame gap
                #             velocities_x.append(dx / dt)
                #             velocities_y.append(dy / dt)
                #     # print("Recent velocities (raw):", list(zip(velocities_x, velocities_y)))
                #     # Filter out zero velocities and take median (most robust)
                #     if velocities_x:
                #         vx = np.median([v for v in velocities_x if abs(v) > 0.1])  # Ignore near-zero
                #         vy = np.median([v for v in velocities_y if abs(v) > 0.1])
                #         def smooth_clip(v, min_mag):
                #             if abs(v) < min_mag:
                #                 return v *  10  # quadratic shrink toward 0
                #             return v

                #         vx = smooth_clip(vx, 1.0)
                #         vy = smooth_clip(vy, 3.0)
                #         # 🔴 Handle NaN case
                #         if np.isnan(vx):
                #             vx = velocities_x[-1] if velocities_x else 0.0  # Fallback to last valid or zero
                #         if np.isnan(vy):
                #             vy = velocities_y[-1] if velocities_y else 0.0  # Fallback to last valid or zero
                #     else:
                #         vx, vy = 0.0, 0.0
                        
                #     return vx, vy
                # def get_robust_velocity_full_toss(frames_df, lookback=5):
                #     print("Using full toss velocities")
                #     vx, vy = get_robust_velocity(frames_df, lookback)  # Get normal velocity
                #     def smooth_clip(v, min_mag):
                #         if abs(v) < min_mag:
                #             return v *  10  # quadratic shrink toward 0
                #         return v
                #     vx = smooth_clip(vx, 1.0)
                #     vy = smooth_clip(vy, 3.0)
                #     return vx, -abs(vy)  # REVERSE Y DIRECTION (ball heading UP toward stumps)
                    
                # if not pitch_frame or self.FULL_TOSS_FLAG or pitch_frame == impact_frame:  # Full toss detected (PITCH_FRAME was None)
                #     print("🎾 FULL TOSS: Reversing Y velocity for stump prediction")
                #     velocity_func = get_robust_velocity_full_toss
                # else:
                #     velocity_func = get_robust_velocity
                # extended_count = 0
                # # for i in range(2):
                # for i in range(int(self.frames_to_wicket) if self.PITCH_FRAME else 2):
                #     next_frame = current_frame + 1
                    
                #     # 🔥 USE FULL TRAJECTORY HISTORY for velocity
                #     # dx_per_frame, dy_per_frame = get_robust_velocity(df_export)
                #     dx_per_frame, dy_per_frame = velocity_func(candidate_frames)
                #     print(f"📊 Robust vel (lookback=5): vx={dx_per_frame:.2f}, vy={dy_per_frame:.2f}")
                    
                #     # Predict next position
                #     next_cx = current_cx + dx_per_frame
                #     next_cy = current_cy + dy_per_frame
                    
                #     # CHECK STUMP BOX
                #     if (box_left <= next_cx <= box_right) and (box_top <= next_cy <= box_bottom):
                #         new_row = pd.DataFrame({
                #             'frame': [next_frame], 'cx': [next_cx], 'cy': [next_cy], 'predicted': [1]
                #         })
                #         df_export = pd.concat([df_export, new_row], ignore_index=True)
                #         extended_count += 1
                #         print(f"📈 Frame {next_frame}: ({next_cx:.1f}, {next_cy:.1f})")
                        
                #         current_cx, current_cy, current_frame = next_cx, next_cy, next_frame
                #     else:
                #         print(f"🛑 Stopped at frame {next_frame}: OUTSIDE ({next_cx:.1f}, {next_cy:.1f})")
                #         break
                
                # print(f"✅ Extended {extended_count} points within stump box")
                
                df_export.dropna(subset=["cx", "cy"], inplace=True)
                self.FINAL_TRAJECTORY_POINTS = df_export

                ####### Removing extra extension points
                df = self.FINAL_TRAJECTORY_POINTS

                # rows with predicted == 1 → keep all
                pred_1_kept = df[df["predicted"] == 1]
                
                # rows with predicted == 0 → keep all
                pred_0_kept = df[df["predicted"] == 0]
                
                # combine and restore original order
                self.FINAL_TRAJECTORY_POINTS = (
                    pd.concat([pred_0_kept, pred_1_kept])
                      .sort_index()
                      .reset_index(drop=True)
                )


                print(self.FINAL_TRAJECTORY_POINTS)

            else:
                print("⚠️ No ball detections found — CSV not created.")
            
            #### Draw Results Hitting Stumps  ####
            self.HITTING_STUMPS = self.FINAL_TRAJECTORY_POINTS.iloc[-1]["cx"],self.FINAL_TRAJECTORY_POINTS.iloc[-1]["cy"]
            print("Hitting Stumps: ", self.HITTING_STUMPS)

            ###########################
            # <<< for Database Storage >>>
            save_delivery_from_lbw(
                self,
                user="anuj",
                match="India vs Australia",
                over=0,
                ball=1
            )

            self.draw_result_hitting(righty)

            
            # self.FINAL_TRAJECTORY_POINTS = apply_pinch_smoothing(self.FINAL_TRAJECTORY_POINTS)
            self.smoothing(2)
            self.find_tangent_and_fit_line()
            # # print("Smoothed FINAL_TRAJECTORY_POINTS:")
            # # print(self.FINAL_TRAJECTORY_POINTS)
            # # self.smoothing_after()
            print("Smoothed FINAL_TRAJECTORY_POINTS:")
            print(self.FINAL_TRAJECTORY_POINTS)

            


            ## Return Values ##
            # return self.masked_video, self.stump_img_path, self.percentageDetections, (
            return self.masked_video, self.two_boxes_image, self.percentageDetections,self.annotated_image, (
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
    


