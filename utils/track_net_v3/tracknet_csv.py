import os
import pandas as pd


def load_tracknet_v3_csv(csv_path: str, total_frames: int):
    """
    Loads TrackNet V3 CSV output and returns:
        - ball_detections_df  (DataFrame with frame, cx, cy, method)
        - positions_per_frame (list of length total_frames)
        - original_frames     (sorted frame numbers)
    Nothing inside LBWDetection is modified.
    """

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"TrackNet CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # ---- Normalize frame column ----
    for col in ["Frame", "frame"]:
        if col in df.columns:
            df = df.rename(columns={col: "frame"})
            break
    else:
        raise ValueError("CSV must contain 'Frame' or 'frame' column")

    # ---- Normalize X/Y ----
    if "X" in df.columns: df = df.rename(columns={"X": "cx"})
    if "x" in df.columns: df = df.rename(columns={"x": "cx"})
    if "Y" in df.columns: df = df.rename(columns={"Y": "cy"})
    if "y" in df.columns: df = df.rename(columns={"y": "cy"})

    # ---- Visibility ----
    if "Visibility" in df.columns:
        df = df.rename(columns={"Visibility": "visibility"})
    elif "vis" in df.columns:
        df = df.rename(columns={"vis": "visibility"})
    else:
        df["visibility"] = (~(df["cx"].isna() | df["cy"].isna())).astype(int)

    # ---- Convert frames to 1-based ----
    if df["frame"].min() == 0:
        df["frame"] = df["frame"] + 1

    df["frame"] = df["frame"].astype(int)
    df["cx"] = pd.to_numeric(df["cx"], errors="coerce")
    df["cy"] = pd.to_numeric(df["cy"], errors="coerce")

    df = df.dropna(subset=["frame"])

    # Pipeline requires method="YOLO"
    df["method"] = "YOLO"

    # ---- Build return values ----
    positions_per_frame = [None] * total_frames

    for _, row in df.iterrows():
        idx = row["frame"] - 1
        if 0 <= idx < total_frames:
            positions_per_frame[idx] = [(int(row["cx"]), int(row["cy"]))]

    original_frames = sorted(df["frame"].unique().tolist())

    detections_df = df[["frame", "cx", "cy", "method"]].copy()

    return detections_df, positions_per_frame, original_frames
