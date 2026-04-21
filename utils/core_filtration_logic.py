import json
from pathlib import Path

import pandas as pd


def load_delivery_metadata(json_path: str | Path) -> dict:
    json_path = Path(json_path)
    with open(json_path, encoding="utf-8") as json_file:
        payload = json.load(json_file)

    pitching_frame = payload.get("pitching_frame")
    impact_frame = payload.get("impact_frame")

    if pitching_frame is None or impact_frame is None:
        raise ValueError(
            f"JSON must contain pitching_frame and impact_frame: {json_path}"
        )

    pitching_frame = int(pitching_frame)
    impact_frame = int(impact_frame)
    if impact_frame < pitching_frame:
        raise ValueError(
            f"impact_frame ({impact_frame}) cannot be smaller than pitching_frame ({pitching_frame})"
        )

    return {
        "video": payload.get("video"),
        "pitching_frame": pitching_frame,
        "impact_frame": impact_frame,
        "impact_type": payload.get("impact_type"),
        "annotations": payload.get("annotations", []),
    }


def get_detection_window(pitching_frame: int, impact_frame: int) -> tuple[int, int]:
    return max(0, int(pitching_frame) - 3), int(impact_frame)


def compute_detection_percentage(
    detected_frames: pd.Series | list[int] | set[int],
    pitching_frame: int,
    impact_frame: int,
) -> dict:
    range_start, range_end = get_detection_window(pitching_frame, impact_frame)
    total_frames = (range_end - range_start) + 1

    if total_frames <= 0:
        raise ValueError(
            f"Invalid frame range computed from pitching_frame={pitching_frame}, impact_frame={impact_frame}"
        )

    frame_series = pd.Series(sorted({int(frame) for frame in detected_frames}), dtype="int64")
    detected_in_range = int(frame_series.between(range_start, range_end).sum()) if not frame_series.empty else 0
    detection_percentage = (detected_in_range / total_frames) * 100.0

    return {
        "range_start": range_start,
        "range_end": range_end,
        "detected_frames_in_range": detected_in_range,
        "total_frames_in_range": total_frames,
        "detection_percentage": round(detection_percentage, 2),
    }


def compute_detection_percentage_from_csv(
    csv_path: str | Path,
    pitching_frame: int,
    impact_frame: int,
    frame_column: str = "frame",
) -> dict:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    if frame_column not in df.columns:
        raise ValueError(f"Column '{frame_column}' not found in CSV: {csv_path}")

    return compute_detection_percentage(
        detected_frames=df[frame_column].dropna().astype(int).tolist(),
        pitching_frame=pitching_frame,
        impact_frame=impact_frame,
    )


def compute_detection_percentage_from_delivery_json(
    json_path: str | Path,
    detected_frames: pd.Series | list[int] | set[int],
) -> dict:
    metadata = load_delivery_metadata(json_path)
    metric = compute_detection_percentage(
        detected_frames=detected_frames,
        pitching_frame=metadata["pitching_frame"],
        impact_frame=metadata["impact_frame"],
    )
    metric["video"] = metadata["video"]
    metric["impact_type"] = metadata["impact_type"]
    return metric
