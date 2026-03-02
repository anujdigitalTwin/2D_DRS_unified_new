import os
import cv2
from datetime import datetime


def trim_video_from_frame(
    input_video_path: str,
    start_frame: int,
    output_dir: str = None
) -> str:
    """
    Trim a video from a given frame number to the last frame.

    Args:
        input_video_path (str): Path to original video
        start_frame (int): Frame number to start trimming from
        output_dir (str, optional): Directory to save trimmed video.
                                    If None, saves in same directory as input.

    Returns:
        str: Path to the trimmed video file

    Raises:
        FileNotFoundError: If input video does not exist
        ValueError: If start_frame is invalid
        RuntimeError: If video processing fails
    """

    if not os.path.isfile(input_video_path):
        raise FileNotFoundError(f"Video not found: {input_video_path}")

    cap = cv2.VideoCapture(input_video_path)

    if not cap.isOpened():
        raise RuntimeError("Could not open video file.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if start_frame < 0 or start_frame >= total_frames:
        cap.release()
        raise ValueError(
            f"start_frame must be between 0 and {total_frames - 1}"
        )

    # Set output directory
    if output_dir is None:
        output_dir = os.path.dirname(input_video_path)

    os.makedirs(output_dir, exist_ok=True)

    # Create output file name
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    output_filename = f"trimmed_from_{start_frame}_{timestamp}.mp4"
    output_path = os.path.join(output_dir, output_filename)

    # Define video writer (MP4)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Jump to starting frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    current_frame = start_frame + 1

    while current_frame < total_frames:
        ret, frame = cap.read()
        if not ret:
            break

        out.write(frame)
        current_frame += 1

    cap.release()
    out.release()

    if not os.path.isfile(output_path):
        raise RuntimeError("Failed to create trimmed video.")

    return output_path
