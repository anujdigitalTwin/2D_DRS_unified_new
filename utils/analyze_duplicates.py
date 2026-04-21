import os
import math
import shutil
import subprocess
import cv2
from PIL import Image, ImageChops

FFMPEG = "ffmpeg"
THRESHOLD = 1.0


def rms_diff(img_a, img_b):
    diff = ImageChops.difference(img_a, img_b)
    pixels = list(diff.getdata())
    return math.sqrt(sum(p * p for p in pixels) / len(pixels))


def load_gray(path):
    with Image.open(path) as img:
        return img.convert("L").resize((128, 72), Image.LANCZOS)


def get_video_fps(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Failed to open video for FPS extraction")

    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    # fallback if FPS is weird (happens sometimes)
    if fps <= 1 or fps > 240:
        fps = 30

    return fps


def extract_frames(video_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    output_pattern = os.path.join(output_dir, "frame_%04d.png")

    cmd = [
        FFMPEG,
        "-i", video_path,
        "-q:v", "2",
        output_pattern,
        "-y"
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        err = result.stderr.strip().splitlines()
        raise RuntimeError(err[-1] if err else "FFmpeg extract error")


def filter_duplicates(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    frames = sorted(
        f for f in os.listdir(input_folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
    )

    if not frames:
        return 0, 0

    kept = 0
    duplicates = 0

    prev = load_gray(os.path.join(input_folder, frames[0]))

    shutil.copy(
        os.path.join(input_folder, frames[0]),
        os.path.join(output_folder, f"frame_{kept:04d}.png"),
    )
    kept += 1

    for f in frames[1:]:
        curr = load_gray(os.path.join(input_folder, f))

        if rms_diff(prev, curr) <= THRESHOLD:
            duplicates += 1
        else:
            shutil.copy(
                os.path.join(input_folder, f),
                os.path.join(output_folder, f"frame_{kept:04d}.png"),
            )
            kept += 1
            prev = curr

    return kept, duplicates


def rebuild_video(frames_folder, output_video):#, fps):
    input_pattern = os.path.join(frames_folder, "frame_%04d.png")

    cmd = [
        FFMPEG,
        #"-framerate", str(fps),
        "-i", input_pattern,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        output_video,
        "-y",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        err = result.stderr.strip().splitlines()
        raise RuntimeError(err[-1] if err else "FFmpeg rebuild error")


def pil_gray_from_array(frame_bgr):
    """Convert an OpenCV BGR frame to the same PIL grayscale thumbnail used by load_gray."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    return img.convert("L").resize((128, 72), Image.LANCZOS)


def extract_and_filter_frames(video_path, dedup_dir):
    """
    Read frames directly from video in memory via OpenCV.
    Uses the same rms_diff + grayscale-thumbnail comparison as filter_duplicates,
    but skips writing all frames to disk first — only kept frames are written.

    Returns:
        (total_frames, kept_frames)
    """
    os.makedirs(dedup_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    total = 0
    kept = 0
    prev = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        total += 1

        curr = pil_gray_from_array(frame)

        if prev is None or rms_diff(prev, curr) > THRESHOLD:
            out_path = os.path.join(dedup_dir, f"frame_{kept:04d}.png")
            cv2.imwrite(out_path, frame)
            kept += 1
            prev = curr

    cap.release()
    return total, kept


def remove_duplicate_frames(video_path, cleanup=True):
    """
    Args:
        video_path (str): input video path
        cleanup (bool): remove intermediate folders

    Returns:
        str: output video path
    """

    if not os.path.isfile(video_path):
        raise ValueError(f"Invalid video path: {video_path}")

    base_dir = os.path.dirname(video_path)
    name = os.path.splitext(os.path.basename(video_path))[0]
    dedup_dir = os.path.join(base_dir, f"{name}_dedup_frames")
    output_video = os.path.join(base_dir, f"{name}_dedup.mp4")

    # Step 1+2 combined: read frames in memory, write only kept frames to dedup_dir
    total_og_frames, _ = extract_and_filter_frames(video_path, dedup_dir)

    # Step 3: rebuild video
    rebuild_video(dedup_dir, output_video)

    total_dedup_frames = int(cv2.VideoCapture(output_video).get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Original frames: {total_og_frames}, Deduplicated frames: {total_dedup_frames}, Percentage of useful frames: {100 * (total_dedup_frames) / total_og_frames:.2f}%")

    # Step 4: cleanup
    if cleanup:
        shutil.rmtree(dedup_dir, ignore_errors=True)

    return output_video