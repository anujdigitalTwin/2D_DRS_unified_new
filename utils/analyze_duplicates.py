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


def extract_filter_and_encode(video_path, output_video):
    """
    Read frames from video in memory, compare with rms_diff, and pipe
    non-duplicate frames directly into ffmpeg (libx264) via stdin.
    No intermediate frames folder needed at all.

    Returns:
        (total_frames, kept_frames)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1 or fps > 240:
        fps = 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cmd = [
        FFMPEG,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "bgr24",
        "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        output_video,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    total = 0
    kept = 0
    prev = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            total += 1

            curr = pil_gray_from_array(frame)

            if prev is None or rms_diff(prev, curr) > THRESHOLD:
                proc.stdin.write(frame.tobytes())
                kept += 1
                prev = curr
    finally:
        cap.release()
        proc.stdin.close()
        proc.wait()

    if proc.returncode != 0:
        raise RuntimeError("FFmpeg encoding failed during deduplication")

    return total, kept


def remove_duplicate_frames(video_path):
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
    output_video = os.path.join(base_dir, f"{name}_dedup.mp4")

    # Single pass: read, compare, encode — no intermediate folder
    total_og_frames, total_dedup_frames = extract_filter_and_encode(video_path, output_video)

    print(f"Original frames: {total_og_frames}, Deduplicated frames: {total_dedup_frames}, Percentage of useful frames: {100 * (total_dedup_frames) / total_og_frames:.2f}%")

    return output_video