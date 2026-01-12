import os
import subprocess
import sys

# ---------------- CONFIG ----------------
BASE_DIR = "/home/ubuntu/test_videos_data_inference/twenty_sec_clip"

INPUT_DIR = os.path.join(
    BASE_DIR,
    "deliveries_rtdetr"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "deliveries_rtdetr",
    "rt_detr_clips"
)

VALIDATOR_SCRIPT = os.path.join(
    BASE_DIR,
    "rtdetr_ball_release_validator.py"
)

PYTHON = sys.executable  # ensures correct venv
# ----------------------------------------


# ---------- SAFETY CHECKS ----------
if not os.path.isfile(VALIDATOR_SCRIPT):
    raise FileNotFoundError(f"Validator not found: {VALIDATOR_SCRIPT}")

if not os.path.isdir(INPUT_DIR):
    raise FileNotFoundError(f"Input directory not found: {INPUT_DIR}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
# -----------------------------------


# ---------- COLLECT INPUT VIDEOS ----------
videos = sorted([
    f for f in os.listdir(INPUT_DIR)
    if f.lower().endswith(".mp4")
])

if not videos:
    print("[ERROR] No .mp4 files found in input_dir")
    sys.exit(1)

print(f"[INFO] Found {len(videos)} input videos")
# -----------------------------------------


# ---------- PROCESS LOOP ----------
for vid in videos:
    input_video_path = os.path.join(INPUT_DIR, vid)

    print(f"\n[RT-DETR] Processing {vid}")

    cmd = [
        PYTHON,
        VALIDATOR_SCRIPT,
        "--video", input_video_path,
        "--output_dir", OUTPUT_DIR
    ]

    try:
        subprocess.run(cmd, check=True)
        print(f"[SUCCESS] {vid}")
    except subprocess.CalledProcessError as e:
        print(f"[FAILED] {vid}")
        print(e)
# ----------------------------------


print("\n[DONE] All RT-DETR videos processed")
