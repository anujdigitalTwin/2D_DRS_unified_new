import os
import subprocess
import glob
import json
import csv
import shutil

RTDETR_ROOT = "/home/ubuntu/rt-detrv4/RT-DETRv4"
TORCH_INF = os.path.join(RTDETR_ROOT, "tools/inference/torch_inf.py")

CONFIG = os.path.join(
    RTDETR_ROOT,
    "configs/rtv4/rtv4_hgnetv2_s_coco.yml"
)

WEIGHTS = os.path.join(
    RTDETR_ROOT,
    "tools/best_stg.pth"
)

DEVICE = "cuda"

INPUT_DIR = "/home/ubuntu/test_videos_data_inference/twenty_sec_clip"
OUTPUT_DIR = "/home/ubuntu/test_videos_data_inference/twenty_sec_clip/deliveries_rtdetr"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def run_rtdetr(video_path):
    cmd = [
        "python", TORCH_INF,
        "-c", CONFIG,
        "-r", WEIGHTS,
        "-i", video_path,
        "-d", DEVICE,
        "--save-json"
    ]
    subprocess.run(cmd, cwd=RTDETR_ROOT, check=True)


def json_to_csv(video_path):
    stem = os.path.splitext(os.path.basename(video_path))[0]

    json_path = os.path.join(RTDETR_ROOT, "torch_results.json")
    csv_path = os.path.join(OUTPUT_DIR, f"{stem}_rtdetr.csv")

    with open(json_path) as f:
        data = json.load(f)

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Frame", "Detected", "CX", "CY"])
        for r in data:
            writer.writerow([r["frame"], r["detected"], r["cx"], r["cy"]])

    # move annotated video
    if os.path.exists(os.path.join(RTDETR_ROOT, "torch_results.mp4")):
        shutil.move(
            os.path.join(RTDETR_ROOT, "torch_results.mp4"),
            os.path.join(OUTPUT_DIR, f"{stem}_rtdetr_vis.mp4")
        )


if __name__ == "__main__":
    videos = sorted(glob.glob(os.path.join(INPUT_DIR, "*.mp4")))

    for v in videos:
        print(f"\n[RT-DETR] Processing {os.path.basename(v)}")
        run_rtdetr(v)
        json_to_csv(v)

    print("\n✅ RT-DETRv4 inference + CSV generation complete")
