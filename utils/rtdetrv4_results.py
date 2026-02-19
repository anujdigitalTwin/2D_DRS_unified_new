import os
import subprocess
import glob
import json
import csv
import shutil

RTDETR_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "external",
    "RT-DETRv4"
)

TORCH_INF = os.path.join(RTDETR_ROOT, "tools/inference/torch_inf.py")

CONFIG = os.path.join(
    RTDETR_ROOT,
    "configs/rtv4/rtv4_hgnetv2_s_coco.yml"
)

WEIGHTS = os.path.join(
    RTDETR_ROOT,
    "/home/ubuntu/2D-DRS-Unified/2D_DRS_unified-main_server/utils/external/RT-DETRv4/tools/best_stg.pth"
)

DEVICE = "cuda"

INPUT_DIR = "/home/ubuntu/test_videos_data_inference/twenty_sec_clip/new_clips_p2_input/"
OUTPUT_DIR = "/home/ubuntu/test_videos_data_inference/twenty_sec_clip/new_clips_p2_intermediate"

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

def run_rtdetr_on_video(video_path, output_dir):
    print(f"[RT-DETR] Running inference on: {video_path}")
    print(f"[RT-DETR] Output dir: {output_dir}")

    os.makedirs(output_dir, exist_ok=True)

    run_rtdetr(video_path)
    json_to_csv(video_path)

    stem = os.path.splitext(os.path.basename(video_path))[0]

    csv_path = os.path.join(output_dir, f"{stem}_rtdetr.csv")
    vis_path = os.path.join(output_dir, f"{stem}_rtdetr_vis.mp4")

    print("[RT-DETR] Expected outputs:")
    print("  CSV:", csv_path)
    print("  VIS:", vis_path)

    print("[RT-DETR] Files in output dir:")
    for f in sorted(os.listdir(output_dir)):
        print("   -", f)

    return csv_path, vis_path

if __name__ == "__main__":
    videos = sorted(glob.glob(os.path.join(INPUT_DIR, "*.mp4")))
    print(videos)
    for v in videos:
        print(v)
        print(f"\n[RT-DETR] Processing {os.path.basename(v)}")
        run_rtdetr(v)
        json_to_csv(v)

    print("\n✅ RT-DETRv4 inference + CSV generation complete")
