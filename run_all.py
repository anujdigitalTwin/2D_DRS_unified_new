import os
import re
import sys
import datetime
from contextlib import redirect_stdout, redirect_stderr
from utils.runDRSPipeline import run_drs_pipeline


# -------- Configuration --------
INPUT_DIR = "input"
OUTPUT_BASE_DIR = "output"
# --------------------------------


def get_pairs(input_dir):
    """Return list of (video_path, image_path, id_number) for valid pairs."""
    input_dir = os.path.abspath(input_dir)
    videos = {}
    images = {}

    for f in os.listdir(input_dir):
        path = os.path.join(input_dir, f)
        match = re.match(r"(\d{1,3})\.(mp4|jpg)$", f, re.IGNORECASE)
        if not match:
            continue
        num, ext = match.groups()
        if ext.lower() == "mp4":
            videos[num] = path
        elif ext.lower() == "jpg":
            images[num] = path

    pairs = []
    for num in sorted(videos.keys(), key=lambda x: int(x)):
        if num in images:
            pairs.append((os.path.abspath(videos[num]), os.path.abspath(images[num]), num))
        else:
            print(f"[skip] Missing .jpg for video {num}")

    return pairs


def process_pair(video_path, image_path, num, output_dir):
    """Run DRS pipeline for a single (video, image) pair with UTF-8 log redirection."""
    pair_output_dir = os.path.join(output_dir, f"case_{num}")
    os.makedirs(pair_output_dir, exist_ok=True)
    log_file_path = os.path.join(pair_output_dir, f"case_{num}.log")

    try:
        with open(log_file_path, "w", buffering=1, encoding="utf-8") as log_file, \
             redirect_stdout(log_file), redirect_stderr(log_file):

            print(f"[start] case {num}")
            print(f"Video: {video_path}")
            print(f"Image: {image_path}\n")

            if not os.path.exists(video_path):
                print(f"[error] Video not found: {video_path}")
                return None
            if not os.path.exists(image_path):
                print(f"[error] Image not found: {image_path}")
                return None

            output_video_path = run_drs_pipeline(
                input_video_path=video_path,
                stump_img_path=image_path,
                batsman_side=True,
                umpiresCall=0,
                reviewer=1
            )

            if output_video_path and os.path.exists(output_video_path):
                new_output_path = os.path.join(pair_output_dir, os.path.basename(output_video_path))
                os.replace(output_video_path, new_output_path)
                print(f"[done] Output video saved to: {new_output_path}")
                return new_output_path
            else:
                print(f"[warn] Output not found or empty for case {num}")
                return None

    except Exception as e:
        # Ensure even the error append is UTF-8 encoded
        with open(log_file_path, "a", encoding="utf-8") as log_file:
            log_file.write(f"\n[error] case {num} failed: {str(e)}\n")
        return None



def main():
    pairs = get_pairs(INPUT_DIR)
    if not pairs:
        print("No valid (mp4, jpg) pairs found.")
        return

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.abspath(os.path.join(OUTPUT_BASE_DIR, f"test_run_{timestamp}"))
    os.makedirs(output_dir, exist_ok=True)

    print(f"Found {len(pairs)} valid pairs.")
    print(f"Results will be saved to: {output_dir}")
    print("Running sequentially...\n")

    for video_path, image_path, num in pairs:
        print("################################################################")
        print(f"→ Running case {num} ...")
        print("################################################################")
        process_pair(video_path, image_path, num, output_dir)

    print(f"\n✅ All pipelines completed.\nOutputs saved in: {output_dir}")


if __name__ == "__main__":
    main()
