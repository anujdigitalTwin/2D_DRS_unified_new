import os
import csv
import cv2
import torch
import torch.multiprocessing as mp
from tqdm import tqdm

# ---------------- CONFIG ----------------
INPUT_FOLDER = "./10apr_raw_drs"
OUTPUT_CSV = "duplicate_report.csv"
THRESHOLD = 0.999  # stricter since no resize
# ----------------------------------------


def cosine_similarity(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=1)


def process_video_on_gpu(video_path, gpu_id, return_dict, idx):
    device = torch.device(f"cuda:{gpu_id}")
    cap = cv2.VideoCapture(video_path)

    prev_frame = None
    duplicate_count = 0
    total_pairs = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_tensor = torch.from_numpy(frame).float().to(device) / 255.0
        frame_tensor = frame_tensor.permute(2, 0, 1).reshape(1, -1)

        if prev_frame is not None:
            sim = cosine_similarity(prev_frame, frame_tensor)
            if sim.item() > THRESHOLD:
                duplicate_count += 1
            total_pairs += 1

        prev_frame = frame_tensor

    cap.release()

    percent = (duplicate_count / total_pairs * 100) if total_pairs > 0 else 0.0
    return_dict[idx] = percent


def worker(gpu_id, video_list, return_dict, start_idx):
    for i, video_path in enumerate(video_list):
        idx = start_idx + i
        try:
            process_video_on_gpu(video_path, gpu_id, return_dict, idx)
        except Exception as e:
            print(f"Error on {video_path}: {e}")
            return_dict[idx] = -1


def split_list(lst, n):
    k, m = divmod(len(lst), n)
    return [lst[i*k + min(i, m):(i+1)*k + min(i+1, m)] for i in range(n)]


def main():
    mp.set_start_method("spawn", force=True)

    video_files = [os.path.join(INPUT_FOLDER, f) for f in os.listdir(INPUT_FOLDER) if f.endswith(".mp4")]

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        raise RuntimeError("No GPUs found")

    print(f"Using {num_gpus} GPUs")

    split_videos = split_list(video_files, num_gpus)

    manager = mp.Manager()
    return_dict = manager.dict()

    processes = []
    start_idx = 0

    for gpu_id in range(num_gpus):
        vids = split_videos[gpu_id]
        p = mp.Process(target=worker, args=(gpu_id, vids, return_dict, start_idx))
        p.start()
        processes.append(p)
        start_idx += len(vids)

    for p in processes:
        p.join()

    # Write CSV
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "duplicate_frame_percent"])

        for idx, video_path in enumerate(video_files):
            filename = os.path.basename(video_path)
            percent = return_dict.get(idx, -1)
            writer.writerow([filename, percent])

    print(f"Saved results to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
