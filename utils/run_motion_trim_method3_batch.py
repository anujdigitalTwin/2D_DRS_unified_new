"""Batch runner for motion_trim_method_3.py.

Iterates over all folders under --input-root whose names start with --prefix,
enforcing three pre-conditions before running inference:

  1. replay.mp4 must exist in the folder
  2. Duration of replay.mp4 must be > --min-duration seconds (default 18 s)
  3. MD5 checksum of replay.mp4 must not have been seen in a previous run
     (global checksum log: <output-root>/replay_checksums.log)

Collects the first --limit (default 100) folders that pass all filters.
If fewer than --limit eligible folders are found, a warning is written to the
dataset inference log.

Per-folder outputs (inside <output-root>/<folder-name>/):
  • replay_checksum.txt          — MD5 of replay.mp4
  • batch_summary_<folder>.json  — status and result paths

Root outputs (inside <output-root>/):
  • replay_checksums.log         — running registry of seen checksums
  • dataset_inference.log        — overall INFO/WARNING log (also to stdout)
  • batch_summary_method3.json   — full results list
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from typing import Dict, List, Optional, Set

import cv2

# Allow importing sibling module when run as `python utils/run_motion_trim_method3_batch.py`
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motion_trim_method_3 import process_folder  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_PREFIX: str = "2026-03-"
DEFAULT_LIMIT: int = 100
DEFAULT_MIN_DURATION: float = 18.0   # seconds
CHECKSUM_LOG_FILENAME: str = "replay_checksums.log"
DATASET_LOG_FILENAME: str = "dataset_inference.log"
BATCH_SUMMARY_FILENAME: str = "batch_summary_method3.json"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def compute_md5(path: str, chunk_size: int = 8 * 1024 * 1024) -> str:
    md5 = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            md5.update(chunk)
    return md5.hexdigest()


def get_video_duration(path: str) -> float:
    """Return video duration in seconds using OpenCV (no extra dependency)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return 0.0
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if fps <= 0:
        return 0.0
    return frames / fps


def load_known_checksums(log_path: str) -> Set[str]:
    """Read previously recorded MD5 hashes from the checksum log."""
    known: Set[str] = set()
    if not os.path.exists(log_path):
        return known
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                known.add(parts[1])
    return known


def append_checksum_log(log_path: str, folder_name: str, md5: str) -> None:
    """Append folder_name + md5 + timestamp to the global checksum log."""
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"{folder_name}\t{md5}\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\n")


def build_dataset_logger(log_path: str) -> logging.Logger:
    logger = logging.getLogger("dataset_inference_m3")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(sh)

    logger.propagate = False
    return logger


def list_target_folders(input_root: str, prefix: str) -> List[str]:
    folders: List[str] = []
    for name in sorted(os.listdir(input_root)):
        if not name.startswith(prefix):
            continue
        full = os.path.join(input_root, name)
        if os.path.isdir(full):
            folders.append(full)
    return folders


def _stump_image_exists(folder: str) -> bool:
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    for fname in os.listdir(folder):
        base = fname.lower()
        ext = os.path.splitext(base)[1]
        if "stump" in base and ext in image_exts:
            return True
    return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Method-3 batch inference over balltracking folders"
    )
    parser.add_argument(
        "--input-root", required=True,
        help="Root directory containing per-delivery folders (e.g. data/balltracking/)",
    )
    parser.add_argument(
        "--prefix", default=DEFAULT_PREFIX,
        help=f"Folder name prefix to match (default: {DEFAULT_PREFIX!r})",
    )
    parser.add_argument(
        "--output-root", required=True,
        help="Root directory where all outputs are written",
    )
    parser.add_argument(
        "--limit", type=int, default=DEFAULT_LIMIT,
        help=f"Maximum number of folders to process (default: {DEFAULT_LIMIT})",
    )
    parser.add_argument(
        "--min-duration", type=float, default=DEFAULT_MIN_DURATION,
        help=f"Minimum replay.mp4 duration in seconds (default: {DEFAULT_MIN_DURATION})",
    )
    args = parser.parse_args()

    os.makedirs(args.output_root, exist_ok=True)

    checksum_log_path = os.path.join(args.output_root, CHECKSUM_LOG_FILENAME)
    dataset_log_path = os.path.join(args.output_root, DATASET_LOG_FILENAME)
    batch_summary_path = os.path.join(args.output_root, BATCH_SUMMARY_FILENAME)

    log = build_dataset_logger(dataset_log_path)
    log.info(
        "=== Method-3 batch start | prefix=%s | limit=%d | min_duration=%.1fs ===",
        args.prefix, args.limit, args.min_duration,
    )
    log.info("input-root  : %s", args.input_root)
    log.info("output-root : %s", args.output_root)

    known_checksums = load_known_checksums(checksum_log_path)
    log.info("Loaded %d known checksums from %s", len(known_checksums), checksum_log_path)

    all_folders = list_target_folders(args.input_root, args.prefix)
    log.info("Total %s* folders found: %d", args.prefix, len(all_folders))

    results: List[Dict] = []
    processed: int = 0
    failed: int = 0
    skipped_no_replay: int = 0
    skipped_duration: int = 0
    skipped_checksum: int = 0
    skipped_no_stump: int = 0

    for folder in all_folders:
        if processed >= args.limit:
            log.info("Reached processing limit of %d. Stopping.", args.limit)
            break

        folder_name = os.path.basename(folder)
        replay_path = os.path.join(folder, "replay.mp4")

        # ---- Filter 1: replay.mp4 must exist ----
        if not os.path.exists(replay_path):
            log.warning("SKIP | %s | no replay.mp4", folder_name)
            skipped_no_replay += 1
            results.append({"folder": folder_name, "status": "skipped_no_replay"})
            continue

        # ---- Filter 2: duration must exceed threshold ----
        duration = get_video_duration(replay_path)
        if duration <= args.min_duration:
            log.warning(
                "SKIP | %s | duration=%.2fs <= %.1fs",
                folder_name, duration, args.min_duration,
            )
            skipped_duration += 1
            results.append({
                "folder": folder_name,
                "status": "skipped_duration",
                "duration_sec": round(duration, 3),
            })
            continue

        # ---- Filter 3: checksum deduplication ----
        md5 = compute_md5(replay_path)
        if md5 in known_checksums:
            log.warning(
                "SKIP | %s | duplicate checksum %s", folder_name, md5
            )
            skipped_checksum += 1
            results.append({
                "folder": folder_name,
                "status": "skipped_duplicate_checksum",
                "md5": md5,
            })
            continue

        # ---- Filter 4: stump image must exist ----
        if not _stump_image_exists(folder):
            log.warning("SKIP | %s | no stump image", folder_name)
            skipped_no_stump += 1
            results.append({"folder": folder_name, "status": "skipped_no_stump"})
            continue

        # ---- Register checksum before inference (prevent reprocessing on crash/restart) ----
        append_checksum_log(checksum_log_path, folder_name, md5)
        known_checksums.add(md5)

        # Save per-folder checksum file
        folder_out = os.path.join(args.output_root, folder_name)
        os.makedirs(folder_out, exist_ok=True)
        with open(os.path.join(folder_out, "replay_checksum.txt"), "w", encoding="utf-8") as f:
            f.write(f"{md5}\n")

        log.info(
            "PROCESSING [%d/%d] | %s | dur=%.2fs | md5=%s",
            processed + 1, args.limit, folder_name, duration, md5,
        )

        t0 = time.perf_counter()
        try:
            result = process_folder(folder, args.output_root)
            elapsed = time.perf_counter() - t0
            log.info(
                "DONE | %s | elapsed=%.2fs | delivery_frame=%s",
                folder_name, elapsed, result.get("delivery_frame"),
            )

            entry: Dict = {
                "folder": folder_name,
                "status": "success",
                "duration_sec": round(duration, 3),
                "md5": md5,
                "elapsed_sec": round(elapsed, 3),
                **result,
            }
            results.append(entry)

            with open(
                os.path.join(folder_out, f"batch_summary_{folder_name}.json"),
                "w", encoding="utf-8",
            ) as f:
                json.dump(entry, f, indent=2)

            processed += 1

        except Exception as exc:
            elapsed = time.perf_counter() - t0
            log.error("FAIL | %s | %s | elapsed=%.2fs", folder_name, exc, elapsed)
            failed += 1
            entry = {
                "folder": folder_name,
                "status": "failed",
                "error": str(exc),
                "elapsed_sec": round(elapsed, 3),
            }
            results.append(entry)
            with open(
                os.path.join(folder_out, f"batch_summary_{folder_name}.json"),
                "w", encoding="utf-8",
            ) as f:
                json.dump(entry, f, indent=2)

    # ---- Final summary ----
    log.info(
        "=== BATCH COMPLETE | processed=%d  failed=%d  "
        "skip_no_replay=%d  skip_duration=%d  skip_checksum=%d  skip_no_stump=%d ===",
        processed, failed,
        skipped_no_replay, skipped_duration, skipped_checksum, skipped_no_stump,
    )

    if processed < args.limit:
        shortfall = args.limit - processed
        log.warning(
            "INSUFFICIENT_VIDEOS: Requested %d but only %d eligible videos found. "
            "Shortfall=%d  (no_replay=%d  duration=%d  checksum=%d  no_stump=%d  failed=%d)",
            args.limit, processed, shortfall,
            skipped_no_replay, skipped_duration, skipped_checksum, skipped_no_stump, failed,
        )

    summary = {
        "batch": "method_3",
        "prefix": args.prefix,
        "limit": args.limit,
        "min_duration_sec": args.min_duration,
        "total_candidate_folders": len(all_folders),
        "processed": processed,
        "failed": failed,
        "skipped_no_replay": skipped_no_replay,
        "skipped_duration": skipped_duration,
        "skipped_duplicate_checksum": skipped_checksum,
        "skipped_no_stump": skipped_no_stump,
        "sufficient_videos_found": processed >= args.limit,
        "results": results,
    }

    with open(batch_summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log.info("Batch summary written to %s", batch_summary_path)


if __name__ == "__main__":
    main()
