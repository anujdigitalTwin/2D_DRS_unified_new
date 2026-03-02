"""Utility for collecting 20‑second clips and stump.jpg pairs.

Walks a top‑level "output" directory tree and whenever a folder contains at
least one MP4 file and a file named ``stump.jpg`` it copies the *parent*
folder to a destination root.  The copy consists of **only** the video whose
length is closest to 20 seconds and the stump image; nothing else is copied.

The destination directory structure mirrors the source, so the original
folder names are preserved under ``dst_root``.

Example usage::

    python -m utils.select_and_copy_videos \
        /mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/output \
        /mnt/e2e-server-data/home/ubuntu/motion_trim_inputs

If either argument is omitted the hard‑coded paths from the working memory
are used.

"""

import argparse
import os
import shutil
import sys

import cv2


def video_duration(path: str) -> float | None:
    """Return video duration in seconds or ``None`` on failure."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    if fps <= 0 or frames <= 0:
        return None
    return frames / fps


def find_best_20s(mp4_paths: list[str]) -> str | None:
    """Return the path of the video whose duration is closest to 20 seconds.

    Videos shorter than 18 or longer than 22 are ignored; if nothing remains
    ``None`` is returned.
    """
    best = None
    best_diff = 1e9
    for p in mp4_paths:
        dur = video_duration(p)
        if dur is None:
            continue
        # only consider roughly 20sec clips
        if dur < 18.0 or dur > 22.0:
            continue
        diff = abs(dur - 20.0)
        if diff < best_diff:
            best_diff = diff
            best = p
    return best


def copy_pairs(src_root: str, dst_root: str) -> None:
    """Walk ``src_root`` and copy matching folders into ``dst_root``."""
    src_root = os.path.abspath(src_root)
    dst_root = os.path.abspath(dst_root)

    for root, dirs, files in os.walk(src_root):
        mp4s = [os.path.join(root, f) for f in files if f.lower().endswith(".mp4")]
        if not mp4s:
            continue
        stump = os.path.join(root, "stump.jpg")
        if not os.path.isfile(stump):
            continue
        best_video = find_best_20s(mp4s)
        if not best_video:
            # no suitable 20s clip
            continue

        rel = os.path.relpath(root, src_root)
        dst_folder = os.path.join(dst_root, rel)
        os.makedirs(dst_folder, exist_ok=True)

        shutil.copy2(best_video, dst_folder)
        shutil.copy2(stump, dst_folder)
        print(f"copied: {best_video} + stump.jpg -> {dst_folder}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect 20-second videos and stump.jpg files."
    )
    parser.add_argument("src", nargs="?", default="/mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/output",
                        help="source root directory containing subfolders")
    parser.add_argument("dst", nargs="?", default="/mnt/e2e-server-data/home/ubuntu/motion_trim_inputs",
                        help="destination root for copied pairs")
    args = parser.parse_args()

    copy_pairs(args.src, args.dst)


if __name__ == "__main__":
    main()
