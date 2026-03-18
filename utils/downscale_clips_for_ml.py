#!/usr/bin/env python3
"""Downscale MP4 clips in /home/ubuntu/clips for ML inference.

Creates:
    - /home/ubuntu/clips/<target>p for each target height

Outputs keep source basename and append resolution suffix:
    - <name>_<target>p.mp4
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

SOURCE_DIR = Path("/home/ubuntu/clips")
DEFAULT_TARGETS = [1440, 1080]


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed or not in PATH.")


def build_ffmpeg_command(input_file: Path, output_file: Path, target_height: int) -> list[str]:
    # Only downscale (never upscale). Keep aspect ratio and use high-quality lanczos resampling.
    scale_filter = (
        f"scale="
        f"w='if(gt(ih,{target_height}),-2,iw)':"
        f"h='if(gt(ih,{target_height}),{target_height},ih)':"
        f"flags=lanczos"
    )

    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_file),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-vf",
        scale_filter,
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        str(output_file),
    ]


def discover_inputs(source_dir: Path) -> list[Path]:
    return sorted([p for p in source_dir.glob("*.mp4") if p.is_file()])


def output_path(output_dir: Path, source_file: Path, suffix: str) -> Path:
    return output_dir / f"{source_file.stem}{suffix}.mp4"


def transcode_one(input_file: Path, output_file: Path, target_height: int) -> None:
    cmd = build_ffmpeg_command(input_file, output_file, target_height)
    subprocess.run(cmd, check=True)


def process_all(inputs: list[Path], overwrite: bool, dry_run: bool, targets: list[int], source_dir: Path) -> tuple[int, int]:
    output_dirs = {target_height: source_dir / f"{target_height}p" for target_height in targets}
    for output_dir in output_dirs.values():
        output_dir.mkdir(parents=True, exist_ok=True)

    planned = 0
    processed = 0

    for src in inputs:
        target_outputs = [
            (output_path(output_dirs[target_height], src, f"_{target_height}p"), target_height)
            for target_height in targets
        ]

        for out_file, height in target_outputs:
            if out_file.exists() and not overwrite:
                continue

            planned += 1
            if dry_run:
                print(f"[DRY RUN] {src.name} -> {out_file}")
                continue

            transcode_one(src, out_file, height)
            processed += 1
            print(f"[OK] {src.name} -> {out_file}")

    return planned, processed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Downscale clips to one or more target heights for ML inference.")
    parser.add_argument("--source", type=Path, default=SOURCE_DIR, help="Source directory containing mp4 files.")
    parser.add_argument(
        "--targets",
        type=int,
        nargs="+",
        default=DEFAULT_TARGETS,
        help="Target heights in pixels, e.g. --targets 1440 1080 or --targets 720 512",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned actions without running ffmpeg.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        require_ffmpeg()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    source_dir = args.source
    if not source_dir.exists() or not source_dir.is_dir():
        print(f"ERROR: Source directory does not exist or is not a directory: {source_dir}", file=sys.stderr)
        return 1

    inputs = discover_inputs(source_dir)
    print(f"Found {len(inputs)} input .mp4 files in {source_dir}")

    if not inputs:
        print("No .mp4 files found. Exiting.")
        return 0

    targets = sorted(set(args.targets), reverse=True)
    if any(target <= 0 for target in targets):
        print("ERROR: All target heights must be positive integers.", file=sys.stderr)
        return 1

    print(f"Targets: {targets}")

    try:
        planned, processed = process_all(inputs, args.overwrite, args.dry_run, targets, source_dir)
    except subprocess.CalledProcessError as exc:
        print(f"ERROR: ffmpeg failed for command: {' '.join(exc.cmd)}", file=sys.stderr)
        return exc.returncode or 1

    if args.dry_run:
        print(f"Dry run complete. Planned encodes: {planned}")
    else:
        print(f"Done. Encoded files: {processed} (planned: {planned})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
