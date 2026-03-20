"""
llm_trim_batch.py
-----------------
Batch runner for the multimodal LLM-only cricket delivery trimmer.

Scans each of the following directories at EXACTLY one level depth (no recursion):
  /home/ubuntu/clips/
  /home/ubuntu/clips/512p/
  /home/ubuntu/clips/720p/
  /home/ubuntu/clips/1080p/
  /home/ubuntu/clips/1440p/

For every .mp4 found, runs validate_and_trim() and stores results under:
  /home/ubuntu/clips/llm_trim/<video_stem>/
    - final_input_delivery.mp4   (trimmed 2s clip)
    - llm_trim_decision.json     (full LLM decision + stage timings)
    - <video_stem>.log           (human‑readable runtime summary)

Usage
-----
  # default scan (all five dirs):
  python utils/llm_trim_batch.py

  # custom dirs and output root:
  python utils/llm_trim_batch.py \
      --video_dirs /home/ubuntu/clips /home/ubuntu/clips/1080p \
      --output_root /home/ubuntu/clips/llm_trim

  # dry run (list videos, do not run inference):
  python utils/llm_trim_batch.py --dry_run
"""

import argparse
import glob
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import List, Optional

# ---------------------------------------------------------------------------
# Resolve module path so this script can be run from any cwd.
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import multimodal_trim_llm_only as _trimmer

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_VIDEO_DIRS: List[str] = [
    "/home/ubuntu/clips",
    "/home/ubuntu/clips/512p",
    "/home/ubuntu/clips/720p",
    "/home/ubuntu/clips/1080p",
    "/home/ubuntu/clips/1440p",
]
DEFAULT_OUTPUT_ROOT = "/home/ubuntu/clips/llm_trim"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_mp4_shallow(directory: str) -> List[str]:
    """Return sorted list of .mp4 paths at depth-1 inside `directory`."""
    pattern = os.path.join(directory, "*.mp4")
    return sorted(glob.glob(pattern))


def _collect_all_videos(video_dirs: List[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for d in video_dirs:
        if not os.path.isdir(d):
            print(f"  [skip] directory not found: {d}")
            continue
        for p in _find_mp4_shallow(d):
            abs_p = os.path.abspath(p)
            if abs_p not in seen:
                seen.add(abs_p)
                ordered.append(abs_p)
    return ordered


def _write_log(
    log_path: str,
    video_path: str,
    output_dir: str,
    saved_clip: Optional[str],
    wall_sec: float,
    decision_json_path: Optional[str],
    error: Optional[str],
) -> None:
    lines = [
        f"video_path       = {video_path}",
        f"output_dir       = {output_dir}",
        f"saved_clip       = {saved_clip or 'NONE'}",
        f"wall_time_sec    = {wall_sec:.3f}",
    ]

    # Pull stage timings out of the decision manifest if available.
    if decision_json_path and os.path.isfile(decision_json_path):
        try:
            with open(decision_json_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            timings = data.get("timings_ms", {})
            lines.append("")
            lines.append("stage_timings_ms:")
            for stage, ms in timings.items():
                lines.append(f"  {stage:<18} = {ms}")
            selected = data.get("selected", {})
            if selected:
                lines.append("")
                lines.append("selected_event:")
                lines.append(f"  release_frame_id = {selected.get('release_frame_id', 'N/A')}")
                lines.append(f"  release_time_sec = {selected.get('release_time_sec', 'N/A')}")
                lines.append(f"  confidence       = {selected.get('confidence', 'N/A')}")
                lines.append(f"  source           = {selected.get('source', 'N/A')}")
            lines.append(f"  fallback_used    = {data.get('fallback_used', False)}")
        except Exception as exc:
            lines.append(f"[warn] could not read decision JSON: {exc}")

    if error:
        lines.append("")
        lines.append(f"ERROR: {error}")

    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Core batch loop
# ---------------------------------------------------------------------------

def run_batch(
    video_dirs: List[str],
    output_root: str,
    dry_run: bool = False,
) -> None:
    os.makedirs(output_root, exist_ok=True)

    videos = _collect_all_videos(video_dirs)
    if not videos:
        print("No .mp4 files found in any of the specified directories.")
        return

    print(f"Found {len(videos)} video(s) to process.")
    print(f"Output root: {output_root}")
    print()

    if dry_run:
        for v in videos:
            print(f"  [dry-run] {v}")
        return

    # Warm the model once before the loop so per-video timings don't include load.
    print("Warming up multimodal LLM …")
    t_warm = time.time()
    _trimmer._load_vlm()
    print(f"Model ready ({time.time() - t_warm:.1f}s)\n")

    # -----------------------------------------------------------------------
    # Per-video loop
    # -----------------------------------------------------------------------
    batch_start = time.time()
    results_summary: List[dict] = []

    for idx, video_path in enumerate(videos, start=1):
        stem = Path(video_path).stem
        per_video_dir = os.path.join(output_root, stem)
        os.makedirs(per_video_dir, exist_ok=True)
        log_path = os.path.join(per_video_dir, f"{stem}.log")
        decision_json_path = os.path.join(per_video_dir, "llm_trim_decision.json")

        print(f"[{idx}/{len(videos)}] {video_path}")
        print(f"         → {per_video_dir}")

        wall_start = time.time()
        saved: Optional[str] = None
        error_msg: Optional[str] = None

        try:
            saved = _trimmer.validate_and_trim(
                analysis_video=video_path,
                clean_video=video_path,
                output_dir=per_video_dir,
            )
        except Exception:
            error_msg = traceback.format_exc()
            print(f"  [ERROR] {error_msg}")

        wall_sec = time.time() - wall_start
        status = "OK" if saved and not error_msg else "FAILED"
        print(f"         status={status}  wall={wall_sec:.2f}s\n")

        _write_log(
            log_path=log_path,
            video_path=video_path,
            output_dir=per_video_dir,
            saved_clip=saved,
            wall_sec=wall_sec,
            decision_json_path=decision_json_path,
            error=error_msg,
        )

        results_summary.append(
            {
                "video": video_path,
                "status": status,
                "wall_sec": round(wall_sec, 3),
                "saved_clip": saved,
            }
        )

    # -----------------------------------------------------------------------
    # Batch summary
    # -----------------------------------------------------------------------
    batch_sec = time.time() - batch_start
    n_ok = sum(1 for r in results_summary if r["status"] == "OK")
    n_fail = len(results_summary) - n_ok
    summary_path = os.path.join(output_root, "batch_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "total_videos": len(results_summary),
                "ok": n_ok,
                "failed": n_fail,
                "total_wall_sec": round(batch_sec, 3),
                "results": results_summary,
            },
            fh,
            indent=2,
        )

    print("=" * 60)
    print(f"Batch complete: {n_ok}/{len(results_summary)} OK  |  {batch_sec:.1f}s total")
    print(f"Summary: {summary_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Batch LLM-only multimodal delivery trimmer. "
            "Scans directories at one level depth, trims each video to 2s around "
            "the last detected delivery, stores per-video output and log."
        )
    )
    parser.add_argument(
        "--video_dirs",
        nargs="+",
        default=DEFAULT_VIDEO_DIRS,
        help=(
            "Directories scanned at one level depth for .mp4 files. "
            f"Default: {DEFAULT_VIDEO_DIRS}"
        ),
    )
    parser.add_argument(
        "--output_root",
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Root output directory. Default: {DEFAULT_OUTPUT_ROOT}",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="List discovered videos without running inference.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_batch(
        video_dirs=args.video_dirs,
        output_root=args.output_root,
        dry_run=args.dry_run,
    )
