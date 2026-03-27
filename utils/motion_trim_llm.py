import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

# Ensure sibling module imports work regardless of cwd.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import multimodal_trim_llm_only as llm_base


DEFAULT_INPUT_ROOT = "/mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/data/balltracking"
DEFAULT_OUTPUT_ROOT = "/mnt/e2e-server-data/home/ubuntu/method_3 results_llm"
DEFAULT_PREFIX = "2026-03-"
DEFAULT_LIMIT = 10
DEFAULT_VIDEO_NAME = "replay.mp4"
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_LOW_MEMORY_MODE = True


def list_target_videos(input_root: str, prefix: str, video_name: str, limit: int) -> List[Tuple[str, str]]:
    selected: List[Tuple[str, str]] = []
    for name in sorted(os.listdir(input_root)):
        if not name.startswith(prefix):
            continue
        folder = os.path.join(input_root, name)
        if not os.path.isdir(folder):
            continue
        replay = os.path.join(folder, video_name)
        if not os.path.exists(replay):
            continue
        selected.append((name, replay))
        if len(selected) >= limit:
            break
    return selected


def _uniform_indices(start: int, end: int, count: int) -> List[int]:
    return llm_base._uniform_indices(start, end, count)


def _frame_manifest(indices: List[int], fps: float) -> str:
    lines: List[str] = []
    for idx in indices:
        lines.append(f"- frame_id: F{idx:05d}, frame_index: {idx}, time_sec: {idx / fps:.4f}")
    return "\n".join(lines)


def _make_global_prompt(manifest: str) -> str:
    return (
        "You are analyzing a cricket video clip chronologically. "
        "Ignore earlier deliveries. Focus only on the LAST delivery in the clip. "
        "Choose the single latest frame that is still clearly pre-release. "
        "Target definition: bowling arm in final throwing action near full extension, "
        "ball still in hand, ball has not yet left hand. "
        "If multiple frames are similar, choose the latest in time that is still pre-release.\n\n"
        "Frames:\n"
        f"{manifest}\n\n"
        "Return ONLY valid JSON in this exact schema: "
        '{"frame_id": string, "time_sec": number, "confidence": number, "reason": string}'
    )


def _make_refine_prompt(manifest: str) -> str:
    return (
        "You are analyzing a local sequence around a candidate release moment in a cricket video. "
        "Pick the LAST frame that is still pre-release for the LAST delivery in this sequence. "
        "Pre-release means ball is still in hand and has not left the hand yet.\n\n"
        "Frames:\n"
        f"{manifest}\n\n"
        "Return ONLY valid JSON in this exact schema: "
        '{"frame_id": string, "time_sec": number, "confidence": number, "reason": string}'
    )


def _validate_result(obj: Dict[str, Any], allowed_ids: set, fps: float) -> Dict[str, Any]:
    frame_id = str(obj.get("frame_id", ""))
    confidence = float(obj.get("confidence", 0.0))
    reason = str(obj.get("reason", "")).strip()

    valid = frame_id in allowed_ids and (0.0 <= confidence <= 1.0)

    frame_index = -1
    if frame_id.startswith("F") and frame_id[1:].isdigit():
        frame_index = int(frame_id[1:])

    if frame_index < 0:
        valid = False

    time_sec = float(obj.get("time_sec", frame_index / fps if fps > 0 else 0.0))

    if not reason:
        reason = "latest clear pre-release frame before ball leaves hand"

    return {
        "valid": valid,
        "frame_id": frame_id,
        "frame_index": frame_index,
        "time_sec": round(time_sec, 4),
        "confidence": round(confidence, 4),
        "reason": reason,
    }


def _run_stage(images: List[Any], prompt: str, timeout_sec: float) -> Dict[str, Any]:
    return llm_base._run_vlm_json(images, prompt, "pre_release", timeout_sec)


def _video_meta(video_path: str) -> Tuple[int, float, int, int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if total <= 0:
        raise ValueError(f"No frames available in video: {video_path}")
    return total, fps, width, height


def _read_frames_at_indices(video_path: str, indices: List[int]) -> Dict[int, Any]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")

    frame_map: Dict[int, Any] = {}
    try:
        for idx in sorted(set(indices)):
            if idx < 0:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                frame_map[idx] = frame
    finally:
        cap.release()

    return frame_map


def _global_candidate(video_path: str, total_frames: int, fps: float) -> Dict[str, Any]:
    sample_count = min(64, max(24, total_frames // 12))
    idxs = _uniform_indices(0, total_frames - 1, sample_count)
    frame_map = _read_frames_at_indices(video_path, idxs)
    valid_idxs = [i for i in idxs if i in frame_map]
    if not valid_idxs:
        raise ValueError("Failed to sample frames for global candidate stage")

    manifest = _frame_manifest(valid_idxs, fps)
    prompt = _make_global_prompt(manifest)
    raw = _run_stage([frame_map[i] for i in valid_idxs], prompt, timeout_sec=12.0)
    validated = _validate_result(raw, {f"F{i:05d}" for i in valid_idxs}, fps)
    validated["sample_indices"] = valid_idxs
    return validated


def _refine_candidate(video_path: str, total_frames: int, fps: float, center_idx: int) -> Dict[str, Any]:
    radius = max(1, int(round(0.6 * fps)))
    start = max(0, center_idx - radius)
    end = min(total_frames - 1, center_idx + radius)
    idxs = _uniform_indices(start, end, min(36, max(16, end - start + 1)))
    frame_map = _read_frames_at_indices(video_path, idxs)
    valid_idxs = [i for i in idxs if i in frame_map]
    if not valid_idxs:
        raise ValueError("Failed to sample frames for refine candidate stage")

    manifest = _frame_manifest(valid_idxs, fps)
    prompt = _make_refine_prompt(manifest)
    raw = _run_stage([frame_map[i] for i in valid_idxs], prompt, timeout_sec=10.0)
    validated = _validate_result(raw, {f"F{i:05d}" for i in valid_idxs}, fps)
    validated["sample_indices"] = valid_idxs
    return validated


def _release_memory() -> None:
    gc.collect()
    try:
        if llm_base.torch.cuda.is_available():
            llm_base.torch.cuda.empty_cache()
    except Exception:
        pass


def find_last_pre_release_frame(video_path: str, low_memory_mode: bool = True) -> Dict[str, Any]:
    t0 = time.time()

    total_frames, fps, width, height = _video_meta(video_path)

    t1 = time.time()
    global_pick = _global_candidate(video_path, total_frames, fps)

    if global_pick.get("valid"):
        refine_pick = _refine_candidate(video_path, total_frames, fps, int(global_pick["frame_index"]))
    else:
        fallback_center = max(0, total_frames - int(max(1, fps)))
        refine_pick = _refine_candidate(video_path, total_frames, fps, fallback_center)

    selected = refine_pick if refine_pick.get("valid") else global_pick

    if not selected.get("valid"):
        fallback_idx = max(0, total_frames - int(max(1, round(0.7 * fps))))
        selected = {
            "valid": True,
            "frame_id": f"F{fallback_idx:05d}",
            "frame_index": fallback_idx,
            "time_sec": round(fallback_idx / fps if fps > 0 else 0.0, 4),
            "confidence": 0.25,
            "reason": "fallback near clip end after invalid LLM output",
            "sample_indices": [],
        }

    t2 = time.time()

    return {
        "result": {
            "frame_index": int(selected["frame_index"]),
            "time_sec": float(selected["time_sec"]),
            "confidence": float(selected["confidence"]),
            "reason": str(selected["reason"]),
        },
        "telemetry": {
            "video_path": video_path,
            "fps": float(fps),
            "frame_count": total_frames,
            "width": int(width),
            "height": int(height),
            "low_memory_mode": bool(low_memory_mode),
            "global_candidate": global_pick,
            "refined_candidate": refine_pick,
            "timings_sec": {
                "decode_and_setup": round(t1 - t0, 4),
                "selection": round(t2 - t1, 4),
                "total": round(t2 - t0, 4),
            },
        },
    }


def _setup_model_cache(output_root: str, model_id: str) -> str:
    model_cache_dir = os.path.join(output_root, "model_cache")
    os.makedirs(model_cache_dir, exist_ok=True)

    os.environ["HF_HOME"] = model_cache_dir
    os.environ["TRANSFORMERS_CACHE"] = model_cache_dir
    os.environ["HUGGINGFACE_HUB_CACHE"] = model_cache_dir
    os.environ["DRS_VLM_MODEL"] = model_id

    return model_cache_dir


def run_batch(
    input_root: str,
    output_root: str,
    prefix: str,
    limit: int,
    video_name: str,
    model_id: str,
    low_memory_mode: bool,
) -> Dict[str, Any]:
    os.makedirs(output_root, exist_ok=True)
    model_cache_dir = _setup_model_cache(output_root, model_id)

    if low_memory_mode:
        # Conservative defaults for 16 GB RAM hosts to avoid OOM spikes.
        os.environ.setdefault("DRS_LLM_MAX_WORKERS", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("DRS_VLM_MAX_CPU_GIB", "4")
        os.environ.setdefault("DRS_VLM_MAX_CUDA_GIB", "14")
        os.environ.setdefault("DRS_VLM_OFFLOAD_DIR", os.path.join(model_cache_dir, "offload"))

    # Warm model once and record warmup time.
    warm_start = time.time()
    llm_base._load_vlm(model_name=model_id)
    warm_sec = time.time() - warm_start

    targets = list_target_videos(input_root, prefix, video_name, limit)

    dataset_log_path = os.path.join(output_root, "dataset_inference.log")
    with open(dataset_log_path, "a", encoding="utf-8") as dlog:
        dlog.write(
            f"{time.strftime('%Y-%m-%dT%H:%M:%S')} | START | prefix={prefix} limit={limit} matched={len(targets)} model={model_id} warmup_sec={warm_sec:.3f}\n"
        )

    results: List[Dict[str, Any]] = []

    for i, (folder_name, replay_path) in enumerate(targets, start=1):
        per_dir = os.path.join(output_root, folder_name)
        os.makedirs(per_dir, exist_ok=True)

        t0 = time.time()
        try:
            out = find_last_pre_release_frame(replay_path, low_memory_mode=low_memory_mode)
            status = "success"
            err: Optional[str] = None
        except Exception as exc:
            status = "failed"
            err = str(exc)
            out = {
                "result": {
                    "frame_index": -1,
                    "time_sec": -1.0,
                    "confidence": 0.0,
                    "reason": f"error: {exc}",
                },
                "telemetry": {
                    "video_path": replay_path,
                    "timings_sec": {"total": round(time.time() - t0, 4)},
                },
            }

        elapsed = time.time() - t0
        _release_memory()

        result_json_path = os.path.join(per_dir, "motion_trim_llm_result.json")
        with open(result_json_path, "w", encoding="utf-8") as f:
            json.dump(out["result"], f, indent=2)

        telemetry_path = os.path.join(per_dir, "motion_trim_llm_telemetry.json")
        with open(telemetry_path, "w", encoding="utf-8") as f:
            json.dump(out["telemetry"], f, indent=2)

        run_log_path = os.path.join(per_dir, "motion_trim_llm.log")
        with open(run_log_path, "w", encoding="utf-8") as f:
            f.write(f"folder={folder_name}\n")
            f.write(f"video={replay_path}\n")
            f.write(f"status={status}\n")
            f.write(f"inference_sec={elapsed:.4f}\n")
            if err:
                f.write(f"error={err}\n")

        with open(dataset_log_path, "a", encoding="utf-8") as dlog:
            dlog.write(
                f"{time.strftime('%Y-%m-%dT%H:%M:%S')} | {status.upper()} | {i}/{len(targets)} | {folder_name} | inference_sec={elapsed:.3f}"
            )
            if err:
                dlog.write(f" | error={err}")
            dlog.write("\n")

        results.append(
            {
                "folder": folder_name,
                "video": replay_path,
                "status": status,
                "inference_sec": round(elapsed, 4),
                "result_path": result_json_path,
                "telemetry_path": telemetry_path,
                "result": out["result"],
            }
        )

    summary = {
        "task": "motion_trim_llm_last_pre_release",
        "input_root": input_root,
        "output_root": output_root,
        "prefix": prefix,
        "video_name": video_name,
        "requested_limit": limit,
        "processed": len(results),
        "model_id": model_id,
        "model_cache_dir": model_cache_dir,
        "low_memory_mode": bool(low_memory_mode),
        "model_warmup_sec": round(warm_sec, 4),
        "results": results,
    }

    summary_path = os.path.join(output_root, "motion_trim_llm_batch_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(dataset_log_path, "a", encoding="utf-8") as dlog:
        dlog.write(
            f"{time.strftime('%Y-%m-%dT%H:%M:%S')} | COMPLETE | processed={len(results)} summary={summary_path}\n"
        )

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("motion_trim_llm: last pre-release frame finder")
    parser.add_argument("--input-root", default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--video-name", default=DEFAULT_VIDEO_NAME)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--low-memory", dest="low_memory", action="store_true", default=DEFAULT_LOW_MEMORY_MODE)
    parser.add_argument("--no-low-memory", dest="low_memory", action="store_false")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_batch(
        input_root=args.input_root,
        output_root=args.output_root,
        prefix=args.prefix,
        limit=args.limit,
        video_name=args.video_name,
        model_id=args.model_id,
        low_memory_mode=args.low_memory,
    )
    print(json.dumps({
        "processed": summary["processed"],
        "output_root": summary["output_root"],
        "summary": os.path.join(summary["output_root"], "motion_trim_llm_batch_summary.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
