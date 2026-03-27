import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


DEBUG = os.getenv("DRS_LLM_TRIM_DEBUG", "0") == "1"

CHUNK_SEC = float(os.getenv("DRS_LLM_CHUNK_SEC", "1.5"))
STRIDE_SEC = float(os.getenv("DRS_LLM_STRIDE_SEC", "0.5"))
COARSE_FRAMES = int(os.getenv("DRS_LLM_COARSE_FRAMES", "8"))
FINE_FRAMES = int(os.getenv("DRS_LLM_FINE_FRAMES", "16"))
COARSE_CONF = float(os.getenv("DRS_LLM_COARSE_CONF", "0.55"))
FINE_CONF = float(os.getenv("DRS_LLM_FINE_CONF", "0.65"))
TIE_EPS_SEC = float(os.getenv("DRS_LLM_TIE_EPS_SEC", "0.12"))
COARSE_TIMEOUT_SEC = float(os.getenv("DRS_LLM_COARSE_TIMEOUT_SEC", "2.5"))
FINE_TIMEOUT_SEC = float(os.getenv("DRS_LLM_FINE_TIMEOUT_SEC", "3.5"))
FALLBACK_CONF = float(os.getenv("DRS_LLM_FALLBACK_CONF", "0.40"))


_MODEL = None
_PROCESSOR = None
_MODEL_LOCK = threading.Lock()


def _dbg(msg: str) -> None:
    if DEBUG:
        print(msg)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _safe_json_extract(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None

    cleaned = text.strip()
    cleaned = cleaned.replace("```json", "").replace("```", "").strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    candidate = cleaned[start : end + 1]
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        return None
    return None


def _get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_vlm(
    model_name: Optional[str] = None,
    quantization: str = "4bit",
    device: Optional[str] = None,
):
    global _MODEL, _PROCESSOR
    if _MODEL is not None and _PROCESSOR is not None:
        return _MODEL, _PROCESSOR

    resolved_model = model_name or os.getenv(
        "DRS_VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct"
    )
    resolved_device = device or _get_device()

    _dbg(f"Loading VLM model={resolved_model} device={resolved_device}")

    model_kwargs: Dict[str, Any] = {}

    if resolved_device == "cuda":
        model_kwargs["torch_dtype"] = torch.float16
        model_kwargs["device_map"] = "auto"
        model_kwargs["low_cpu_mem_usage"] = True
        # Constrain CPU/GPU allocator and allow disk offload to avoid host OOM kills.
        max_cpu_gib = os.getenv("DRS_VLM_MAX_CPU_GIB", "6")
        max_cuda_gib = os.getenv("DRS_VLM_MAX_CUDA_GIB", "18")
        model_kwargs["max_memory"] = {"cpu": f"{max_cpu_gib}GiB", 0: f"{max_cuda_gib}GiB"}
        offload_dir = os.getenv(
            "DRS_VLM_OFFLOAD_DIR",
            os.path.join(os.getenv("HF_HOME", "/tmp"), "offload"),
        )
        os.makedirs(offload_dir, exist_ok=True)
        model_kwargs["offload_folder"] = offload_dir
        model_kwargs["offload_state_dict"] = True
        if quantization == "4bit":
            _bnb_ok = False
            try:
                import bitsandbytes  # noqa: F401
                _bnb_ok = True
            except ImportError:
                _dbg("bitsandbytes not installed; falling back to fp16 (no 4-bit quantization)")
            if _bnb_ok:
                try:
                    from transformers import BitsAndBytesConfig
                    model_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.float16,
                    )
                except Exception as exc:
                    _dbg(f"4-bit quantization config failed; falling back to fp16: {exc}")
    else:
        model_kwargs["torch_dtype"] = torch.float32

    _PROCESSOR = AutoProcessor.from_pretrained(resolved_model)
    _MODEL = Qwen2_5_VLForConditionalGeneration.from_pretrained(resolved_model, **model_kwargs)
    _MODEL.eval()
    return _MODEL, _PROCESSOR


def _decode_video_frames(video_path: str) -> Tuple[List[np.ndarray], float, int, int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)

    cap.release()
    if not frames:
        raise ValueError("No frames decoded from video")

    return frames, float(fps), width, height


def _build_chunks(
    total_frames: int,
    fps: float,
    chunk_sec: float = CHUNK_SEC,
    stride_sec: float = STRIDE_SEC,
) -> List[Dict[str, Any]]:
    chunk_len = max(1, int(round(chunk_sec * fps)))
    stride = max(1, int(round(stride_sec * fps)))

    chunks: List[Dict[str, Any]] = []
    start = 0
    chunk_idx = 0
    while start < total_frames:
        end = min(total_frames - 1, start + chunk_len - 1)
        chunks.append(
            {
                "chunk_id": f"C{chunk_idx:03d}",
                "start_idx": start,
                "end_idx": end,
            }
        )
        if end >= total_frames - 1:
            break
        start += stride
        chunk_idx += 1

    return chunks


def _uniform_indices(start: int, end: int, count: int) -> List[int]:
    if end < start:
        return [start]
    count = max(1, count)
    if end == start:
        return [start]
    vals = np.linspace(start, end, num=count)
    idxs = sorted({int(round(v)) for v in vals})
    if idxs[0] != start:
        idxs.insert(0, start)
    if idxs[-1] != end:
        idxs.append(end)
    return idxs


def _sample_chunk_keyframes(
    chunk_range: Tuple[int, int],
    count: int = COARSE_FRAMES,
) -> List[int]:
    return _uniform_indices(chunk_range[0], chunk_range[1], count)


def _sample_fine_keyframes(
    center_idx: int,
    fps: float,
    radius_sec: float = 0.4,
    count: int = FINE_FRAMES,
    total_frames: Optional[int] = None,
) -> List[int]:
    radius = max(1, int(round(radius_sec * fps)))
    start = max(0, center_idx - radius)
    end = center_idx + radius
    if total_frames is not None:
        end = min(total_frames - 1, end)
    return _uniform_indices(start, end, count)


def _make_frame_manifest(indices: List[int], fps: float) -> str:
    lines = []
    for idx in indices:
        lines.append(f"- frame_id: F{idx:05d}, frame_index: {idx}, time_sec: {idx / fps:.4f}")
    return "\n".join(lines)


def _make_coarse_prompt(frame_manifest: str, camera_context: str) -> str:
    return (
        "You are a cricket video analyst. "
        f"Camera context: {camera_context}. "
        "Task: determine if these ordered frames contain a bowling release event "
        "(moment ball leaves bowler's hand). "
        "Do not confuse with run-up, gather, follow-through, umpire motion, or non-striker movement.\n\n"
        "Frames:\n"
        f"{frame_manifest}\n\n"
        "Return ONLY JSON with this schema: "
        '{"contains_delivery": bool, "candidate_frame_id": string, '
        '"candidate_time_sec": number, "confidence": number, '
        '"event_phase": "runup|gather|release|followthrough|none", '
        '"reason_tags": [string]}'
    )


def _make_fine_prompt(frame_manifest: str, camera_context: str) -> str:
    return (
        "You are a cricket video analyst. "
        f"Camera context: {camera_context}. "
        "Task: choose the single exact release frame where the ball leaves the bowler's hand.\n\n"
        "Frames:\n"
        f"{frame_manifest}\n\n"
        "Return ONLY JSON with this schema: "
        '{"release_frame_id": string, "release_time_sec": number, '
        '"confidence": number, "is_true_release": bool, '
        '"ambiguity": "low|medium|high"}'
    )


def _make_tiebreak_prompt(seq_a_manifest: str, seq_b_manifest: str) -> str:
    return (
        "Two candidate sequences each contain a possible release. "
        "Choose which one is both a true release and later in time.\n\n"
        f"Sequence A:\n{seq_a_manifest}\n\n"
        f"Sequence B:\n{seq_b_manifest}\n\n"
        "Return ONLY JSON with this schema: "
        '{"later_true_release_sequence": "A|B", "selected_frame_id": string, "confidence": number}'
    )


def _to_pil(frame_bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _generate_vlm_text(images: List[np.ndarray], prompt: str, max_new_tokens: int = 192) -> str:
    model, processor = _load_vlm()
    pil_images = [_to_pil(img) for img in images]

    # Build Qwen2.5-VL chat message: image slots first, then the text prompt.
    content: List[Dict[str, Any]] = [
        {"type": "image", "image": img} for img in pil_images
    ]
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]

    # Render the chat template to a single string with vision tokens.
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=[text],
        images=pil_images,
        return_tensors="pt",
        padding=True,
    )

    model_device = next(model.parameters()).device
    inputs = {k: v.to(model_device) if torch.is_tensor(v) else v for k, v in inputs.items()}

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )

    # Strip the echoed prompt tokens.
    input_len = inputs["input_ids"].shape[-1]
    gen_ids = output_ids[:, input_len:]
    return processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()


def _run_vlm_json(
    images: List[np.ndarray],
    prompt: str,
    schema_name: str,
    timeout_sec: float,
) -> Dict[str, Any]:
    start = time.time()
    last_err = ""
    request_prompt = prompt

    for attempt in range(2):
        if time.time() - start > timeout_sec:
            break
        try:
            with _MODEL_LOCK:
                raw = _generate_vlm_text(images, request_prompt)
            parsed = _safe_json_extract(raw)
            if parsed is not None:
                return parsed
            last_err = "invalid_json"
            request_prompt = (
                "Your previous response was invalid. Respond with ONLY valid JSON for schema "
                f"{schema_name}.\n\n"
                + prompt
            )
        except Exception as exc:
            last_err = str(exc)

    return {
        "_error": f"vlm_{schema_name}_failed",
        "_details": last_err,
    }


def _validate_coarse_json(obj: Dict[str, Any], allowed_frame_ids: set) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "contains_delivery": bool(obj.get("contains_delivery", False)),
        "candidate_frame_id": str(obj.get("candidate_frame_id", "")),
        "candidate_time_sec": float(obj.get("candidate_time_sec", -1.0)),
        "confidence": float(obj.get("confidence", 0.0)),
        "event_phase": str(obj.get("event_phase", "none")),
        "reason_tags": obj.get("reason_tags", []),
        "valid": True,
    }

    if out["candidate_frame_id"] not in allowed_frame_ids:
        out["valid"] = False
    if not (0.0 <= out["confidence"] <= 1.0):
        out["valid"] = False
    return out


def _validate_fine_json(obj: Dict[str, Any], allowed_frame_ids: set) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "release_frame_id": str(obj.get("release_frame_id", "")),
        "release_time_sec": float(obj.get("release_time_sec", -1.0)),
        "confidence": float(obj.get("confidence", 0.0)),
        "is_true_release": bool(obj.get("is_true_release", False)),
        "ambiguity": str(obj.get("ambiguity", "high")),
        "valid": True,
    }

    if out["release_frame_id"] not in allowed_frame_ids:
        out["valid"] = False
    if not (0.0 <= out["confidence"] <= 1.0):
        out["valid"] = False
    if out["ambiguity"] not in {"low", "medium", "high"}:
        out["valid"] = False
    return out


def _get_max_workers() -> int:
    env_value = os.getenv("DRS_LLM_MAX_WORKERS")
    if env_value:
        try:
            return max(1, int(env_value))
        except Exception:
            pass

    if not torch.cuda.is_available():
        return 1

    try:
        free_mem, total_mem = torch.cuda.mem_get_info()
        ratio = free_mem / max(1, total_mem)
        if ratio > 0.7:
            return 4
        if ratio > 0.5:
            return 3
        return 2
    except Exception:
        return 2


def _coarse_scan_parallel(
    chunks: List[Dict[str, Any]],
    frames: List[np.ndarray],
    fps: float,
    camera_context: str = "front of pitch, top-down",
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    max_workers = _get_max_workers()

    def worker(chunk: Dict[str, Any]) -> Dict[str, Any]:
        frame_idxs = _sample_chunk_keyframes((chunk["start_idx"], chunk["end_idx"]), COARSE_FRAMES)
        manifest = _make_frame_manifest(frame_idxs, fps)
        prompt = _make_coarse_prompt(manifest, camera_context)
        images = [frames[i] for i in frame_idxs]

        raw = _run_vlm_json(images, prompt, "coarse", COARSE_TIMEOUT_SEC)
        validated = _validate_coarse_json(raw, {f"F{i:05d}" for i in frame_idxs})

        return {
            "chunk_id": chunk["chunk_id"],
            "start_idx": chunk["start_idx"],
            "end_idx": chunk["end_idx"],
            **validated,
            "frame_idxs": frame_idxs,
        }

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(worker, chunk) for chunk in chunks]
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:
                results.append(
                    {
                        "chunk_id": "unknown",
                        "contains_delivery": False,
                        "confidence": 0.0,
                        "valid": False,
                        "_error": str(exc),
                    }
                )

    accepted = []
    for item in results:
        if not item.get("valid", False):
            continue
        if not item.get("contains_delivery", False):
            continue
        if float(item.get("confidence", 0.0)) < COARSE_CONF:
            continue
        accepted.append(item)

    accepted.sort(key=lambda x: x.get("candidate_time_sec", -1.0))
    return accepted


def _fine_localize_parallel(
    coarse_candidates: List[Dict[str, Any]],
    frames: List[np.ndarray],
    fps: float,
    camera_context: str = "front of pitch, top-down",
) -> List[Dict[str, Any]]:
    if not coarse_candidates:
        return []

    results: List[Dict[str, Any]] = []
    max_workers = _get_max_workers()

    def worker(candidate: Dict[str, Any]) -> Dict[str, Any]:
        frame_id = candidate["candidate_frame_id"]
        center_idx = int(frame_id[1:])
        fine_idxs = _sample_fine_keyframes(
            center_idx=center_idx,
            fps=fps,
            radius_sec=0.4,
            count=FINE_FRAMES,
            total_frames=len(frames),
        )
        manifest = _make_frame_manifest(fine_idxs, fps)
        prompt = _make_fine_prompt(manifest, camera_context)
        images = [frames[i] for i in fine_idxs]

        raw = _run_vlm_json(images, prompt, "fine", FINE_TIMEOUT_SEC)
        validated = _validate_fine_json(raw, {f"F{i:05d}" for i in fine_idxs})

        return {
            "chunk_id": candidate["chunk_id"],
            **validated,
            "fine_idxs": fine_idxs,
        }

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(worker, c) for c in coarse_candidates]
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:
                results.append(
                    {
                        "chunk_id": "unknown",
                        "is_true_release": False,
                        "confidence": 0.0,
                        "valid": False,
                        "_error": str(exc),
                    }
                )

    accepted = []
    for item in results:
        if not item.get("valid", False):
            continue
        if not item.get("is_true_release", False):
            continue
        if float(item.get("confidence", 0.0)) < FINE_CONF:
            continue
        if item.get("ambiguity") == "high":
            continue
        accepted.append(item)

    accepted.sort(key=lambda x: x.get("release_time_sec", -1.0))
    return accepted


def _resolve_last_delivery(
    fine_candidates: List[Dict[str, Any]],
    frames: Optional[List[np.ndarray]] = None,
    fps: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    if not fine_candidates:
        return None

    fine_candidates = sorted(fine_candidates, key=lambda x: x["release_time_sec"])
    latest = fine_candidates[-1]

    if len(fine_candidates) == 1 or frames is None or fps is None:
        return latest

    prev = fine_candidates[-2]
    dt = abs(float(latest["release_time_sec"]) - float(prev["release_time_sec"]))
    dc = abs(float(latest["confidence"]) - float(prev["confidence"]))
    if dt > TIE_EPS_SEC or dc > 0.05:
        return latest

    latest_idx = int(str(latest["release_frame_id"])[1:])
    prev_idx = int(str(prev["release_frame_id"])[1:])
    seq_a = _sample_fine_keyframes(prev_idx, fps=fps, radius_sec=0.25, count=8, total_frames=len(frames))
    seq_b = _sample_fine_keyframes(latest_idx, fps=fps, radius_sec=0.25, count=8, total_frames=len(frames))
    prompt = _make_tiebreak_prompt(
        _make_frame_manifest(seq_a, fps),
        _make_frame_manifest(seq_b, fps),
    )
    images = [frames[i] for i in seq_a + seq_b]
    obj = _run_vlm_json(images, prompt, "tiebreak", FINE_TIMEOUT_SEC)
    seq_pick = str(obj.get("later_true_release_sequence", "B")).upper()
    if seq_pick == "A":
        return prev
    return latest


def _extract_fixed_2s_clip(
    clean_video: str,
    out_path: str,
    release_idx: int,
    fps_hint: float,
) -> Optional[str]:
    cap = cv2.VideoCapture(clean_video)
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or fps_hint or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    clip_frames = max(1, int(round(2.0 * fps)))
    half = clip_frames // 2
    start = max(0, release_idx - half)
    end = min(total - 1, start + clip_frames - 1)
    if (end - start + 1) < clip_frames:
        start = max(0, end - clip_frames + 1)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    current = start
    while current <= end:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        current += 1

    writer.release()
    cap.release()
    return out_path


def _write_decision_manifest(output_dir: str, metadata: Dict[str, Any]) -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "llm_trim_decision.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return path


def _global_sparse_fallback(
    frames: List[np.ndarray],
    fps: float,
    camera_context: str,
) -> Optional[Dict[str, Any]]:
    idxs = _uniform_indices(0, len(frames) - 1, max(12, COARSE_FRAMES * 2))
    manifest = _make_frame_manifest(idxs, fps)
    prompt = _make_coarse_prompt(manifest, camera_context)
    obj = _run_vlm_json([frames[i] for i in idxs], prompt, "global_fallback", COARSE_TIMEOUT_SEC)
    validated = _validate_coarse_json(obj, {f"F{i:05d}" for i in idxs})
    if (
        validated.get("valid", False)
        and validated.get("contains_delivery", False)
        and float(validated.get("confidence", 0.0)) >= FALLBACK_CONF
    ):
        return validated
    return None


def find_delivery_frame_llm_only(
    video_path: str,
    camera_context: str = "front of pitch, top-down",
) -> Tuple[Optional[int], Dict[str, Any]]:
    telemetry: Dict[str, Any] = {
        "video_path": video_path,
        "camera_context": camera_context,
        "timings_ms": {},
    }

    t0 = _now_ms()
    frames, fps, width, height = _decode_video_frames(video_path)
    telemetry["fps"] = fps
    telemetry["width"] = width
    telemetry["height"] = height
    telemetry["frame_count"] = len(frames)
    telemetry["timings_ms"]["decode"] = _now_ms() - t0

    t1 = _now_ms()
    _load_vlm()
    telemetry["timings_ms"]["model_load"] = _now_ms() - t1

    t2 = _now_ms()
    chunks = _build_chunks(total_frames=len(frames), fps=fps)
    coarse_candidates = _coarse_scan_parallel(
        chunks=chunks,
        frames=frames,
        fps=fps,
        camera_context=camera_context,
    )
    telemetry["coarse_candidates"] = coarse_candidates
    telemetry["timings_ms"]["coarse"] = _now_ms() - t2

    if not coarse_candidates:
        fallback = _global_sparse_fallback(frames, fps, camera_context)
        if fallback:
            coarse_candidates = [
                {
                    "chunk_id": "global_fallback",
                    "candidate_frame_id": fallback["candidate_frame_id"],
                    "candidate_time_sec": fallback["candidate_time_sec"],
                    "confidence": fallback["confidence"],
                    "contains_delivery": True,
                    "valid": True,
                }
            ]

    t3 = _now_ms()
    fine_candidates = _fine_localize_parallel(
        coarse_candidates=coarse_candidates,
        frames=frames,
        fps=fps,
        camera_context=camera_context,
    )
    telemetry["fine_candidates"] = fine_candidates
    telemetry["timings_ms"]["fine"] = _now_ms() - t3

    t4 = _now_ms()
    decision = _resolve_last_delivery(fine_candidates, frames=frames, fps=fps)
    telemetry["timings_ms"]["arbitration"] = _now_ms() - t4

    if decision is None:
        fallback_idx = max(0, len(frames) - int(math.ceil(0.8 * fps)))
        telemetry["fallback_used"] = True
        telemetry["selected"] = {
            "release_frame_id": f"F{fallback_idx:05d}",
            "release_time_sec": fallback_idx / fps,
            "confidence": 0.0,
            "source": "deterministic_tail_fallback",
        }
        return fallback_idx, telemetry

    frame_id = str(decision["release_frame_id"])
    release_idx = int(frame_id[1:])
    telemetry["fallback_used"] = False
    telemetry["selected"] = {
        "release_frame_id": frame_id,
        "release_time_sec": float(decision["release_time_sec"]),
        "confidence": float(decision["confidence"]),
        "source": "fine_pass",
    }
    return release_idx, telemetry


def validate_and_trim(
    analysis_video: str,
    clean_video: str,
    output_dir: str,
    skip_frames: int = 0,
    pre_frames: int = 15,
    post_frames: int = 60,
    stump_bboxes: Optional[List[Tuple[int, int, int, int]]] = None,
    annotate_output: Optional[str] = None,
) -> Optional[str]:
    del skip_frames, pre_frames, post_frames, stump_bboxes, annotate_output

    os.makedirs(output_dir, exist_ok=True)

    total_start = _now_ms()
    release_idx, telemetry = find_delivery_frame_llm_only(analysis_video)

    cap = cv2.VideoCapture(clean_video)
    fps_hint = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    output_path = os.path.join(output_dir, "final_input_delivery.mp4")
    clip_start = _now_ms()
    saved = _extract_fixed_2s_clip(
        clean_video=clean_video,
        out_path=output_path,
        release_idx=release_idx if release_idx is not None else 0,
        fps_hint=fps_hint,
    )
    telemetry.setdefault("timings_ms", {})["clip_write"] = _now_ms() - clip_start
    telemetry["timings_ms"]["total"] = _now_ms() - total_start
    telemetry["output_path"] = saved

    _write_decision_manifest(output_dir, telemetry)

    if telemetry.get("selected"):
        sel = telemetry["selected"]
        print(
            "[LLM-Trim] selected",
            sel.get("release_frame_id"),
            f"t={sel.get('release_time_sec', -1):.3f}",
            f"conf={sel.get('confidence', 0):.3f}",
        )
    print("[LLM-Trim] timings_ms", telemetry.get("timings_ms", {}))
    return saved


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("LLM-only multimodal cricket delivery trimmer")
    parser.add_argument("--analysis_video", required=True)
    parser.add_argument("--clean_video", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    out = validate_and_trim(
        analysis_video=args.analysis_video,
        clean_video=args.clean_video,
        output_dir=args.output_dir,
    )
    print("saved:", out)