import io
import os
import json
import uuid
import base64
import tempfile
import threading
from typing import List, Literal, Optional
from contextlib import asynccontextmanager

import cv2
import numpy as np
##########################
from fastapi import Request
from fastapi.requests import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import traceback
#######################

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Depends, WebSocket, Body, BackgroundTasks
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool
from ultralytics import YOLO
from utils.drs_review_server import router as review_server_router

# Service-to-service Auth Server integration (OAuth client credentials)
from service_auth.integrations.fastapi import get_auth_server_client, build_auth_components, close_auth_components
from service_auth import AuthServerRequestError, ServiceTokenAcquisitionError

# Annotation components
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool
from ultralytics import YOLO
from utils.drs_review_server import router as review_server_router
from utils.annotation_server import router as annotation_server_router
from utils.annotation_server_state import annotation_state
from utils.upload_backblaze import upload_uuid_dir
from utils.track_net_v4_modified.tracknet_collect_v4 import pre_load_model
from utils.track_net_v4_modified_onnx.tracknet_collect_v4 import pre_load_model_onnx
from utils.track_net_v4_modified_openvino.tracknet_collect_v4 import pre_load_model_openvino
from utils.track_net_v5_onnx.tracknet_v5_runner_onnx import pre_load_model_v5_onnx

# Load environment variables from .env
from dotenv import load_dotenv,find_dotenv
print("Looking for .env file at:", find_dotenv())
load_dotenv()

# ---- Minimal config ----
MODEL_PATH = os.path.join(os.getenv("STUMP_DETECTION_MODEL_PATH", "AI_models/stump-detection"), "stump_detection.pt")
CONF_THRESH = float(os.getenv("CONF_THRESH", "0.25"))
IOU_THRESH  = float(os.getenv("IOU_THRESH", "0.45"))

# Base folder for saving uploads from the dummy endpoint
DATA_ROOT = os.getenv("DATA_ROOT", os.path.join(os.getcwd(), "data"))
BALLTRACK_DIR = os.path.join(DATA_ROOT, "balltracking")
DETECTION_MODEL = os.getenv("MODEL_VERSION", "yolo")  # or "tracknet_v4_modified"

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Auth
    auth = await build_auth_components()
    app.state.auth_components = auth

    # TrackNet models
    if DETECTION_MODEL == "v4_modified":
        print("🚀 Loading TrackNetV4 model...")
        app.state.tracknet_model = pre_load_model()
        app.state.tracknet_onnx_session, app.state.tracknet_onnx_input_shape, app.state.tracknet_onnx_output_shape, app.state.tracknet_openvino_session = None, None, None, None
        print("✅ TrackNetV4 model ready")
    elif DETECTION_MODEL == "v4_modified_onnx":
        print("🚀 Loading TrackNetV4 ONNX model...")
        app.state.tracknet_session, app.state.tracknet_onnx_input_shape, app.state.tracknet_onnx_output_shape = pre_load_model_onnx()
        app.state.tracknet_model, app.state.tracknet_openvino_session = None, None  # Set to None since we're using ONNX session instead
        print("✅ TrackNetV4 ONNX model ready")
    elif DETECTION_MODEL == "v4_modified_openvino":
        print("🚀 Loading TrackNetV4 OpenVINO model...")
        app.state.tracknet_session = pre_load_model_openvino()
        app.state.tracknet_onnx_input_shape, app.state.tracknet_onnx_output_shape = None, None
        app.state.tracknet_model = None  # Set to None since we're using OpenVINO session instead
        print("✅ TrackNetV4 OpenVINO model ready")
    elif DETECTION_MODEL == "v5_onnx":
        print("🚀 Loading TrackNetV5 ONNX model...")
        app.state.tracknet_session, app.state.tracknet_onnx_input_shape, app.state.tracknet_onnx_output_shape = pre_load_model_v5_onnx()
        app.state.tracknet_model, app.state.tracknet_openvino_session = None, None  # Set to None since we're using ONNX session instead
        print("✅ TrackNetV5 ONNX model ready")
    else:
        app.state.tracknet_model, app.state.tracknet_session, app.state.tracknet_onnx_input_shape, app.state.tracknet_onnx_output_shape = None, None, None, None
    yield

    print("🧹 Shutdown cleanup")
    app.state.tracknet_model, app.state.tracknet_session, app.state.tracknet_onnx_input_shape, app.state.tracknet_onnx_output_shape = None, None, None, None

    await close_auth_components(auth)


# Load once at startup
model = YOLO(MODEL_PATH)
app = FastAPI(title="Stump Detection API", version="1.0.0", lifespan=lifespan)



# CORS middleware for annotation tool
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(review_server_router, prefix="/review_server", tags=["review_server"])
app.include_router(annotation_server_router, prefix="/annotation_server", tags=["annotation_server"])

# ---- Annotation Tool Components ----
class OptimizedAnnotator:
    def __init__(self):
        self.frames: List[np.ndarray] = []
        self.info = {}  
        self.nframes = 0
        self.frameno = 0
        self.frame_width = 0
        self.frame_height = 0
        self.videopath = None
        self.preload_lock = threading.Lock()

annotation_session = OptimizedAnnotator()

def extract_frames_fast(videopath: str):
    """Extract all frames once, store in memory"""
    cap = cv2.VideoCapture(videopath)
    frames = []
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        frames.append(frame)
    
    cap.release()
    return frames, w, h
def _decode_upload(file_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image. Use PNG or JPG.")
    return img  # BGR

def _encode_jpeg(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode JPEG")
    return buf.tobytes()

def _run_inference(img_bgr: np.ndarray):
    return model.predict(
        source=img_bgr,
        conf=CONF_THRESH,
        iou=IOU_THRESH,
        verbose=False
    )

def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path

def _timestamp() -> str:
    # yyyy-mm-dd_hh-mm-ss-ms
    import datetime
    return datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")

def _safe_name(name: str) -> str:
    # Minimal filename sanitizer
    return "".join(c for c in name if c.isalnum() or c in ("-", "_", ".", " ")).strip()

async def _save_uploadfile(dst_path: str, up: UploadFile) -> str:
    # Save UploadFile to disk
    contents = await up.read()
    with open(dst_path, "wb") as f:
        f.write(contents)
    return dst_path

# ---- Schemas ----
class Box(BaseModel):
    x1: float; y1: float; x2: float; y2: float
    conf: float
    cls: int
    label: str

class PredictResponse(BaseModel):
    width: int
    height: int
    boxes: List[Box]
    model: str
    conf_threshold: float
    iou_threshold: float
    image_base64_jpeg: str | None = None  # optional

# Metadata model for balltracking dummy endpoint
class BallTrackMeta(BaseModel):
    batsmen_orientation: Literal['LHB', 'RHB']
    umpire_call: Literal['out', 'not_out']
    # reviewer: Literal['bowler', 'batsman', 'none']
    # reviewer: Optional[Literal['bowler', 'batsman', 'none']] = "none"

# ---- Annotation Endpoints ----
@app.post("/upload")
async def upload_video(video: UploadFile = File(...)):
    global annotation_session
    
    # Temp file
    temp_dir = tempfile.mkdtemp()
    videopath = os.path.join(temp_dir, "video.mp4")
    contents = await video.read()
    with open(videopath, "wb") as f:
        f.write(contents)
    
    if not os.path.exists(videopath):
        return {"error": "Failed to save video"}
    
    # PRE-EXTRACT ALL FRAMES (the magic optimization)
    with annotation_session.preload_lock:
        annotation_session.frames, annotation_session.frame_width, annotation_session.frame_height = extract_frames_fast(videopath)
        annotation_session.nframes = len(annotation_session.frames)
        annotation_session.info = {i: {"x": -1, "y": -1, "confidence": 0.0} for i in range(annotation_session.nframes)}
        annotation_session.frameno = 0
        annotation_session.videopath = videopath
    
    print(f"✅ Preloaded {annotation_session.nframes} frames ({annotation_session.frame_width}x{annotation_session.frame_height})")
    return {"status": "success", "nframes": annotation_session.nframes, "width": annotation_session.frame_width, "height": annotation_session.frame_height}

@app.post("/load_video_from_path")
async def load_video_from_path(payload: dict = Body(...)):
    """Load video from a disk file path (used by LBWDetection pipeline)"""
    global annotation_session
    
    video_path = payload.get("video_path")
    if not video_path:
        return {"error": "Missing video_path"}
    
    if not os.path.exists(video_path):
        return {"error": f"Video file not found: {video_path}"}
    
    try:
        # PRE-EXTRACT ALL FRAMES
        with annotation_session.preload_lock:
            annotation_session.frames, annotation_session.frame_width, annotation_session.frame_height = extract_frames_fast(video_path)
            annotation_session.nframes = len(annotation_session.frames)
            annotation_session.info = {i: {"x": -1, "y": -1, "confidence": 0.0} for i in range(annotation_session.nframes)}
            annotation_session.frameno = 0
            annotation_session.videopath = video_path
        
        print(f"✅ Loaded video from path: {video_path}")
        print(f"✅ Extracted {annotation_session.nframes} frames ({annotation_session.frame_width}x{annotation_session.frame_height})")
        return {
            "ok": True,
            "status": "success",
            "nframes": annotation_session.nframes,
            "width": annotation_session.frame_width,
            "height": annotation_session.frame_height
        }
    except Exception as e:
        print(f"❌ Failed to load video from path: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to load video: {str(e)}")

THUMB_W, THUMB_H = 320, 180
THUMB_BATCH_SIZE = 50

@app.websocket("/ws")
async def websocket(websocket: WebSocket):
    from utils.utils_for_imgLabel import show_image
    
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            cmd = data["cmd"]
            
            if cmd == "request_thumbnails":
                if annotation_session.nframes == 0:
                    await websocket.send_json({"type": "error", "message": "No video loaded"})
                    continue
                n = annotation_session.nframes
                total_batches = (n + THUMB_BATCH_SIZE - 1) // THUMB_BATCH_SIZE
                for batch_start in range(0, n, THUMB_BATCH_SIZE):
                    batch_end = min(batch_start + THUMB_BATCH_SIZE, n)
                    frames_batch = []
                    for i in range(batch_start, batch_end):
                        frame = annotation_session.frames[i].copy()
                        x = annotation_session.info[i]["x"]
                        y = annotation_session.info[i]["y"]
                        conf = annotation_session.info[i]["confidence"]
                        frame = show_image(frame, i, x, y, conf)
                        thumb = cv2.resize(frame, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
                        _, enc = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 60])
                        img_b64 = base64.b64encode(enc.tobytes()).decode()
                        frames_batch.append({
                            "frame_index": i,
                            "image": f"data:image/jpeg;base64,{img_b64}",
                            "label": annotation_session.info[i]
                        })
                    batch_idx = batch_start // THUMB_BATCH_SIZE
                    await websocket.send_json({
                        "type": "frame_batch",
                        "batch": batch_idx,
                        "total_batches": total_batches,
                        "frames": frames_batch
                    })
                await websocket.send_json({"type": "thumbnails_complete", "nframes": n})
            
            elif cmd == "goto_frame":
                frame_idx = max(0, min(annotation_session.nframes - 1, data["frame"]))
                annotation_session.frameno = frame_idx
                
                # Get current frame (BGR format)
                frame = annotation_session.frames[frame_idx].copy()
                x, y = annotation_session.info[frame_idx]["x"], annotation_session.info[frame_idx]["y"]

                # Pass BGR frame to show_image (no RGB conversion needed)
                frame = show_image(frame, frame_idx, x, y, annotation_session.info[frame_idx]["confidence"])

                # FAST JPEG encoding - BGR → JPEG directly for current frame
                _, img_encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                img_b64 = base64.b64encode(img_encoded.tobytes()).decode()

                # Build reference view on the last frame with all annotated points so far
                ref_frame_idx = max(0, annotation_session.nframes - 1)
                ref_frame = annotation_session.frames[ref_frame_idx].copy()
                for i, label in annotation_session.info.items():
                    lx, ly = label["x"], label["y"]
                    if lx == -1 or ly == -1:
                        continue
                    conf = label.get("confidence", 0.0)
                    # Draw each annotated point on the final frame
                    if conf == 0.5:
                        color = (0, 255, 255)  # yellow for unsure
                    else:
                        color = (0, 0, 255)    # red otherwise
                    cv2.circle(ref_frame, (int(lx), int(ly)), 5, color, -1)

                # Encode reference frame
                _, ref_encoded = cv2.imencode('.jpg', ref_frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                ref_b64 = base64.b64encode(ref_encoded.tobytes()).decode()

                await websocket.send_json({
                    "type": "frame",
                    "frame": frame_idx,
                    "image": f"data:image/jpeg;base64,{img_b64}",
                    "width": annotation_session.frame_width,
                    "height": annotation_session.frame_height,
                    "label": annotation_session.info[frame_idx],
                    "reference_frame": ref_frame_idx,
                    "reference_image": f"data:image/jpeg;base64,{ref_b64}",
                })
            
            elif cmd == "label":
                frame = data["frame"]
                annotation_session.info[frame]["x"] = int(data["x"])
                annotation_session.info[frame]["y"] = int(data["y"])
                annotation_session.info[frame]["confidence"] = float(data["confidence"])
                print(f"Label saved: frame {frame}, x:{data['x']}, y:{data['y']}, conf:{data['confidence']}")
    except Exception as e:
        print(f"WebSocket error: {e}")

@app.get("/dataframe")
async def get_dataframe():
    import pandas as pd
    if annotation_session.nframes == 0:
        return {"error": "No video uploaded"}
    
    # Filter only frames with valid annotations (cx != -1 and cy != -1)
    df_data = []
    for frame, label in annotation_session.info.items():
        # Skip frames with no annotation (default values are -1)
        if label["x"] != -1 and label["y"] != -1:
            df_data.append({
                "frame": frame + 1,  # Convert to 1-based frame numbering
                "cx": label["x"],
                "cy": label["y"],
                "method": "annotation"
            })
    
    if not df_data:
        return {"error": "No annotations found"}
    
    df = pd.DataFrame(df_data)
    # Ensure proper column order and types
    df = df[["frame", "cx", "cy", "method"]]
    df["frame"] = df["frame"].astype(int)
    df["cx"] = df["cx"].astype(float)
    df["cy"] = df["cy"].astype(float)
    return df.to_json(orient="records")

# ---- General Endpoints ----
@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_PATH}


@app.get("/auth-server/health")
async def auth_server_health(auth_client=Depends(get_auth_server_client)):
    """
    Calls the external Auth Server protected health endpoint to verify
    service authentication is working.

    Upstream endpoint: {AUTH_SERVER_BASE_URL}/api/auth/health
    """
    try:
        resp = await auth_client.get("/api/auth/health")
    except (AuthServerRequestError, ServiceTokenAcquisitionError) as e:
        raise HTTPException(status_code=502, detail=str(e))

    if resp.status_code >= 400:
        raise HTTPException(
            status_code=502,
            detail=f"Auth Server health check failed with HTTP {resp.status_code}",
        )

    # Best-effort JSON passthrough.
    try:
        return {"ok": True, "auth_server": resp.json()}
    except Exception:
        return {"ok": True, "auth_server_raw": resp.text}

@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    try:
        file_bytes = await file.read()

        if not file_bytes:
            raise HTTPException(
                status_code=400,
                detail="Empty file uploaded"
            )

        img_bgr = _decode_upload(file_bytes)

        if img_bgr is None:
            raise HTTPException(
                status_code=400,
                detail="Invalid image"
            )

        results = _run_inference(img_bgr)

        if not results:
            raise HTTPException(
                status_code=500,
                detail="Inference failed"
            )

        r = results[0]

        num_detections = len(r.boxes)

        if num_detections < 2:
            raise HTTPException(
                status_code=404,
                detail="Insufficient detections (need at least 2 for stump detection, found {})".format(num_detections)
            )

        annotated_bgr = r.plot()

        if annotated_bgr is None:
            raise HTTPException(
                status_code=500,
                detail="Annotation generation failed"
            )

        jpeg_bytes = _encode_jpeg(annotated_bgr)

        return StreamingResponse(
            io.BytesIO(jpeg_bytes),
            media_type="image/jpeg"
        )

    except HTTPException:
        raise

    except Exception as e:
        # unexpected internal exception
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )

# @app.post("/predict/image")
# async def predict_image(file: UploadFile = File(...)):
#     file_bytes = await file.read()
#     img_bgr = _decode_upload(file_bytes)

#     r = _run_inference(img_bgr)[0]
#     annotated_bgr = r.plot()
#     jpeg_bytes = _encode_jpeg(annotated_bgr)
#     return StreamingResponse(io.BytesIO(jpeg_bytes), media_type="image/jpeg")

@app.post("/predict/json", response_model=PredictResponse)
async def predict_json(file: UploadFile = File(...), include_image: bool = False):
    file_bytes = await file.read()
    img_bgr = _decode_upload(file_bytes)
    h, w = img_bgr.shape[:2]

    r = _run_inference(img_bgr)[0]
    boxes_out: List[Box] = []
    names = r.names

    if r.boxes is not None and len(r.boxes) > 0:
        b = r.boxes
        xyxy = b.xyxy.cpu().numpy()
        conf = b.conf.cpu().numpy()
        cls  = b.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
            boxes_out.append(Box(
                x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
                conf=float(c), cls=int(k), label=names.get(int(k), str(k))
            ))

    resp = PredictResponse(
        width=w, height=h,
        boxes=boxes_out,
        model=os.path.basename(MODEL_PATH),
        conf_threshold=CONF_THRESH,
        iou_threshold=IOU_THRESH,
        image_base64_jpeg=None
    )

    if include_image:
        annotated = r.plot()
        jpeg_bytes = _encode_jpeg(annotated)
        resp.image_base64_jpeg = base64.b64encode(jpeg_bytes).decode("utf-8")

    return resp

# ---- Dummy balltracking endpoint ----
# Accepts: multipart/form-data with fields:
#   replay: UploadFile (video)
#   stump: UploadFile (image/png or image/jpg)
#   meta: str (JSON string matching BallTrackMeta)
@app.post("/balltracking")
async def balltracking(
    replay: UploadFile = File(..., description="Replay video file"),
    stump: UploadFile = File(..., description="Stump detection result image (PNG/JPG)"),
    meta: str = Form(..., description="JSON metadata with batsmen_orientation, umpire_call"),# reviewer"),
    request: Request = None,
    background_tasks: BackgroundTasks = None,
):
    # Parse and validate metadata JSON
    try:
        meta_dict = json.loads(meta)
        meta_obj = BallTrackMeta(**meta_dict)
    except (json.JSONDecodeError, ValidationError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid meta JSON: {str(e)}")
    tracknet_model = request.app.state.tracknet_model
    session = request.app.state.tracknet_session
    input_name = request.app.state.tracknet_onnx_input_shape
    output_name = request.app.state.tracknet_onnx_output_shape
    # Prepare destination folder — one UUID directory holds all inputs and outputs
    request_id = str(uuid.uuid4())
    _ensure_dir(BALLTRACK_DIR)
    batch_dir = _ensure_dir(os.path.join(BALLTRACK_DIR, request_id))
    # Construct filenames, preserving original extensions when possible
    replay_ext = os.path.splitext(replay.filename or "")[1] or ".mp4"
    stump_ext  = os.path.splitext(stump.filename or "")[1] or ".png"

    replay_name = _safe_name(f"replay{replay_ext}")
    stump_name  = _safe_name(f"stump_detection_result{stump_ext}")
    meta_name   = "payload.json"

    replay_path = os.path.join(batch_dir, replay_name)
    stump_path  = os.path.join(batch_dir, stump_name)
    meta_path   = os.path.join(batch_dir, meta_name)

    # Save files
    await _save_uploadfile(replay_path, replay)
    await _save_uploadfile(stump_path, stump)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_obj.dict(), f, indent=2)

    print("[balltracking] payload:", meta_obj.dict(), flush=True)

    # Map JSON fields to run_drs_pipeline parameters
    batsman_side = True if meta_obj.batsmen_orientation.upper() == "RHB" else False
    umpiresCall  = 0 if meta_obj.umpire_call == "out" else 1
    # reviewer     = 1 if meta_obj.reviewer == "bowler" else 0 if meta_obj.reviewer == "batsman" else 2
    # reviewer = (1 if meta_obj.reviewer == "bowler"else 0 if meta_obj.reviewer =="batsman"else 2)

    print("Ball Tracking started 1")
    # Call the DRS pipeline
    try:
        # Lazy import so the server can start even if heavy pipeline deps are missing.
        from utils.runDRSPipeline import run_drs_pipeline
        print("Ball Tracking started 2")
        output_video_path, review_lapse_flag = await run_in_threadpool(
            run_drs_pipeline,
            input_video_path=replay_path,
            stump_img_path=stump_path,
            batsman_side=batsman_side,
            umpiresCall=umpiresCall,
            # reviewer= reviewer
            output_dir=batch_dir,
            model_loaded=tracknet_model,
            onnx_session=session,
            onnx_input_name=input_name,
            onnx_output_name=output_name
        )
    except ModuleNotFoundError as e:
        raise HTTPException(status_code=500, detail=f"Missing dependency for DRS pipeline: {getattr(e, 'name', str(e))}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DRS pipeline failed: {str(e)}")

    print("[balltracking] output_path:", output_video_path, flush=True)

    # Verify output video exists
    if not os.path.exists(output_video_path):
        raise HTTPException(status_code=500, detail=f"Output video not found at: {output_video_path}")

    # Schedule zip + upload to Backblaze B2 after response is sent
    background_tasks.add_task(upload_uuid_dir, batch_dir)

    # Prepare JSON metadata to include in response headers
    response_metadata = {
        "ok": True,
        "saved_dir": batch_dir,
        "files": {
            "replay": replay_name,
            "stump_detection_result": stump_name,
            "meta_json": meta_name,
        },
        "meta": meta_obj.dict(),
        "output_video": output_video_path,
    }

    # Return video file with JSON metadata in headers
    return FileResponse(
        path=output_video_path,
        media_type="video/mp4",
        filename=os.path.basename(output_video_path),
        background=background_tasks,
        headers={
            "X-Response-Metadata": json.dumps(response_metadata),
            "X-Review-Lapse-Flag": str(review_lapse_flag).lower(),
            "Content-Disposition": f'attachment; filename="{os.path.basename(output_video_path)}"'
        }
    )


# ==============================
# Global Exception Handlers
# ==============================

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "ok": False,
            "error": exc.detail,
            "path": str(request.url)
        }
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "ok": False,
            "error": "Validation error",
            "details": exc.errors(),
            "path": str(request.url)
        }
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    # Print full error in server logs
    traceback.print_exc()

    return JSONResponse(
        status_code=500,
        content={
            "ok": False,
            "error": "Internal server error",
            "message": str(exc),
            "path": str(request.url)
        }
    )

