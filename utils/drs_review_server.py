import base64
import os
from typing import Optional

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from utils.review_server_state import review_state


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

router = APIRouter()


def _render_review_page(image_b64: Optional[str]) -> str:
    if image_b64:
        image_block = f"""
        <img src="data:image/jpeg;base64,{image_b64}" width="720"/>
        <br><br>
        <button onclick="sendDecision('approve')" style="padding:15px;">Approve</button>
        <button onclick="sendDecision('reject')" style="padding:15px;">Reject</button>
        """
    else:
        image_block = "<p>Waiting for frame from pipeline...</p>"

    return f"""<!DOCTYPE html>
<html>
<head>
    <title>DRS Review Panel</title>
</head>
<body style="text-align:center; font-family: Arial;">
    <h2>DRS Final Frame Review</h2>
    <div style="font-size:16px; margin-bottom:10px;">
        Current Time: <span id="currentTime"></span>
    </div>
    {image_block}

    <script>
        function updateTime() {{
            const now = new Date();
            const formatted = now.toLocaleString();
            document.getElementById("currentTime").textContent = formatted;
        }}

        updateTime();

        function sendDecision(decision) {{
            fetch("decision", {{
                method: "POST",
                headers: {{ "Content-Type": "application/json" }},
                body: JSON.stringify({{ decision: decision }})
            }}).then(() => {{
                if (decision === "reject") {{
                    window.location.href = "video_select";
                }} else {{
                    alert("Decision submitted!");
                    location.reload();
                }}
            }});
        }}

        setTimeout(() => {{
            location.reload();
        }}, 1000);
    </script>
</body>
</html>
"""


VIDEO_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Video Frame Viewer</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            text-align: center;
            background: #111;
            color: white;
        }
        video {
            width: 80%;
            margin-top: 20px;
            border: 2px solid #444;
        }
        .controls {
            margin-top: 15px;
        }
        button {
            padding: 8px 12px;
            margin: 5px;
            font-size: 14px;
            cursor: pointer;
        }
        input {
            padding: 6px;
            width: 80px;
            text-align: center;
        }
        .frame-info {
            margin-top: 10px;
            font-size: 18px;
        }
        .submit-btn {
            margin-top: 20px;
            padding: 10px 20px;
            font-size: 16px;
            background: #28a745;
            color: white;
            border: none;
        }
    </style>
</head>
<body>

<h2>Video Frame Viewer</h2>

<video id="video" controls>
    <source src="video_stream" type="video/mp4">
    Your browser does not support video.
</video>

<div class="frame-info">
    Frame: <span id="currentFrame">0</span> /
    <span id="totalFrames">0</span>
</div>

<div class="controls">
    <button onclick="stepFrame(-10)">⏪ -10</button>
    <button onclick="stepFrame(-1)">⬅ Prev</button>
    <button onclick="stepFrame(1)">Next ➡</button>
    <button onclick="stepFrame(10)">+10 ⏩</button>
</div>

<div class="controls">
    Jump to Frame:
    <input type="number" id="frameInput" min="0">
    <button onclick="jumpToFrame()">Go</button>
</div>

<button class="submit-btn" onclick="submitFrame()">Submit Selected Frame</button>

<script>
    const video = document.getElementById("video");
    const currentFrameSpan = document.getElementById("currentFrame");
    const totalFramesSpan = document.getElementById("totalFrames");
    const frameInput = document.getElementById("frameInput");

    const fps = 30;  // Adjust if needed

    function updateFrameDisplay() {
        const currentFrame = Math.floor(video.currentTime * fps);
        currentFrameSpan.textContent = currentFrame;
    }

    video.addEventListener("loadedmetadata", () => {
        const totalFrames = Math.floor(video.duration * fps);
        totalFramesSpan.textContent = totalFrames;
        frameInput.max = totalFrames;
    });

    video.addEventListener("timeupdate", updateFrameDisplay);

    function stepFrame(step) {
        video.pause();
        const frameTime = 1 / fps;
        video.currentTime += step * frameTime;
    }

    function jumpToFrame() {
        video.pause();
        const frameNumber = parseInt(frameInput.value);
        if (!isNaN(frameNumber)) {
            video.currentTime = frameNumber / fps;
        }
    }

    function submitFrame() {
        video.pause();
        const selectedFrame = Math.floor(video.currentTime * fps);

        fetch("select_frame", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ frame_index: selectedFrame })
        }).then(() => {
            alert("Frame " + selectedFrame + " submitted.");
            window.location.href = ".";
        });
    }

    document.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") stepFrame(1);
        if (e.key === "ArrowLeft") stepFrame(-1);
    });
</script>

</body>
</html>
"""


@router.get("/", response_class=HTMLResponse)
def review_page():
    snap = review_state.snapshot()
    image = snap["latest_image"]
    encoded = base64.b64encode(image).decode("utf-8") if image else None
    return HTMLResponse(_render_review_page(encoded))


@router.post("/review")
def receive_image(body: bytes = Body(...)):
    review_state.start_review(body)
    return JSONResponse({"status": "image received"})


@router.post("/send_video_path")
def receive_video_path(payload: dict = Body(...)):
    video_path = payload.get("video_path")
    if not video_path or not isinstance(video_path, str):
        raise HTTPException(status_code=400, detail="Missing or invalid 'video_path'")
    review_state.set_video_path(video_path)
    return JSONResponse({"status": "video path stored"})


@router.get("/video_select", response_class=HTMLResponse)
def video_select_page():
    return HTMLResponse(VIDEO_TEMPLATE)


@router.get("/video_stream")
def video_stream():
    snap = review_state.snapshot()
    video_path = snap["input_video_path"]
    if not video_path:
        raise HTTPException(status_code=400, detail="No video path set")

    resolved_path = video_path
    if not os.path.isabs(resolved_path):
        resolved_path = os.path.normpath(os.path.join(PROJECT_ROOT, resolved_path))

    if not os.path.exists(resolved_path):
        raise HTTPException(status_code=404, detail=f"File not found: {resolved_path}")

    return FileResponse(resolved_path, media_type="video/mp4", filename=os.path.basename(resolved_path))


@router.post("/select_frame")
def select_frame(payload: dict = Body(...)):
    frame_index = payload.get("frame_index")
    if frame_index is None or not isinstance(frame_index, int):
        raise HTTPException(status_code=400, detail="Missing or invalid 'frame_index'")
    review_state.set_selected_frame(frame_index)
    return JSONResponse({"status": "frame stored"})


@router.post("/decision")
def decision(payload: dict = Body(...)):
    dec = payload.get("decision")
    if dec not in ("approve", "reject", None):
        raise HTTPException(status_code=400, detail="Invalid decision")
    review_state.set_decision(dec)
    return JSONResponse({"status": "decision stored"})


@router.get("/get_decision")
def get_decision():
    snap = review_state.snapshot()
    selected = snap["selected_frame_index"]
    return JSONResponse(
        {
            "decision": snap["decision"],
            "frame_index": (selected + 1) if isinstance(selected, int) else None,
        }
    )

