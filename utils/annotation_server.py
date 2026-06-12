import base64
import os
from typing import Optional

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from utils.annotation_server_state import annotation_state


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

router = APIRouter()


def _render_review_page(image_b64: Optional[str], completion_message: str = "") -> str:
    if image_b64:
        image_block = f"""
        <img src="data:image/jpeg;base64,{image_b64}" width="720"/>
        <br><br>
        <script>const a=new(window.AudioContext||window.webkitAudioContext)(),o=a.createOscillator(),g=a.createGain();o.type="sawtooth";o.connect(g);g.connect(a.destination);g.gain.value=.05;o.start();let h=1;setInterval(()=>o.frequency.value=h?h=650:900,150);a.resume();</script>
        <button onclick="sendDecision('approve')" style="padding:15px;">Approve</button>
        <button onclick="sendDecision('reject')" style="padding:15px;">Reject</button>
        """
    else:
        if completion_message:
            image_block = completion_message
        else:
            image_block = "<p>Waiting for frame from pipeline...</p>"

    return f"""<!DOCTYPE html>
<html>
<head>
    <title>Ball Detection Review Panel</title>
</head>
<body style="text-align:center; font-family: Arial;">
    <h2>Ball Detection Review</h2>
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

        // Check if annotations are completed and disable buttons if so
        function checkCompletionStatus() {{
            fetch("get_decision")
                .then(r => r.json())
                .then(data => {{
                    if (data.decision === "annotation_complete") {{
                        // Disable buttons and show completion message
                        const buttons = document.querySelectorAll('button');
                        buttons.forEach(btn => btn.disabled = true);
                        buttons.forEach(btn => btn.style.opacity = '0.5');
                        
                        // Add a restart button
                        const restartBtn = document.createElement('button');
                        restartBtn.textContent = 'Start New Annotation';
                        restartBtn.style.padding = '15px';
                        restartBtn.style.backgroundColor = '#007bff';
                        restartBtn.style.color = 'white';
                        restartBtn.style.border = 'none';
                        restartBtn.style.borderRadius = '4px';
                        restartBtn.onclick = () => location.reload();
                        document.body.appendChild(document.createElement('br'));
                        document.body.appendChild(restartBtn);
                    }}
                }})
                .catch(err => console.log('Status check failed:', err));
        }}

        // Check completion status on page load
        checkCompletionStatus();

        setTimeout(() => {{
            location.reload();
        }}, 3000);
    </script>
</body>
</html>
"""


VIDEO_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
    <title>Fast Video Annotator</title>
    <style>
        body { font-family: Arial; margin: 20px; }
        .annotator-canvas { border: 2px solid #333; cursor: crosshair; image-rendering: pixelated; }
        .controls { margin: 20px 0; }
        button { padding: 10px 20px; margin: 5px; font-size: 16px; }
        .primary-btn { background-color: #28a745; color: white; font-weight: bold; }
        #info { font-size: 20px; font-weight: bold; color: #0066cc; }
        #status { font-size: 14px; color: #666; margin-top: 10px; }
        #timeline { width: 100%; margin: 10px 0; cursor: pointer; }
    </style>
</head>
<body>
    <h1>🚀 Ball Detection Annotator</h1>
    <div id="status">Loading video from pipeline...</div>
    
    <!-- Two-canvas layout: left = current frame, right = last frame overview -->
    <div style="display: flex; gap: 20px; align-items: flex-start; margin-top: 10px;">
        <div>
            <h3>Current Frame (annotating)</h3>
            <canvas id="canvasCurrent" class="annotator-canvas" width="960" height="540"></canvas>
        </div>
        <div>
            <h3>Final Frame (all points overview)</h3>
            <canvas id="canvasFinal" class="annotator-canvas" width="960" height="540"></canvas>
        </div>
    </div>
    
    <div class="controls">
        <input type="range" id="timeline" min="0" max="0" value="0" style="display:none;">
    </div>
    <div class="controls">
        <button onclick="prevFrame()">⏮ Prev</button>
        <span id="frameInfo">Frame: 0 / 0</span>
        <button onclick="nextFrame()">Next ⏭</button>
        <button onclick="getDataframe()">📊 Preview Data</button>
    </div>
    
    <div class="controls">
        <button class="primary-btn" onclick="submitAnnotations()">✅ Submit Annotations</button>
    </div>
    
    <div id="info">Click on ball to label (L=1.0, R=0.5, M=0.0)</div>
    <pre id="dataframe" style="display:none; background:#f5f5f5; padding:10px; max-height:400px; overflow:auto;"></pre>
    <script>
        let ws = null;
        const canvasCurrent = document.getElementById('canvasCurrent');
        const ctxCurrent = canvasCurrent.getContext('2d');
        const canvasFinal = document.getElementById('canvasFinal');
        const ctxFinal = canvasFinal.getContext('2d');
        let currentFrame = 0, nframes = 0;
        let videoWidth = 0, videoHeight = 0;
        let frameImage = null;          // current frame full-res
        let frameImageFinal = null;     // last frame with all annotations
        let fullResFrame = -1;
        let thumbnailImages = {};
        let labels = {};
        let thumbnailsReady = false;
        let clickAnim = { x: -1, y: -1, radius: 0, confidence: 0, alpha: 0 };
        
        // Auto-load video on page load
        window.addEventListener('load', () => {
            loadVideoFromServer();
        });
        
        function updateStatus(msg) {
            document.getElementById('status').textContent = msg;
        }
        
        function loadVideoFromServer() {
            updateStatus('Connecting to annotation server...');
            
            // Get video path from server
            fetch('/annotation_server/get_video_path')
                .then(r => r.json())
                .then(data => {
                    if (data.error) {
                        updateStatus('❌ No video path configured: ' + data.error);
                        return;
                    }
                    const videoPath = data.video_path;
                    updateStatus(`📹 Loading video: ${videoPath}`);
                    loadVideoFromPath(videoPath);
                })
                .catch(err => {
                    updateStatus('❌ Failed to get video path: ' + err);
                });
        }
        
        function loadVideoFromPath(videoPath) {
            // Call endpoint to load video from disk path
            fetch('/load_video_from_path', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ video_path: videoPath })
            })
                .then(r => r.json())
                .then(data => {
                    if (data.error) {
                        updateStatus('❌ Failed to load video: ' + data.error);
                        return;
                    }
                    initializeWebSocket();
                    nframes = data.nframes;
                    videoWidth = data.width;
                    videoHeight = data.height;
                    document.getElementById('frameInfo').textContent = `Frame: 0 / ${nframes}`;
                    updateStatus(`📥 Loading ${nframes} thumbnails for timeline...`);
                    const timeline = document.getElementById('timeline');
                    timeline.max = Math.max(0, nframes - 1);
                    timeline.style.display = 'block';
                    const sendThumbRequest = () => {
                        if (ws && ws.readyState === WebSocket.OPEN) {
                            ws.send(JSON.stringify({ cmd: 'request_thumbnails' }));
                        }
                    };
                    if (ws.readyState === WebSocket.OPEN) sendThumbRequest();
                    else ws.addEventListener('open', sendThumbRequest);
                })
                .catch(err => {
                    updateStatus('❌ Error loading video: ' + err);
                });
        }
        
        function initializeWebSocket() {
            if (ws) ws.close();
            ws = new WebSocket(`ws://${location.host}/ws`);
            ws.onmessage = handleFrameMessage;
            ws.onerror = (err) => {
                updateStatus('⚠️ WebSocket error: ' + err);
            };
        }
        
        function handleFrameMessage(e) {
            const data = JSON.parse(e.data);
            if (data.type === 'frame') {
                videoWidth = data.width;
                videoHeight = data.height;
                // current frame image
                frameImage = new Image();
                frameImage.src = data.image;
                fullResFrame = data.frame;
                currentFrame = data.frame;
                labels[data.frame] = data.label;

                // reference (final) frame image with all annotations so far
                if (data.reference_image) {
                    frameImageFinal = new Image();
                    frameImageFinal.src = data.reference_image;
                }

                document.getElementById('frameInfo').textContent = `Frame: ${data.frame} / ${nframes}`;
                document.getElementById('timeline').value = data.frame;
                updateInfoLabel(data.label);
            } else if (data.type === 'frame_batch') {
                for (const f of data.frames) {
                    const img = new Image();
                    img.src = f.image;
                    thumbnailImages[f.frame_index] = img;
                    labels[f.frame_index] = f.label;
                }
            } else if (data.type === 'thumbnails_complete') {
                thumbnailsReady = true;
                updateStatus(`✅ Loaded ${data.nframes} frames. Use timeline or Prev/Next to navigate. Click to annotate!`);
                gotoFrame(0);
            } else if (data.type === 'error') {
                updateStatus('❌ ' + (data.message || 'Unknown error'));
            }
        }
        function updateInfoLabel(label) {
            if (label) {
                document.getElementById('info').textContent = 
                    `x: ${label.x}, y: ${label.y}, conf: ${label.confidence.toFixed(1)} (${videoWidth}x${videoHeight})`;
            } else {
                document.getElementById('info').textContent = `Frame ${currentFrame} (${videoWidth}x${videoHeight})`;
            }
        }
        
        canvasCurrent.addEventListener('mousedown', e => {
            const rect = canvasCurrent.getBoundingClientRect();
            const canvasX = e.clientX - rect.left;
            const canvasY = e.clientY - rect.top;
            const scaleX = videoWidth / canvasCurrent.width;
            const scaleY = videoHeight / canvasCurrent.height;
            let x = Math.floor(canvasX * scaleX);
            let y = Math.floor(canvasY * scaleY);
            
            let conf = 1.0;
            let isDelete = (e.button === 2);  // right-click = delete annotation
            if (isDelete) {
                // Clear annotation for this frame
                x = -1;
                y = -1;
                conf = 0.0;
            } else if (e.button === 1) {
                conf = 0.0;  // middle-click if needed
            }
            
            // Start click animation only for non-delete clicks
            if (!isDelete) {
                clickAnim.x = canvasX;
                clickAnim.y = canvasY;
                clickAnim.confidence = conf;
                clickAnim.radius = 8;
                clickAnim.alpha = 1.0;
            } else {
                // Immediately clear any existing animation
                clickAnim.alpha = 0;
            }
            
            // Update local label map so the left pointer disappears immediately on delete
            labels[currentFrame] = { x: x, y: y, confidence: conf };
            updateInfoLabel(labels[currentFrame]);

            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({
                    cmd: 'label',
                    frame: currentFrame,
                    x: x,
                    y: y,
                    confidence: conf
                }));
            }
            // Do NOT refresh frames here; right-side final frame will update on Next/Prev via gotoFrame.
        });
        
        canvasCurrent.addEventListener('contextmenu', e => e.preventDefault());
        
        function animate() {
            // Draw current frame on left canvas
            if (fullResFrame === currentFrame && frameImage && frameImage.complete) {
                ctxCurrent.drawImage(frameImage, 0, 0, canvasCurrent.width, canvasCurrent.height);
            } else if (thumbnailImages[currentFrame] && thumbnailImages[currentFrame].complete) {
                ctxCurrent.drawImage(thumbnailImages[currentFrame], 0, 0, canvasCurrent.width, canvasCurrent.height);
            }

            // Draw final-frame overview on right canvas
            if (frameImageFinal && frameImageFinal.complete) {
                ctxFinal.drawImage(frameImageFinal, 0, 0, canvasFinal.width, canvasFinal.height);
            }
            
            // Persistent pointer: show where the user clicked (annotation) for this frame
            const label = labels[currentFrame];
            if (label && label.x !== -1 && label.y !== -1 && videoWidth > 0 && videoHeight > 0) {
                const scaleX = canvasCurrent.width / videoWidth;
                const scaleY = canvasCurrent.height / videoHeight;
                const px = label.x * scaleX;
                const py = label.y * scaleY;
                ctxCurrent.save();
                if (label.confidence === 1.0) {
                    ctxCurrent.strokeStyle = '#ff4444';
                    ctxCurrent.fillStyle = 'rgba(255, 68, 68, 0.4)';
                } else if (label.confidence === 0.5) {
                    ctxCurrent.strokeStyle = '#ffaa00';
                    ctxCurrent.fillStyle = 'rgba(255, 170, 0, 0.4)';
                } else {
                    ctxCurrent.strokeStyle = '#888888';
                    ctxCurrent.fillStyle = 'rgba(136, 136, 136, 0.4)';
                }
                ctxCurrent.lineWidth = 2;
                ctxCurrent.beginPath();
                ctxCurrent.arc(px, py, 8, 0, Math.PI * 2);
                ctxCurrent.fill();
                ctxCurrent.stroke();
                ctxCurrent.beginPath();
                ctxCurrent.moveTo(px - 12, py);
                ctxCurrent.lineTo(px + 12, py);
                ctxCurrent.moveTo(px, py - 12);
                ctxCurrent.lineTo(px, py + 12);
                ctxCurrent.stroke();
                ctxCurrent.restore();
            }
            
            if (clickAnim.alpha > 0) {
                ctxCurrent.save();
                ctxCurrent.globalAlpha = clickAnim.alpha;
                
                if (clickAnim.confidence === 1.0) {
                    ctxCurrent.strokeStyle = '#ff4444';
                    ctxCurrent.lineWidth = 4;
                    ctxCurrent.shadowColor = '#ff4444';
                    ctxCurrent.shadowBlur = 15;
                } else if (clickAnim.confidence === 0.5) {
                    ctxCurrent.strokeStyle = '#ffaa00';
                    ctxCurrent.lineWidth = 3;
                    ctxCurrent.shadowColor = '#ffaa00';
                    ctxCurrent.shadowBlur = 10;
                }
                
                ctxCurrent.beginPath();
                ctxCurrent.arc(clickAnim.x, clickAnim.y, clickAnim.radius, 0, Math.PI * 2);
                ctxCurrent.stroke();
                ctxCurrent.restore();
                
                clickAnim.radius += 1.5;
                clickAnim.alpha -= 0.05;
            }
            requestAnimationFrame(animate);
        }
        animate();
        
        function gotoFrame(frame) {
            frame = Math.max(0, Math.min(nframes - 1, frame));
            currentFrame = frame;
            document.getElementById('timeline').value = frame;
            document.getElementById('frameInfo').textContent = `Frame: ${frame} / ${nframes}`;
            if (labels[frame]) updateInfoLabel(labels[frame]);
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ cmd: 'goto_frame', frame: frame }));
            }
        }
        
        function prevFrame() { gotoFrame(currentFrame - 1); }
        function nextFrame() { gotoFrame(currentFrame + 1); }
        
        document.getElementById('timeline').addEventListener('input', (e) => {
            const frame = parseInt(e.target.value);
            currentFrame = frame;
            document.getElementById('frameInfo').textContent = `Frame: ${frame} / ${nframes}`;
            if (labels[frame]) updateInfoLabel(labels[frame]);
        });
        document.getElementById('timeline').addEventListener('change', (e) => {
            gotoFrame(parseInt(e.target.value));
        });
        
        // Keyboard shortcuts: A = previous frame, D = next frame
        window.addEventListener('keydown', (e) => {
            const tag = e.target && e.target.tagName ? e.target.tagName.toUpperCase() : '';
            if (tag === 'INPUT' || tag === 'TEXTAREA') return;
            if (e.key === 'a' || e.key === 'A') {
                e.preventDefault();
                prevFrame();
            } else if (e.key === 'd' || e.key === 'D') {
                e.preventDefault();
                nextFrame();
            }
        });
        
        function getDataframe() {
            fetch('/dataframe')
                .then(r => r.json())
                .then(data => {
                    // data is already an array of records or error
                    let displayData;
                    if (Array.isArray(data)) {
                        // Filter and display valid annotations
                        displayData = data.filter(row => row.cx !== -1 && row.cy !== -1);
                        const total = data.length;
                        const valid = displayData.length;
                        const header = `📊 Dataframe Preview\nTotal frames: ${total}, Valid annotations: ${valid}\nFormat: ["frame", "cx", "cy", "method"]\n---\n`;
                        document.getElementById('dataframe').textContent = header + JSON.stringify(displayData, null, 2);
                    } else if (data.error) {
                        document.getElementById('dataframe').textContent = '❌ ' + data.error;
                    } else {
                        document.getElementById('dataframe').textContent = JSON.stringify(data, null, 2);
                    }
                    document.getElementById('dataframe').style.display = 'block';
                })
                .catch(err => {
                    document.getElementById('dataframe').textContent = '❌ Error: ' + err;
                    document.getElementById('dataframe').style.display = 'block';
                });
        }
        
        function submitAnnotations() {
            updateStatus('📤 Submitting annotations...');
            fetch('/dataframe')
                .then(r => r.json())
                .then(data => {
                    // Parse dataframe JSON
                    let annotations = data;
                    if (typeof data === 'string') {
                        annotations = JSON.parse(data);
                    }
                    
                    // Validate and filter: exclude frames with cx == -1 or cy == -1
                    if (!Array.isArray(annotations)) {
                        throw new Error('Invalid dataframe format');
                    }
                    
                    const filtered = annotations.filter(row => 
                        row.cx !== -1 && row.cy !== -1 && 
                        row.frame !== undefined && row.frame !== null
                    );
                    
                    if (filtered.length === 0) {
                        updateStatus('❌ No valid annotations (all frames have cx or cy == -1)');
                        return;
                    }
                    
                    console.log(`Submitting ${filtered.length} valid annotations (out of ${annotations.length} total)`);
                    
                    return fetch('/annotation_server/submit_annotations', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ annotations: filtered })
                    });
                })
                .then(r => r.json())
                .then(data => {
                    if (data.ok) {
                        updateStatus(`✅ Annotations submitted! Valid frames: ${data.valid_annotations}/${data.total_frames_received}`);
                        alert(`Submitted ${data.valid_annotations} valid annotations (format: ${data.columns_matched.join(', ')})`);
                        // Redirect back to review page after successful submission
                        window.location.href = '/annotation_server/';
                    } else {
                        updateStatus('❌ ' + (data.error || data.detail || 'Submission failed'));
                    }
                })
                .catch(err => {
                    updateStatus('❌ Error submitting: ' + err);
                    console.error(err);
                });
        }
    </script>

</body>
</html>
"""


@router.get("/", response_class=HTMLResponse)
def review_page():
    snap = annotation_state.snapshot()
    image = snap["latest_image"]
    decision = snap["decision"]

    # Check if annotations are completed
    if decision == "annotation_complete":
        encoded = None  # Don't show the old image
        completion_message = "<p style='color: green; font-size: 18px; font-weight: bold;'>✅ Annotations completed successfully!</p><p>The pipeline has received your corrections.</p>"
    else:
        encoded = base64.b64encode(image).decode("utf-8") if image else None
        completion_message = ""

    return HTMLResponse(_render_review_page(encoded, completion_message))


@router.post("/review")
def receive_image(body: bytes = Body(...)):
    annotation_state.start_review(body)
    return JSONResponse({"status": "image received"})


@router.post("/send_video_path")
def receive_video_path(payload: dict = Body(...)):
    video_path = payload.get("video_path")
    if not video_path or not isinstance(video_path, str):
        raise HTTPException(status_code=400, detail="Missing or invalid 'video_path'")
    annotation_state.set_video_path(video_path)
    return JSONResponse({"status": "video path stored"})


@router.get("/video_select", response_class=HTMLResponse)
def video_select_page():
    return HTMLResponse(VIDEO_TEMPLATE)


@router.get("/video_stream")
def video_stream():
    snap = annotation_state.snapshot()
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
    annotation_state.set_selected_frame(frame_index)
    return JSONResponse({"status": "frame stored"})


@router.post("/decision")
def decision(payload: dict = Body(...)):
    dec = payload.get("decision")
    if dec not in ("approve", "reject", None):
        raise HTTPException(status_code=400, detail="Invalid decision")
    annotation_state.set_decision(dec)
    return JSONResponse({"status": "decision stored"})


@router.get("/get_decision")
def get_decision():
    snap = annotation_state.snapshot()
    selected = snap["selected_frame_index"]
    return JSONResponse(
        {
            "decision": snap["decision"],
            "frame_index": (selected + 1) if isinstance(selected, int) else None,
        }
    )


@router.get("/get_video_path")
def get_video_path():
    """Retrieve the configured video path for annotation"""
    snap = annotation_state.snapshot()
    video_path = snap["input_video_path"]
    if not video_path:
        return JSONResponse({"error": "No video path configured"}, status_code=400)
    return JSONResponse({"video_path": video_path, "ok": True})


@router.get("/get_annotated_dataframe")
def get_annotated_dataframe():
    """Retrieve the annotated dataframe in format matching ball_detections_df"""
    import pandas as pd
    
    snap = annotation_state.snapshot()
    annotated_json = snap.get("annotated_df")
    
    if not annotated_json:
        return JSONResponse({
            "error": "No annotated dataframe available",
            "status": "annotation_pending"
        }, status_code=400)
    
    try:
        # Parse JSON and reconstruct DataFrame
        df = pd.read_json(annotated_json, orient="records")
        
        # Validate format: must have [frame, cx, cy, method]
        required_cols = ["frame", "cx", "cy", "method"]
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"Invalid dataframe columns: {df.columns.tolist()}")
        
        # Filter out any frames with -1 values (shouldn't happen, but safety check)
        df = df[(df["cx"] != -1) & (df["cy"] != -1)].copy()
        
        if len(df) == 0:
            return JSONResponse({
                "error": "No valid annotations (all frames have cx or cy == -1)",
                "status": "validation_failed"
            }, status_code=400)
        
        return JSONResponse({
            "ok": True,
            "data": df.to_dict(orient="records"),
            "count": len(df),
            "columns": required_cols,
            "status": "success"
        })
    except Exception as e:
        return JSONResponse({
            "error": f"Failed to retrieve annotated dataframe: {str(e)}",
            "status": "error"
        }, status_code=500)


@router.post("/submit_annotations")
def submit_annotations(payload: dict = Body(...)):
    """Receive annotated dataframe from client and signal completion"""
    import pandas as pd
    
    annotations = payload.get("annotations")
    if not annotations:
        raise HTTPException(status_code=400, detail="Missing annotations data")
    
    # Validate dataframe format matches ball_detections_df
    try:
        df = pd.DataFrame(annotations)
        
        # Ensure required columns
        required_cols = ["frame", "cx", "cy", "method"]
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"Missing required columns. Expected: {required_cols}")
        
        # Filter out frames with invalid annotations (cx == -1 or cy == -1)
        df_filtered = df[(df["cx"] != -1) & (df["cy"] != -1)].copy()
        
        if len(df_filtered) == 0:
            raise ValueError("No valid annotations found (all frames have cx or cy == -1)")
        
        # Ensure proper types and column order
        df_filtered["frame"] = df_filtered["frame"].astype(int) - 1 # Convert to 0-based index
        df_filtered["cx"] = df_filtered["cx"].astype(float)
        df_filtered["cy"] = df_filtered["cy"].astype(float)
        df_filtered["method"] = df_filtered["method"].astype(str)
        
        # Enforce column order: [frame, cx, cy, method]
        df_filtered = df_filtered[["frame", "cx", "cy", "method"]]
        
        # CRITICAL: Store dataframe BEFORE setting decision to prevent race condition
        # If decision is checked before dataframe is stored, Phase 2 gets None
        try:
            annotation_state.set_annotated_df(df_filtered.to_json(orient="records"))
        finally:
            # Always set decision to prevent deadlock, even if set_annotated_df fails
            annotation_state.set_decision("annotation_complete")
        
        print(f"✅ Received {len(annotations)} annotated frames")
        print(f"✅ Valid annotations (cx != -1 and cy != -1): {len(df_filtered)} frames")
        print(f"Format validation: {required_cols}")
        
        return JSONResponse({
            "ok": True, 
            "status": "Annotations received and validated",
            "total_frames_received": len(annotations),
            "valid_annotations": len(df_filtered),
            "columns_matched": required_cols
        })
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Data validation error: {str(e)}")

