import os
import base64
import time
from flask import Flask, request, render_template_string, jsonify, send_file
from dotenv import load_dotenv

load_dotenv()
REVIEW_TIMEOUT = int(os.getenv("REVIEW_TIMEOUT", "15"))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

app = Flask(__name__)

latest_image = None
review_result = None
selected_frame_index = None
input_video_path_global = None

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>DRS Review Panel</title>
</head>
<body style="text-align:center; font-family: Arial;">
    <h2>DRS Final Frame Review</h2>
    <div style="font-size:16px; margin-bottom:10px;">
        Current Time: <span id="currentTime"></span>
    </div>
    {% if image_data %}
        <img src="data:image/jpeg;base64,{{ image_data }}" width="720"/>
        <br><br>
        <button onclick="sendDecision('approve')" style="padding:15px;">Approve</button>
        <button onclick="sendDecision('reject')" style="padding:15px;">Reject</button>
    {% else %}
        <p>Waiting for frame from pipeline...</p>
    {% endif %}

    <script>
        function updateTime() {
            const now = new Date();
            const formatted = now.toLocaleString();
            document.getElementById("currentTime").textContent = formatted;
        }

        updateTime();

        function sendDecision(decision) {
            fetch("/decision", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ decision: decision })
            }).then(() => {

                if (decision === "reject") {
                    // Go to frame selection page
                    window.location.href = "/video_select";
                } else {
                    alert("Decision submitted!");
                    location.reload();
                }

            });
        }
        setTimeout(() => {
            location.reload();
        }, 1000);
    </script>
</body>
</html>
"""

VIDEO_TEMPLATE = """
<!DOCTYPE html>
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
    <source src="/video_stream" type="video/mp4">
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

    const fps = 30;  // 🔧 Adjust if needed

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

        fetch("/select_frame", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ frame_index: selectedFrame })
        }).then(() => {
            alert("Frame " + selectedFrame + " submitted.");
            window.location.href = "/";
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

@app.route("/", methods=["GET"])
def review_page():
    global latest_image
    encoded = None
    if latest_image:
        encoded = base64.b64encode(latest_image).decode("utf-8")
    return render_template_string(HTML_TEMPLATE, image_data=encoded)


@app.route("/review", methods=["POST"])
def receive_image():
    global latest_image, review_result, selected_frame_index
    review_result = None
    selected_frame_index = None   # ✅ add this
    latest_image = request.data
    return jsonify({"status": "image received"})


@app.route("/send_video_path", methods=["POST"])
def receive_video_path():
    global input_video_path_global
    input_video_path_global = request.json.get("video_path")
    return jsonify({"status": "video path stored"})


@app.route("/video_select")
def video_select_page():
    return render_template_string(VIDEO_TEMPLATE)


@app.route("/video_stream")
def video_stream():
    global input_video_path_global
    print("Original path:", input_video_path_global)

    if not input_video_path_global:
        return "No video path set", 400

    # Normalize path relative to project root
    normalized_path = os.path.normpath(
        os.path.join(PROJECT_ROOT, input_video_path_global)
    )

    print("Resolved path:", normalized_path)

    if not os.path.exists(normalized_path):
        return f"File not found: {normalized_path}", 404

    return send_file(normalized_path, mimetype="video/mp4")

@app.route("/select_frame", methods=["POST"])
def select_frame():
    global review_result, selected_frame_index
    selected_frame_index = request.json.get("frame_index") 
    review_result = "reject_with_frame"
    return jsonify({"status": "frame stored"})


@app.route("/decision", methods=["POST"])
def decision():
    global review_result
    review_result = request.json.get("decision")
    return jsonify({"status": "decision stored"})


@app.route("/get_decision", methods=["GET"])
def get_decision():
    return jsonify({
        "decision": review_result,
        "frame_index": selected_frame_index + 1
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5005)

