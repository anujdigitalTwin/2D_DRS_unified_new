import os
import base64
import time
from flask import Flask, request, render_template_string, jsonify
from dotenv import load_dotenv

load_dotenv()
REVIEW_TIMEOUT = int(os.getenv("REVIEW_TIMEOUT", "15"))

app = Flask(__name__)

latest_image = None
review_result = None

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>DRS Review Panel</title>
</head>
<body style="text-align:center; font-family: Arial;">
    <h2>DRS Final Frame Review</h2>
    {% if image_data %}
        <img src="data:image/jpeg;base64,{{ image_data }}" width="720"/>
        <br><br>
        <button onclick="sendDecision('approve')" style="padding:15px;">Approve</button>
        <button onclick="sendDecision('reject')" style="padding:15px;">Reject</button>
    {% else %}
        <p>Waiting for frame from pipeline...</p>
    {% endif %}

    <script>
        function sendDecision(decision) {
            fetch("/decision", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ decision: decision })
            }).then(response => {
                alert("Decision submitted!");
            });
        }

        setTimeout(() => {
            location.reload();
        }, 3000);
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

@app.route("/video_select")
def video_select():
    return render_template_string(VIDEO_TEMPLATE)

@app.route("/video_stream")
def video_stream():
    return send_file(input_video_path_global)

@app.route("/select_frame", methods=["POST"])
def select_frame():
    global review_result, selected_frame_index
    selected_frame_index = request.json.get("frame_index")
    review_result = "reject_with_frame"
    return jsonify({"status": "frame stored"})



@app.route("/", methods=["GET"])
def home():
    global latest_image
    encoded = None
    if latest_image:
        encoded = base64.b64encode(latest_image).decode("utf-8")
    return render_template_string(HTML_TEMPLATE, image_data=encoded)


@app.route("/review", methods=["POST"])
def receive_image():
    global latest_image, review_result
    review_result = None
    latest_image = request.data
    return jsonify({"status": "image received"})


@app.route("/decision", methods=["POST"])
def decision():
    global review_result
    review_result = request.json.get("decision")
    return jsonify({"status": "decision stored"})


@app.route("/get_decision")
def get_decision():
    return jsonify({
        "decision": review_result,
        "frame_index": selected_frame_index
    })
#    global review_result
#    return jsonify({"decision": review_result})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5005)
