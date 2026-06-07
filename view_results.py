import os
import json
from flask import Flask, render_template_string, request, url_for, send_from_directory, jsonify
import cv2
import numpy as np
from pathlib import Path

# ---- Setup ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "input")
OUTPUTS_DIR = os.path.join(BASE_DIR, "output_all")

app = Flask(__name__)

# ---- HTML Template ----
HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <title>DRS Video Viewer</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            background: #F4F4F4;
            margin: 0;
            padding: 0;
            text-align: center;
        }
        /* --- Header Bar --- */
        header {
            background: #111;
            color: white;
            padding: 10px 20px;
            font-size: 1.1em;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
            position: sticky;
            top: 0;
            z-index: 10;
        }
        header .section {
            display: flex;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
        }
        select {
            padding: 6px 10px;
            border-radius: 4px;
            border: none;
            font-size: 0.95em;
        }
        button {
            background: #0078FF;
            color: white;
            border: none;
            padding: 8px 16px;
            border-radius: 5px;
            cursor: pointer;
            font-size: 0.9em;
        }
        button:hover {
            background: #005FCC;
        }
        .case-title {
            font-weight: bold;
            color: #FFD700;
            font-size: 1em;
        }
        /* --- Content Layout --- */
        .container {
            padding: 20px;
        }
        .debug-layout {
            display: flex;
            align-items: flex-start;
            gap: 24px;
        }
        .debug-left {
            flex: 0 0 38%;
            max-width: 38%;
            position: sticky;
            top: 90px;
        }
        .debug-right {
            flex: 1;
            min-width: 0;
        }
        .video-pair {
            display: flex;
            justify-content: center;
            align-items: flex-start;
            gap: 20px;
            flex-wrap: wrap;
            margin-bottom: 20px;
        }
        .video-box {
            width: 100%;
        }
        .model-grid {
            display: grid;
            grid-template-columns: repeat(1, minmax(0, 1fr));
            gap: 20px;
            margin-bottom: 20px;
        }
        .model-box {
            background: white;
            border-radius: 8px;
            padding: 10px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
        }
        .model-header {
            background: #333;
            color: white;
            padding: 8px;
            border-radius: 4px;
            margin-bottom: 10px;
            font-weight: bold;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
        }
        .model-header .model-name {
            font-size: 1.1em;
            text-transform: uppercase;
        }
        .model-header .detection-percent {
            font-size: 0.9em;
            background: #0078FF;
            padding: 2px 6px;
            border-radius: 3px;
        }
        .model-header .time-taken {
            font-size: 0.9em;
            background: #0078FF;
            padding: 2px 6px;
            border-radius: 3px;
        }
        .frame-summary {
            margin-bottom: 10px;
            overflow: hidden;
            border-radius: 8px;
            border: 1px solid #e2e8f0;
            background: #fafcff;
        }
        .frame-summary table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.92em;
        }
        .frame-summary th,
        .frame-summary td {
            text-align: left;
            padding: 8px 10px;
            border-bottom: 1px solid #edf2f7;
            vertical-align: top;
        }
        .frame-summary th {
            width: 28%;
            background: #eef4ff;
            color: #173b75;
            font-weight: 700;
        }
        .frame-summary td {
            color: #23395d;
        }
        .frame-summary tr:last-child th,
        .frame-summary tr:last-child td {
            border-bottom: none;
        }
        .chip {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 6px 8px;
            border-radius: 999px;
            font-size: 0.88em;
            font-weight: 600;
            background: #eef4ff;
            color: #173b75;
            border: 1px solid #cddcff;
        }
        .chip-good {
            background: #e8fff3;
            color: #137a3b;
            border-color: #b6efcf;
        }
        .chip-warn {
            background: #fff7e6;
            color: #9a6500;
            border-color: #ffd98d;
        }
        .chip-bad {
            background: #ffeaea;
            color: #a71d2a;
            border-color: #ffc7cc;
        }
        .info-card {
            margin-top: 10px;
            background: #f7f9fc;
            border: 1px solid #dde6f3;
            border-radius: 8px;
            padding: 10px;
            text-align: left;
        }
        .info-label {
            font-size: 0.92em;
            font-weight: bold;
            color: #1f3a5f;
            margin-bottom: 6px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .annotated-image {
            width: 100%;
            max-height: 240px;
            object-fit: contain;
            border-radius: 6px;
            background: #000;
        }
        .log-card {
            margin-top: 10px;
            background: #111827;
            color: #eff6ff;
            padding: 10px;
            border-radius: 8px;
            text-align: left;
            font-family: monospace;
            white-space: pre-wrap;
            max-height: 260px;
            overflow: auto;
        }
        .video-label {
            margin: 6px 0;
            font-weight: bold;
        }
        /* --- Consistent Video Height --- */
        video {
            width: 100%;
            height: 50vh;
            object-fit: contain;
            border-radius: 8px;
            background: #000;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3);
        }
        .logs {
            background: #222;
            color: #eee;
            padding: 10px;
            border-radius: 8px;
            max-height: 300px;
            overflow-y: auto;
            width: 90%;
            margin: 0 auto;
            text-align: left;
            white-space: pre-wrap;
            font-family: monospace;
        }
        .input-video-section {
            margin-bottom: 30px;
        }
        .player-controls {
            display: flex;
            justify-content: center;
            gap: 8px;
            margin-top: 8px;
        }
        .player-controls button {
            padding: 6px 10px;
            font-size: 0.9em;
            border-radius: 6px;
        }
        .frame-counter {
            font-size: 0.92em;
            color: #23395d;
            font-weight: 600;
            margin-top: 6px;
        }
        .section-title {
            font-size: 1.2em;
            font-weight: bold;
            color: #333;
            margin: 20px 0 10px 0;
            border-bottom: 2px solid #0078FF;
            padding-bottom: 5px;
        }
        /* MOBILE: SINGLE COLUMN */
        @media (max-width: 1100px) {
            .debug-layout {
                flex-direction: column;
            }
            .debug-left {
                position: static;
                max-width: 100%;
                flex-basis: auto;
            }
        }
        @media (max-width: 768px) {
            .model-grid {
                grid-template-columns: 1fr;
            }
            video {
                height: 40vh;
            }
        }
    </style>
</head>
<body>
    <header>
        <div class="section">
            ⚡ DRS Results Viewer
        </div>

        {% if selected_run %}
        <div class="section case-title">
            Run: {{ selected_run }} | Case {{ current_case['num'] }}
        </div>
        {% endif %}

        {% if time_stats and time_stats['overall_avg'] %}
        <div class="section">
            Avg Time (run): {{ "%.3f"|format(time_stats['overall_avg']) }}s
        </div>
        {% endif %}

        <div class="section">
            <form method="get" action="/" style="margin:0;">
                <label for="run">Run:</label>
                <select name="run" id="run" onchange="this.form.submit()">
                    {% for run_folder in runs %}
                    <option value="{{ run_folder }}" {% if run_folder==selected_run %}selected{% endif %}>
                        {{ run_folder }}
                    </option>
                    {% endfor %}
                </select>
            </form>
            {% if selected_run %}
            {% if prev_case %}
            <a href="{{ url_for('show_case', run_folder=selected_run, case_num=prev_case) }}">
                <button>&laquo; Prev</button>
            </a>
            {% endif %}
            {% if next_case %}
            <a href="{{ url_for('show_case', run_folder=selected_run, case_num=next_case) }}">
                <button>Next &raquo;</button>
            </a>
            {% endif %}
            {% endif %}
        </div>
    </header>

    <div class="container">
        {% if selected_run %}
        <div class="debug-layout">
            <div class="debug-left">
                {% if current_case['input_video'] %}
                <div class="input-video-section">
                    <div class="section-title">Original Input Video</div>
                    <div class="video-pair">
                        <div class="video-box">
                            <video id="input-video" controls autoplay muted loop playsinline>
                                <source src="{{ url_for('serve_file', path=current_case['input_video']) }}" type="video/mp4">
                            </video>
                            <div class="player-controls">
                                <button type="button" onclick="stepVideo(-1)">◀ Frame Back</button>
                                <button type="button" onclick="stepVideo(1)">Frame Forward ▶</button>
                                <button type="button" onclick="jumpToFrame(0)">Start</button>
                                <button type="button" onclick="jumpToFrame('last')">End</button>
                            </div>
                            <div class="frame-counter" id="input-frame-counter">Frame 0 / 0</div>
                        </div>
                    </div>
                </div>
                {% endif %}
            </div>

            <div class="debug-right">
                {% if current_case['model_outputs'] %}
                <div class="section-title">Model Comparisons</div>
                <div class="model-grid">
                    {% for model_name, model_data in current_case['model_outputs'].items() %}
                    <div class="model-box">
                        <div class="model-header">
                            <span class="model-name">{{ model_name }}</span>
                            <span class="detection-percent">{{ model_data['detection_percent'] is not none and "%.1f"|format(model_data['detection_percent']) or "N/A" }}%</span>
                            <span class="time-taken">{{ model_data['time_taken'] is not none and "%.3f"|format(model_data['time_taken']) or "N/A" }}s</span>
                        </div>

                        {% if model_data['video'] %}
                        <video controls autoplay muted loop playsinline>
                            <source src="{{ url_for('serve_file', path=model_data['video_path']) }}" type="video/mp4">
                        </video>

                        <div class="frame-summary" style="margin-top:10px;">
                            <table>
                                <tbody>
                                    {% if model_data['DETECTED_PITCH_FRAME'] is not none or model_data['ACTUAL_PITCH_FRAME'] is not none %}
                                    <tr>
                                        <th>Pitch</th>
                                        <td>Detected: {{ model_data['DETECTED_PITCH_FRAME'] if model_data['DETECTED_PITCH_FRAME'] is not none else 'N/A' }} &nbsp;|&nbsp; Actual: {{ model_data['ACTUAL_PITCH_FRAME'] if model_data['ACTUAL_PITCH_FRAME'] is not none else 'N/A' }} &nbsp;|&nbsp; Match: <span class="{{ 'chip-good' if model_data['CORRECT_PITCH_FRAME'] is true else 'chip-bad' if model_data['CORRECT_PITCH_FRAME'] is false else '' }}">{{ model_data['CORRECT_PITCH_FRAME'] if model_data['CORRECT_PITCH_FRAME'] is not none else 'N/A' }}</span>{% if model_data['pitch_deviation'] is not none %} &nbsp;|&nbsp; Deviation: <span class="{{ 'chip-good' if model_data['pitch_deviation'] == 0 else 'chip-warn' }}">{{ model_data['pitch_deviation'] }} frame{% if model_data['pitch_deviation'] != 1 %}s{% endif %}</span>{% endif %}</td>
                                    </tr>
                                    {% endif %}
                                    {% if model_data['DETECTED_IMPACT_FRAME'] is not none or model_data['ACTUAL_IMPACT_FRAME'] is not none %}
                                    <tr>
                                        <th>Impact</th>
                                        <td>Detected: {{ model_data['DETECTED_IMPACT_FRAME'] if model_data['DETECTED_IMPACT_FRAME'] is not none else 'N/A' }} &nbsp;|&nbsp; Actual: {{ model_data['ACTUAL_IMPACT_FRAME'] if model_data['ACTUAL_IMPACT_FRAME'] is not none else 'N/A' }} &nbsp;|&nbsp; Match: <span class="{{ 'chip-good' if model_data['CORRECT_IMPACT_FRAME'] is true else 'chip-bad' if model_data['CORRECT_IMPACT_FRAME'] is false else '' }}">{{ model_data['CORRECT_IMPACT_FRAME'] if model_data['CORRECT_IMPACT_FRAME'] is not none else 'N/A' }}</span>{% if model_data['impact_deviation'] is not none %} &nbsp;|&nbsp; Deviation: <span class="{{ 'chip-good' if model_data['impact_deviation'] == 0 else 'chip-warn' }}">{{ model_data['impact_deviation'] }} frame{% if model_data['impact_deviation'] != 1 %}s{% endif %}</span>{% endif %}</td>
                                    </tr>
                                    {% endif %}
                                    {% if model_data['FULL_TOSS_FLAG'] is not none or model_data['ACTUAL_FULL_TOSS_FLAG'] is not none %}
                                    <tr>
                                        <th>Full Toss</th>
                                        <td>Detected: <span class="{{ 'chip-good' if model_data['FULL_TOSS_FLAG'] is true else 'chip-bad' if model_data['FULL_TOSS_FLAG'] is false else '' }}">{{ 'Yes' if model_data['FULL_TOSS_FLAG'] is true else 'No' if model_data['FULL_TOSS_FLAG'] is false else 'N/A' }}</span> &nbsp;|&nbsp; Actual: <span class="{{ 'chip-good' if model_data['ACTUAL_FULL_TOSS_FLAG'] is true else 'chip-bad' if model_data['ACTUAL_FULL_TOSS_FLAG'] is false else '' }}">{{ 'Yes' if model_data['ACTUAL_FULL_TOSS_FLAG'] is true else 'No' if model_data['ACTUAL_FULL_TOSS_FLAG'] is false else 'N/A' }}</span> &nbsp;|&nbsp; Match: <span class="{{ 'chip-good' if model_data['CORRECT_FULL_TOSS_FLAG'] is true else 'chip-bad' if model_data['CORRECT_FULL_TOSS_FLAG'] is false else '' }}">{{ 'Yes' if model_data['CORRECT_FULL_TOSS_FLAG'] is true else 'No' if model_data['CORRECT_FULL_TOSS_FLAG'] is false else 'N/A' }}</span></td>
                                    </tr>
                                    {% endif %}
                                </tbody>
                            </table>
                        </div>

                        {% if model_data['metadata_log_content'] %}
                        <div class="info-card">
                            <div class="info-label">Metadata log (metadata.json)</div>
                            <div class="log-card">{{ model_data['metadata_log_content'] }}</div>
                        </div>
                        {% endif %}

                        {% if model_data['annotated_image_path'] and model_data['annotated_image_path'] %}
                        <div class="info-card">
                            <div class="info-label">Annotated image</div>
                            <img class="annotated-image" src="{{ url_for('serve_file', path=model_data['annotated_image_path']) }}" alt="Annotated image for {{ model_name }}">
                        </div>
                        {% endif %}
                        {% else %}
                        <div style="background:#ddd;padding:20px;border-radius:4px;">
                            ⚠️ Video not available
                            {% if model_data['error'] %}
                            <br><small>{{ model_data['error'] }}</small>
                            {% endif %}
                        </div>
                        {% endif %}
                    </div>
                    {% endfor %}
                </div>
                {% endif %}

                {% if current_case['log_file'] %}
                <div class="info-card" style="margin-top:0;">
                    <div class="info-label">Plain case log (case_*.log)</div>
                    <div class="log-card">{{ current_case['log_content'] }}</div>
                </div>
                {% endif %}
            </div>
        </div>
        {% endif %}
    </div>

    <script>
        function getFrameStep(video) {
            if (!video || !video.duration || !Number.isFinite(video.duration)) return 1 / 25;
            const fps = Number(video.dataset.fps) || 25;
            return 1 / Math.max(1, fps);
        }

        function updateFrameCounter(video) {
            const counter = document.getElementById('input-frame-counter');
            if (!counter || !video || !Number.isFinite(video.duration)) return;
            const fps = Number(video.dataset.fps) || 25;
            const currentFrame = Math.floor(video.currentTime * fps) + 1;
            const totalFrames = Math.max(1, Math.floor(video.duration * fps));
            counter.textContent = `Frame ${currentFrame} / ${totalFrames}`;
        }

        function stepVideo(direction) {
            const video = document.getElementById('input-video');
            if (!video) return;

            const frameStep = getFrameStep(video);
            const nextTime = Math.min(Math.max(video.currentTime + direction * frameStep, 0), video.duration || 0);

            video.pause();
            video.currentTime = nextTime;
            updateFrameCounter(video);
            video.play().catch(() => { });
        }

        function jumpToFrame(target) {
            const video = document.getElementById('input-video');
            if (!video) return;

            const fps = Number(video.dataset.fps) || 25;
            const totalFrames = Math.max(1, Math.floor((video.duration || 0) * fps));
            let frameIndex = 0;

            if (target === 'last') {
                frameIndex = totalFrames - 1;
            } else if (typeof target === 'number') {
                frameIndex = Math.max(0, Math.min(totalFrames - 1, target));
            }

            video.pause();
            video.currentTime = frameIndex / fps;
            updateFrameCounter(video);
            video.play().catch(() => { });
        }

        window.addEventListener('load', () => {
            const video = document.getElementById('input-video');
            document.querySelectorAll('video').forEach(v => {
                v.play().catch(() => { });
            });
            if (video) {
                video.addEventListener('timeupdate', () => updateFrameCounter(video));
                updateFrameCounter(video);
            }
        });
    </script>
</body>
</html>
"""

# ---- Helper: list cases ----
def get_cases(run_path):
    """Return sorted list of case numbers for a run folder."""
    case_folders = [f for f in os.listdir(run_path) if f.startswith("case_")]
    case_numbers = sorted([f.replace("case_", "") for f in case_folders], key=lambda x: int(x))
    return case_numbers


def get_first_available(model_data, *keys, default=None):
    """Return the first non-None value from a list of metadata keys."""
    for key in keys:
        value = model_data.get(key)
        if value is not None:
            return value
    return default


def read_text_file(path):
    """Safely read a text file for debug display."""
    if not path or not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            return handle.read()
    except Exception:
        return ""


def compute_frame_deviation(detected, actual):
    """Return the difference between detected and actual frame numbers."""
    try:
        return int(detected) - int(actual)
    except (TypeError, ValueError, OverflowError):
        return None


def normalize_bool(value):
    """Convert common truthy/falsy values to True/False/None."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "on"}:
            return True
        if normalized in {"false", "0", "no", "n", "off"}:
            return False
    return bool(value)


def build_model_output_entry(model_name, model_data, run_folder, case_num):
    """Normalize metadata from both old and current run_all.py output formats."""
    video_filename = model_data.get("video")
    video_path = None

    if video_filename:
        candidate = os.path.join(OUTPUTS_DIR, run_folder, f"case_{case_num}", video_filename)
        if os.path.exists(candidate):
            video_path = os.path.join("output_all", run_folder, f"case_{case_num}", video_filename)

    metadata_log_path = model_data.get("model_log_file") or model_data.get("log_file")
    annotated_image_path = model_data.get("annotated_image") or model_data.get("annotated_image_path")
    detected_full_toss = get_first_available(model_data, "FULL_TOSS_FLAG", "DETECTED_FULL_TOSS_FLAG", "full_toss_flag", "full_toss")
    actual_full_toss = get_first_available(model_data, "ACTUAL_FULL_TOSS_FLAG", "ACTUAL_FULL_TOSS", "full_toss")
    detected_full_toss = normalize_bool(detected_full_toss)
    actual_full_toss = normalize_bool(actual_full_toss)
    correct_full_toss = None
    if detected_full_toss is not None and actual_full_toss is not None:
        correct_full_toss = detected_full_toss == actual_full_toss

    return {
        "video": video_filename if video_path else None,
        "video_path": video_path,
        "detection_percent": get_first_available(model_data, "detection_percent", "detectionpercent"),
        "time_taken": get_first_available(model_data, "time_taken", "timetaken"),
        "annotated_image": annotated_image_path,
        "annotated_image_path": annotated_image_path,
        "DETECTED_PITCH_FRAME": model_data.get("DETECTED_PITCH_FRAME"),
        "DETECTED_IMPACT_FRAME": model_data.get("DETECTED_IMPACT_FRAME"),
        "ACTUAL_PITCH_FRAME": model_data.get("ACTUAL_PITCH_FRAME"),
        "ACTUAL_IMPACT_FRAME": model_data.get("ACTUAL_IMPACT_FRAME"),
        "CORRECT_PITCH_FRAME": model_data.get("CORRECT_PITCH_FRAME"),
        "CORRECT_IMPACT_FRAME": model_data.get("CORRECT_IMPACT_FRAME"),
        "FULL_TOSS_FLAG": detected_full_toss,
        "ACTUAL_FULL_TOSS_FLAG": actual_full_toss,
        "CORRECT_FULL_TOSS_FLAG": correct_full_toss,
        "pitch_deviation": compute_frame_deviation(model_data.get("DETECTED_PITCH_FRAME"), model_data.get("ACTUAL_PITCH_FRAME")),
        "impact_deviation": compute_frame_deviation(model_data.get("DETECTED_IMPACT_FRAME"), model_data.get("ACTUAL_IMPACT_FRAME")),
        "model_log_file": metadata_log_path,
        "metadata_log_content": read_text_file(metadata_log_path),
        "error": model_data.get("error", "Unknown error" if not video_path else None),
    }



def capture_last_frames():
    """
    Captures the last frame from all output videos in the LATEST testrun only,
    adds video filename text overlay, and saves into a single composite PNG image.
    """
    runs = [d for d in Path(OUTPUTS_DIR).iterdir() if d.is_dir() and d.name.startswith('test_run')]
    if not runs:
        print("No testrun folders found.")
        return
    
    latest_run = max(runs, key=lambda x: x.name)
    print(f"Using latest run: {latest_run.name}")
    
    output_videos = []
    cases = [d for d in latest_run.iterdir() if d.is_dir() and d.name.startswith('case')]
    
    for case in cases:
        case_path = latest_run / case.name
        videos = list(case_path.glob('output*.mp4'))
        output_videos.extend(videos)
    
    if not output_videos:
        print(f"No output videos found in {latest_run.name}")
        return
    
    print(f"Found {len(output_videos)} output videos in latest run.")
    
    frames = []
    sizes = []
    
    for video_path in output_videos:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Could not open {video_path}")
            continue
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            cap.release()
            continue
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
        ret, frame_bgr = cap.read()  # Frame from cv2 is BGR
        cap.release()
        
        if ret:
            # Add filename overlay (keep BGR)
            height, width = frame_bgr.shape[:2]
            
            # Background rectangle for text
            overlay = frame_bgr.copy()
            cv2.rectangle(overlay, (10, 10), (width-10, 50), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, frame_bgr, 0.3, 0, frame_bgr)
            
            # White text with bold font
            text = video_path.name
            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = 0.7
            thickness = 2
            text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
            cv2.putText(frame_bgr, text, (15, 42), font, font_scale, (255, 255, 255), thickness)
            
            frames.append(frame_bgr)  # Keep BGR for consistency
            sizes.append(frame_bgr.shape[:2])
        else:
            print(f"Could not read last frame from {video_path}")
    
    if not frames:
        print("No frames could be captured.")
        return
    
    # Determine grid size
    n = len(frames)
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    
    # Max dimensions for uniform sizing
    max_h = max(h for h, w in sizes)
    max_w = max(w for h, w in sizes)
    target_size = (max_w, max_h)
    
    resized_frames = []
    for frame in frames:
        h, w = frame.shape[:2]
        if (h, w) != target_size:
            frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
        resized_frames.append(frame)
    
    # Create composite with padding (BGR)
    pad = 10
    composite = np.full((rows * target_size[1] + (rows - 1) * pad, 
                         cols * target_size[0] + (cols - 1) * pad, 3), 255, dtype=np.uint8)
    
    for i, frame in enumerate(resized_frames):
        row = i // cols
        col = i % cols
        y = row * (target_size[1] + pad)
        x = col * (target_size[0] + pad)
        composite[y:y+target_size[1], x:x+target_size[0]] = frame
    
    # Save (BGR is correct for cv2.imwrite)
    output_path = Path(OUTPUTS_DIR).parent / f'{latest_run.name}_last_frames.png'
    cv2.imwrite(str(output_path), composite)
    print(f"Composite image saved to {output_path}")

# ---- Helper: compute time_taken stats ----
def compute_time_taken_stats(run_folder=None):
    """
    Scan output_all[/run_folder]/case_*/metadata.json and compute
    average time_taken per model and overall.
    If run_folder is None, consider all test_run_* folders.
    """
    if run_folder is None:
        base = OUTPUTS_DIR
    else:
        base = os.path.join(OUTPUTS_DIR, run_folder)

    model_sums = {}    # {model_name: total_time}
    model_counts = {}  # {model_name: n_samples}
    overall_sum = 0.0
    overall_count = 0

    if not os.path.exists(base):
        return {"per_model": {}, "overall_avg": None, "total_samples": 0}

    # Decide which run folders to scan
    if run_folder is None:
        run_folders = [d for d in os.listdir(base) if d.startswith("test_run_")]
    else:
        # just the one run
        run_folders = [run_folder]

    for run in run_folders:
        run_path = os.path.join(OUTPUTS_DIR, run)
        if not os.path.isdir(run_path):
            continue

        case_folders = [d for d in os.listdir(run_path) if d.startswith("case_")]
        for case in case_folders:
            metadata_file = os.path.join(run_path, case, "metadata.json")
            if not os.path.exists(metadata_file):
                continue

            with open(metadata_file, "r", encoding="utf-8") as f:
                metadata = json.load(f)

            for model_name, model_data in metadata.items():
                t = get_first_available(model_data, "time_taken", "timetaken")
                if t is None:
                    continue
                try:
                    t = float(t)
                except (TypeError, ValueError):
                    continue

                model_sums[model_name] = model_sums.get(model_name, 0.0) + t
                model_counts[model_name] = model_counts.get(model_name, 0) + 1
                overall_sum += t
                overall_count += 1

    per_model_avg = {
        m: (model_sums[m] / model_counts[m]) for m in model_sums if model_counts[m] > 0
    }
    overall_avg = (overall_sum / overall_count) if overall_count > 0 else None

    return {
        "per_model": per_model_avg,
        "overall_avg": overall_avg,
        "total_samples": overall_count
    }

# ---- Routes ----
@app.route("/")
def index():
    runs = [f for f in os.listdir(OUTPUTS_DIR) if f.startswith("test_run_")]
    runs.sort(reverse=True)

    selected_run = request.args.get("run") or (runs[0] if runs else None)
    if not selected_run:
        return "<h3>No runs found in outputs folder.</h3>"

    return show_case(selected_run, "1")

@app.route("/run/<run_folder>/<case_num>")
def show_case(run_folder, case_num):
    run_path = os.path.join(OUTPUTS_DIR, run_folder)
    if not os.path.exists(run_path):
        return f"<h3>Run not found: {run_folder}</h3>"

    cases = get_cases(run_path)
    if not cases:
        return f"<h3>No cases found in {run_folder}</h3>"

    case_dir = os.path.join(run_path, f"case_{case_num}")
    log_file = os.path.join(case_dir, f"case_{case_num}.log")
    metadata_file = os.path.join(case_dir, "metadata.json")

    # Determine next and previous cases
    idx = cases.index(case_num) if case_num in cases else 0
    prev_case = cases[idx - 1] if idx > 0 else None
    next_case = cases[idx + 1] if idx < len(cases) - 1 else None

    # Find matching input video
    input_video = os.path.join("input", f"{case_num}_dedup.mp4")

    # Find output videos and metadata
    model_outputs = {}
    if os.path.exists(metadata_file):
        # Metadata exists - read it for all models
        with open(metadata_file, "r", encoding="utf-8") as mf:
            metadata = json.load(mf)

        for model_name, model_data in metadata.items():
            model_outputs[model_name] = build_model_output_entry(model_name, model_data, run_folder, case_num)
            if not model_outputs[model_name]["video_path"]:
                model_outputs[model_name]["error"] = model_outputs[model_name].get("error") or "File not found"
    else:
        # No metadata file - try to find single output video (legacy single-model mode)
        output_videos = [
            f for f in os.listdir(case_dir)
            if f.endswith(".mp4") and f.startswith("output")
        ]
        if output_videos:
            output_video = output_videos[0]
            model_outputs["best"] = {
                "video": output_video,
                "video_path": os.path.join("output_all", run_folder, f"case_{case_num}", output_video),
                "detection_percent": None,
                "time_taken": None,
                "annotated_image": None,
                "DETECTED_PITCH_FRAME": None,
                "DETECTED_IMPACT_FRAME": None,
                "FULL_TOSS_FLAG": None,
                "ACTUAL_FULL_TOSS_FLAG": None,
                "CORRECT_FULL_TOSS_FLAG": None,
                "model_log_file": None
            }

    # Read log
    log_content = ""
    if os.path.exists(log_file):
        with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
            log_content = f.read()

    current_case = {
        "num": case_num,
        "input_video": input_video if os.path.exists(os.path.join(BASE_DIR, input_video)) else None,
        "model_outputs": model_outputs,
        "log_file": log_file,
        "log_content": log_content
    }

    runs = [f for f in os.listdir(OUTPUTS_DIR) if f.startswith("test_run_")]
    runs.sort(reverse=True)

    # compute stats for this run
    time_stats = compute_time_taken_stats(run_folder=run_folder)

    return render_template_string(
        HTML_TEMPLATE,
        runs=runs,
        selected_run=run_folder,
        current_case=current_case,
        prev_case=prev_case,
        next_case=next_case,
        time_stats=time_stats
    )

@app.route("/files/<path:path>")
def serve_file(path):
    """Serve videos and logs."""
    abs_path = os.path.join(BASE_DIR, path)
    directory, filename = os.path.split(abs_path)
    return send_from_directory(directory, filename)


# ---- Main ----
if __name__ == "__main__":
    capture_last_frames()
    host = os.environ.get("VIEWER_HOST", "0.0.0.0")
    port = int(os.environ.get("VIEWER_PORT", 5000))
    print(f"🚀 Launching DRS Viewer at: http://{host}:{port}/")
    app.run(debug=False, host=host, port=port)


@app.route("/status")
def status():
    """Return a simple JSON status and list of available runs."""
    try:
        runs = [f for f in os.listdir(OUTPUTS_DIR) if f.startswith("test_run_")]
        runs.sort(reverse=True)
    except Exception:
        runs = []
    return jsonify({
        "status": "ok",
        "runs_count": len(runs),
        "runs": runs
    })

@app.route("/stats/time")
def time_stats_endpoint():
    """
    Return JSON with average time_taken per model and overall.
    Optional query param: ?run=test_run_...
    """
    run = request.args.get("run")
    stats = compute_time_taken_stats(run_folder=run) if run else compute_time_taken_stats()
    return jsonify(stats)




# Add this call if you want to run it automatically on script end, or call manually
# capture_last_frames()
