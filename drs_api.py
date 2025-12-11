# drs_api.py
import os
import shutil
import uuid
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
import json

from utils.runDRSPipeline import run_drs_pipeline

app = FastAPI(title="DRS Pipeline API")

# Temporary folder to store uploads
UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/run_drs/")
async def run_drs(
    input_video: UploadFile = File(...),
    stump_image: UploadFile = File(...),
    input_json: UploadFile = File(...)
):
    try:
        # Generate unique filenames to avoid collisions
        video_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}_{input_video.filename}")
        stump_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}_{stump_image.filename}")
        json_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}_{input_json.filename}")

        # Save uploaded files
        with open(video_path, "wb") as f:
            shutil.copyfileobj(input_video.file, f)
        with open(stump_path, "wb") as f:
            shutil.copyfileobj(stump_image.file, f)
        with open(json_path, "wb") as f:
            shutil.copyfileobj(input_json.file, f)

        # Load JSON
        with open(json_path, "r") as f:
            data = json.load(f)

        batsmen_orientation = data.get("batsmen_orientation", "RHB")
        # Convert to 'right' or 'left'
        batsman_side = True if batsmen_orientation.upper() == "RHB" else False
        umpiresCall = data.get("umpire_call", "not_out")
        umpireCallFinal = 0 if umpiresCall.upper() == "NOT_OUT" else 1
        reviewer = data.get("reviewer", "bowler")
        reviewerFinal = 0 if umpiresCall.upper() == "bowler" else 1
        # Call your existing pipeline
        output_path = run_drs_pipeline(video_path, stump_path, batsman_side, umpireCallFinal, reviewerFinal)

        return JSONResponse({
            "status": "success",
            "output_path": output_path,
            # "batsmen_orientation": batsmen_orientation,
            # "batsman_side": batsman_side
        })

    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)
