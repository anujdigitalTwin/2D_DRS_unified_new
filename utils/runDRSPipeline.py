import os
import cv2
from dotenv import load_dotenv
from utils.LBWDetection import LBWDetectionModel
from utils.Drs_main import generate_trajectory_video_to_memory, process_drs_decision
from datetime import datetime
from utils.convert_to_720 import _convert_inputs_to_720p
from contextlib import redirect_stdout, redirect_stderr
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


# with open(log_file, "w") as f, redirect_stdout(f), redirect_stderr(f):

def drs_pipeline(
    input_video_path: str,
    stump_img_path: str,
    batsman_side: bool = True,
    umpiresCall: int = 0,
    reviewer: int = 0,
    output_dir: str = "./output",
    model_version: str = "yolo"
):
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    ROOT_DIR = os.path.dirname(BASE_DIR)

    # ✅ DEFINE OUTPUT_DIR FIRST
    OUTPUT_DIR = os.path.join(ROOT_DIR, "output")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # ✅ NOW create run-specific folder
    
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    folder_name = f"{timestamp}_{model_version}"

    output_dir = os.path.join(OUTPUT_DIR, folder_name)
    os.makedirs(output_dir, exist_ok=True)

    print("📂 Output directory:", output_dir)
    log_file = os.path.join(output_dir, "output.log")
    print("📝 Logging to:", log_file)

    input_video_path, stump_img_path = _convert_inputs_to_720p(
        input_video_path=input_video_path,
        stump_img_path=stump_img_path,
        output_dir=output_dir
    )

    with open(log_file, "w", encoding="utf-8") as f, redirect_stdout(f), redirect_stderr(f):
        print("⚡ Running LBW Detection...")

        lbw_model = LBWDetectionModel()

        # if MODEL_VERSION == "v3":
        #     lbw_model.use_tracknet_csv = True
        #     lbw_model.tracknet_csv_path = tracknet_csv_path
        # else:
        #     lbw_model.use_tracknet_csv = False

        new_video,new_stump_image,percentDetection,result = lbw_model.get_result(
            input_video_path=input_video_path,
            stump_img_path=stump_img_path,
            righty=batsman_side,
            output_dir=output_dir,
            model = model_version
        )
        input_video_path=new_video
        stump_img_path=new_stump_image

        print("✅ LBW Detection Completed")

        # -----------------------------
        # STEP 3: TRAJECTORY GENERATION
        # -----------------------------
        print("🎥 Generating Trajectory Video...")
        temp_video_path, og_video_path = generate_trajectory_video_to_memory(
            input_video_path,
            stump_img_path,
            result,
            decision=umpiresCall,
            review=reviewer
        )

        # -----------------------------
        # STEP 4: FINAL DRS RENDER
        # -----------------------------
        print("🎬 Rendering Final DRS Video...")
        final_video = process_drs_decision(
            result, temp_video_path, og_video_path,
            decision=umpiresCall,
            review=reviewer,
            output_dir=output_dir
        )

        print(f"🏁 FINAL VIDEO: {final_video}")
    return final_video,percentDetection

def run_drs_pipeline(
    input_video_path: str,
    stump_img_path: str,
    batsman_side: bool = True,
    umpiresCall: int = 0,
    reviewer: int = 0
):

    if not os.path.isfile(input_video_path):
        raise FileNotFoundError(f"Input video file not found: {input_video_path}")
    if not os.path.isfile(stump_img_path):
        raise FileNotFoundError(f"Stump image file not found: {stump_img_path}")

    load_dotenv()
    MODEL_VERSION = os.getenv("MODEL_VERSION", "yolo")
    print(f"🔧 MODEL_VERSION = {MODEL_VERSION}")

    if MODEL_VERSION == 'all':
        # Run all models
        model_versions = ['yolo', 'v2', 'v3']
    else:
        model_versions = [MODEL_VERSION]
    p = -float('inf')
    for model_version in model_versions:
        print(f"🚀 Running DRS Pipeline with model: {model_version}")
        final_video,percentDetection = drs_pipeline(
            input_video_path=input_video_path,
            stump_img_path=stump_img_path,
            batsman_side=batsman_side,
            umpiresCall=umpiresCall,
            reviewer=reviewer,
            model_version=model_version
        )
        print(f"✅ Completed DRS Pipeline with model: {model_version}, Detection Percent: {percentDetection}")
        if percentDetection>p:
            best_video=final_video
            p=percentDetection

    return best_video