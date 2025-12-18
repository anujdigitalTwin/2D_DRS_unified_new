import os
import cv2
from dotenv import load_dotenv
from utils.LBWDetection import LBWDetectionModel
from utils.Drs_main import generate_trajectory_video_to_memory, process_drs_decision
from datetime import datetime

from contextlib import redirect_stdout, redirect_stderr
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


# with open(log_file, "w") as f, redirect_stdout(f), redirect_stderr(f):


def run_drs_pipeline(
    input_video_path: str,
    stump_img_path: str,
    batsman_side: bool = True,
    umpiresCall: int = 0,
    reviewer: int = 0
):

    load_dotenv()

    MODEL_VERSION = os.getenv("MODEL_VERSION", "yolo")
    print(f"🔧 MODEL_VERSION = {MODEL_VERSION}")

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    ROOT_DIR = os.path.dirname(BASE_DIR)

    # ✅ DEFINE OUTPUT_DIR FIRST
    OUTPUT_DIR = os.path.join(ROOT_DIR, "output")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # ✅ NOW create run-specific folder
    
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    folder_name = f"{timestamp}_{MODEL_VERSION}"

    output_dir = os.path.join(OUTPUT_DIR, folder_name)
    os.makedirs(output_dir, exist_ok=True)

    print("📂 Output directory:", output_dir)
    log_file = os.path.join(output_dir, "output.log")
    with open(log_file, "w", encoding="utf-8") as f, redirect_stdout(f), redirect_stderr(f):
        print("📝 Logging to:", log_file)

        print("📏 Checking stump image resolution...")
        cap = cv2.VideoCapture(input_video_path)
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        stump = cv2.imread(stump_img_path)
        if stump.shape[:2] != (vh, vw):
            stump = cv2.resize(stump, (vw, vh))
            stump_img_path = os.path.join(OUTPUT_DIR, "stump_resized.jpg")
            cv2.imwrite(stump_img_path, stump)

        # -----------------------------
        # STEP 1: TRACKNET V3 EXECUTION
        # -----------------------------
        # tracknet_csv_path = None

        # if MODEL_VERSION == "v3":
        #     print("🚀 Running TrackNet V3 to generate CSV...")

        #     video_base = os.path.splitext(os.path.basename(input_video_path))[0]
        #     tracknet_csv_path = os.path.join(OUTPUT_DIR, f"{video_base}_ball.csv")

        #     # Run the actual TrackNetV3 script
        
        #     cmd = f'python "{TRACKNET_V3_SCRIPT}" --video "{input_video_path}" --tracknet "{TRACKNET_MODEL}" --inpaint {TRACKNET_MODEL_inpaint} --output_dir "{OUTPUT_DIR}"'

        #     print("▶ Running:", cmd)
        #     os.system(cmd)

        #     # Check if CSV generated
        #     if not os.path.exists(tracknet_csv_path):
        #         raise FileNotFoundError(
        #             f"❌ TrackNet V3 FAILED to generate CSV at {tracknet_csv_path}"
        #         )

        #     print(f"✅ TrackNetV3 CSV Created: {tracknet_csv_path}")

        # -----------------------------
        # STEP 2: RUN LBW DETECTION
        # -----------------------------
        print("⚡ Running LBW Detection...")

        lbw_model = LBWDetectionModel()

        # if MODEL_VERSION == "v3":
        #     lbw_model.use_tracknet_csv = True
        #     lbw_model.tracknet_csv_path = tracknet_csv_path
        # else:
        #     lbw_model.use_tracknet_csv = False

        new_video,new_stump_image,result = lbw_model.get_result(
            input_video_path=input_video_path,
            stump_img_path=stump_img_path,
            righty=batsman_side,
            output_dir=output_dir 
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
    return final_video
