import os
import cv2
from dotenv import load_dotenv
from utils.LBWDetection import LBWDetectionModel
from utils.Drs_main import generate_trajectory_video_to_memory, process_drs_decision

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
    OUTPUT_DIR = os.path.join(ROOT_DIR, "output")

    TRACKNET_V3_SCRIPT = os.path.join("utils", "track_net_v3", "Tracknetv3.py")
    TRACKNET_MODEL = os.path.join(ROOT_DIR, "AI_models", "TrackNet_best.pt")
    TRACKNET_MODEL_inpaint = os.path.join(ROOT_DIR, "AI_models", "InpaintNet_best.pt")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # -----------------------------
    # STEP 0: FIX STUMP IMAGE SIZE
    # -----------------------------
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
    tracknet_csv_path = None

    if MODEL_VERSION == "v3":
        print("🚀 Running TrackNet V3 to generate CSV...")

        video_base = os.path.splitext(os.path.basename(input_video_path))[0]
        tracknet_csv_path = os.path.join(OUTPUT_DIR, f"{video_base}_ball.csv")

        # Run the actual TrackNetV3 script
       
        cmd = f'python "{TRACKNET_V3_SCRIPT}" --video "{input_video_path}" --tracknet "{TRACKNET_MODEL}" --inpaint {TRACKNET_MODEL_inpaint} --output_dir "{OUTPUT_DIR}"'

        print("▶ Running:", cmd)
        os.system(cmd)

        # Check if CSV generated
        if not os.path.exists(tracknet_csv_path):
            raise FileNotFoundError(
                f"❌ TrackNet V3 FAILED to generate CSV at {tracknet_csv_path}"
            )

        print(f"✅ TrackNetV3 CSV Created: {tracknet_csv_path}")

    # -----------------------------
    # STEP 2: RUN LBW DETECTION
    # -----------------------------
    print("⚡ Running LBW Detection...")

    lbw_model = LBWDetectionModel()

    if MODEL_VERSION == "v3":
        lbw_model.use_tracknet_csv = True
        lbw_model.tracknet_csv_path = tracknet_csv_path
    else:
        lbw_model.use_tracknet_csv = False

    result = lbw_model.get_result(
        input_video_path=input_video_path,
        stump_img_path=stump_img_path,
        righty=batsman_side
    )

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
        review=reviewer
    )

    print(f"🏁 FINAL VIDEO: {final_video}")
    return final_video
