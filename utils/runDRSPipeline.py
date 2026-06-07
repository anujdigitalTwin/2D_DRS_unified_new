import os
import cv2
from dotenv import load_dotenv, find_dotenv
from utils.LBWDetection import LBWDetectionModel
from utils.analyze_duplicates import remove_duplicate_frames
from utils.trim_video_from_frame import trim_video_from_frame
import logging
import traceback

logging.basicConfig(
    level=logging.INFO, # Set the minimum level to log (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),  # Output logs to the console (stderr by default)
        # logging.FileHandler("app.log") # Uncomment to also log to a file
    ]
)

# Get a logger for the current module
logger = logging.getLogger(__name__)

def handle_exception_and_logging(func):
    def wrapper(*args, **kwargs):
        try:
            res = func(*args, **kwargs)
            logger.info(f"Function {func.__name__} executed successfully.")
            return res
        except Exception as e:
            logger.error(f"Error in function {func.__name__}: {str(e)}")
            traceback_str = ''.join(traceback.format_tb(e.__traceback__))
            logger.error(f"Traceback:\n{traceback_str}")
            raise
    return wrapper

print(find_dotenv())
load_dotenv()
trim_check = True
USE_DRS_NEW = os.getenv("USE_DRS_NEW", "Drs_main")
print(f"🔧 DRS_MODEL_SELECTED = {USE_DRS_NEW}")
if USE_DRS_NEW == "Drs_main_new":
    from utils.Drs_main_new import (
        generate_trajectory_video_to_memory,
        process_drs_decision,
    )
else:
    from utils.Drs_main import (
        generate_trajectory_video_to_memory,
        process_drs_decision,
    )
from datetime import datetime
# from utils.convert_to_720 import _convert_inputs_to_720p
from contextlib import redirect_stdout, redirect_stderr
import time
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
# with open(log_file, "w") as f, redirect_stdout(f), redirect_stderr(f):

#from utils.drs_review_server import wait_for_decision
from utils.review_server_state import review_state

@handle_exception_and_logging
def wait_for_review_response(timeout):
    start_time = time.time()

    while time.time() - start_time < timeout:
        snap = review_state.snapshot()
        data = {
            "decision": snap["decision"],
            "frame_index": (snap["selected_frame_index"] + 1) if isinstance(snap["selected_frame_index"], int) else None,
        }

        if data["decision"] is not None:
            return data

        time.sleep(1)

    return None

@handle_exception_and_logging
def send_last_frame_for_review(video_path: str, original_input_path: str):
    load_dotenv()
    timeout = int(os.getenv("REVIEW_TIMEOUT", "15"))

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return None, None

    success, buffer = cv2.imencode(".jpg", frame)
    if not success:
        return None, None

    image_bytes = buffer.tobytes()

    # Send frame + video path into the in-process review server state.
    review_state.start_review(image_bytes)
    review_state.set_video_path(original_input_path)

    # Phase 1: Wait for approve OR reject (with timeout)
    start_time = time.time()

    while True:
        try:
            snap = review_state.snapshot()
            decision = snap.get("decision")
            selected_idx = snap.get("selected_frame_index")
            frame_index = (selected_idx + 1) if isinstance(selected_idx, int) else None

            # ✅ APPROVE → exit immediately
            if decision == "approve":
                print("✅ Reviewer approved.")
                return "approve", None

            # ✅ REJECT BUTTON PRESSED → switch to infinite wait for frame selection
            if decision == "reject":
                print("❌ Reviewer rejected. Waiting for frame selection...")
                break

            # ✅ FRAME ALREADY SELECTED
            if decision == "reject_with_frame" and frame_index is not None:
                print(f"🎯 Frame selected: {frame_index}")
                return "reject_with_frame", frame_index

        except Exception:
            pass

        # Only enforce timeout in Phase 1
        if time.time() - start_time > timeout:
            print("⌛ Timeout waiting for reviewer.")
            return None, None

        time.sleep(1)


    # Phase 2: Infinite wait for frame selection
    while True:
        try:
            snap = review_state.snapshot()
            decision = snap.get("decision")
            selected_idx = snap.get("selected_frame_index")
            frame_index = (selected_idx + 1) if isinstance(selected_idx, int) else None

            if decision == "reject_with_frame" and frame_index is not None:
                print(f"🎯 Frame selected: {frame_index}")
                return "reject_with_frame", frame_index

        except Exception:
            pass

        time.sleep(1)

#    # Poll decision properly
#    start_time = time.time()
#    while time.time() - start_time < timeout:
#        try:
#            r = requests.get(f"{REVIEW_SERVER}/get_decision")
#            data = r.json()
    
#            decision = data.get("decision")
#            frame_index = data.get("frame_index")

#            # ✅ If approved → exit
#            if decision == "approve":
#                return "approve", None
#
#            # ✅ If frame selected → exit
#            if decision == "reject_with_frame" and frame_index is not None:
#                return "reject_with_frame", frame_index

#            # ❌ If just "reject" → ignore and keep waiting
#        except:
#            pass

#        time.sleep(1)

    return None, None

@handle_exception_and_logging
def drs_pipeline(
    input_video_path: str,
    stump_img_path: str,
    batsman_side: bool = True,
    umpiresCall: int = 0,
    # reviewer: int = None,
    output_dir: str = "./output",
    model_version: str = "yolo",
    model_loaded = None,
    session=None,
    input_name=None,
    output_name=None
):

    if output_dir is None:
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        ROOT_DIR = os.path.dirname(BASE_DIR)
        OUTPUT_DIR = os.path.join(ROOT_DIR, "output")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        output_dir = os.path.join(OUTPUT_DIR, f"{timestamp}_{model_version}")

    output_dir = os.path.join(output_dir, model_version)
    os.makedirs(output_dir, exist_ok=True)

    print("📂 Output directory:", output_dir)
    log_file = os.path.join(output_dir, "output.log")
    print("📝 Logging to:", log_file)

    # input_video_path, stump_img_path = _convert_inputs_to_720p(
    #     input_video_path=input_video_path,
    #     stump_img_path=stump_img_path,
    #     output_dir=output_dir
    # )

    with open(log_file, "w", encoding="utf-8") as f, redirect_stdout(f), redirect_stderr(f):
        print("⚡ Running LBW Detection...")

        lbw_model = LBWDetectionModel()

        # if MODEL_VERSION == "v3":
        #     lbw_model.use_tracknet_csv = True
        #     lbw_model.tracknet_csv_path = tracknet_csv_path
        # else:
        #     lbw_model.use_tracknet_csv = False

        lbw_result = lbw_model.get_result(
            input_video_path=input_video_path,
            stump_img_path=stump_img_path,
            righty=batsman_side,
            output_dir=output_dir,
            model = model_version,
            model_loaded = model_loaded,
            session=session,
            input_name=input_name,
            output_name=output_name
        )

        # LBW model should always return a 4-item tuple on success.
        # Guard against accidental string/partial returns from inner error paths.
        if not isinstance(lbw_result, tuple) or len(lbw_result) != 5:
            raise RuntimeError(
                f"LBWDetectionModel.get_result returned invalid payload: {lbw_result!r}"
            )

        new_video, new_stump_image, percentDetection, annotated_image, result = lbw_result
        input_video_path=new_video
        stump_img_path=new_stump_image
        print(f"➡ Updated input video path: {input_video_path}")
        print(f"➡ Updated stump image path: {stump_img_path}")
        print("✅ LBW Detection Completed")

        _,_, DETECTED_PITCH_FRAME, DETECTED_IMPACT_FRAME,_, FULL_TOSS_FLAG,_,_,_,_,_, _ = result


        # -----------------------------
        # STEP 3: TRAJECTORY GENERATION
        # -----------------------------
        print("🎥 Generating Trajectory Video...")
        temp_video_path, og_video_path = generate_trajectory_video_to_memory(
            input_video_path,
            stump_img_path,
            result,
            decision=umpiresCall,
            # review= reviewer
        )

        # -----------------------------
        # STEP 4: FINAL DRS RENDER
        # -----------------------------
        print("🎬 Rendering Final DRS Video...")
        final_video,review_lapse_flag = process_drs_decision(
            result, temp_video_path, og_video_path,
            decision=umpiresCall,
            # review=reviewer,
            output_dir=output_dir
        )

        print(f"🏁 FINAL VIDEO: {final_video}")
    return final_video, percentDetection, review_lapse_flag, annotated_image, DETECTED_PITCH_FRAME, DETECTED_IMPACT_FRAME, FULL_TOSS_FLAG, log_file

@handle_exception_and_logging
def run_drs_pipeline(
    input_video_path: str,
    stump_img_path: str,
    batsman_side: bool = True,
    umpiresCall: int = 0,
    # reviewer: int = None,
    output_dir: str = None,
    return_all: bool = False,
    model_loaded = None,
    onnx_session=None,
    onnx_input_name=None,
    onnx_output_name=None
):
    """
    Run DRS pipeline for one or all models.

    Args:
        return_all: If True, returns dict with all model results.
                   If False, returns best video based on detection percentage.

    Returns:
        If return_all=False: best_video_path (str)
        If return_all=True: dict with model_name -> (video_path, percentDetection)
    """
    if not os.path.isfile(input_video_path):
        raise FileNotFoundError(f"Input video file not found: {input_video_path}")
    if not os.path.isfile(stump_img_path):
        raise FileNotFoundError(f"Stump image file not found: {stump_img_path}")

    ## De-duplication step to clean input video before feeding into DRS pipeline
    print("🔍 Removing duplicate frames from input video...")
    dedup_video_path = os.path.splitext(input_video_path)[0] + "_dedup.mp4"
    if not os.path.exists(dedup_video_path):
        remove_duplicate_frames(input_video_path)
    input_video_path = dedup_video_path
    print(f"✅ De-duplication completed. Updated input video: {input_video_path}")


    load_dotenv()
    MODEL_VERSION = os.getenv("MODEL_VERSION", "yolo")
    print(f"🔧 MODEL_VERSION = {MODEL_VERSION}")

    if MODEL_VERSION == 'all' or return_all:
        model_versions = ['v5_onnx']
        # model_versions = ['yolo', 'v2','v3','v4']
    else:
        model_versions = [MODEL_VERSION]

    results_dict = {}
    best_video = None
    best_percentage = -float('inf')
    review_lapse_flag = False

    for model_version in model_versions:
        try:
            model_start = time.perf_counter()
            print(f"🚀 Running DRS Pipeline with model: {model_version}")
            final_video, percentDetection, review_lapse_flag, annotated_image, DETECTED_PITCH_FRAME, DETECTED_IMPACT_FRAME, FULL_TOSS_FLAG, log_file = drs_pipeline(
                input_video_path=input_video_path,
                stump_img_path=stump_img_path,
                batsman_side=batsman_side,
                umpiresCall=umpiresCall,
                # reviewer=reviewer,
                output_dir=output_dir,
                model_version=model_version,
                model_loaded = model_loaded,
                session=onnx_session,
                input_name=onnx_input_name,
                output_name=onnx_output_name
            )
            model_end = time.perf_counter()
            time_taken = model_end - model_start
            print(f"✅ Completed DRS Pipeline with model: {model_version}, Detection Percent: {percentDetection}")
            results_dict[model_version] = (final_video, percentDetection, time_taken, annotated_image, DETECTED_PITCH_FRAME, DETECTED_IMPACT_FRAME, FULL_TOSS_FLAG, log_file)

            # Track best model
            if percentDetection > best_percentage:
                best_video = final_video
                best_percentage = percentDetection
        except Exception as e:
            error_msg = f"❌ Model '{model_version}' failed: {str(e)}"
            print(error_msg)
            results_dict[model_version] = (None, None, None, None, None, None, None, None, str(e))
            continue

    if return_all:
        return results_dict
    else:
        # If all model runs failed, skip review flow and return safely.
        # if trim_check:
        #     if not best_video:
        #         print("⚠️ No successful model output video found. Skipping reviewer stage.")
        #         return None, review_lapse_flag

        #     result = send_last_frame_for_review(best_video, input_video_path)

        #     if result is None:
        #         decision, release_frame = None, None
        #     else:
        #         decision, release_frame = result
        #     if decision is None:
        #         print("⌛ No review response received. Continuing normal flow.")
        #     elif decision == "reject_with_frame":
        #         print(f"User selected frame: {release_frame}")
        #         print("❌ Reviewer rejected.")
        #         input_video_path = trim_video_from_frame(input_video_path,release_frame)
        #         best_video, percentDetection, review_lapse_flag = drs_pipeline(
        #             input_video_path=input_video_path,
        #             stump_img_path=stump_img_path,
        #             batsman_side=batsman_side,
        #             umpiresCall=umpiresCall,
        #             # reviewer=reviewer,
        #             output_dir=output_dir,
        #             model_version=model_version
        #         )

        #     elif decision == "approve":
        #         print("✅ Reviewer approved.")

            
        return best_video, False#review_lapse_flag
