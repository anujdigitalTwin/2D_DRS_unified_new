import os
import re
import sys
import json
import shutil
import datetime
from contextlib import redirect_stdout, redirect_stderr
from utils.runDRSPipeline import run_drs_pipeline


# -------- Configuration --------
INPUT_DIR = "input"
OUTPUT_BASE_DIR = "output_all"
TEST_ALL_MODELS = True  # Set to True to test all models, False for single model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# --------------------------------


def copy_artifact_to_case_dir(src_path, case_dir, preferred_name):
    """Copy an artifact into the case folder and return its repo-relative path."""
    if not src_path or not os.path.exists(src_path):
        return None

    dest_path = os.path.join(case_dir, preferred_name or os.path.basename(src_path))
    os.makedirs(case_dir, exist_ok=True)
    if os.path.abspath(src_path) != os.path.abspath(dest_path):
        shutil.copy2(src_path, dest_path)
    return os.path.relpath(dest_path, BASE_DIR)


def get_pairs(input_dir):
    """Return list of (video_path, image_path, id_number) for valid pairs."""
    input_dir = os.path.abspath(input_dir)
    videos = {}
    images = {}
    jsons = {}

    for f in os.listdir(input_dir):
        path = os.path.join(input_dir, f)
        match = re.match(r"(\d{1,3})\.(mp4|jpg|jpeg|png|json)$", f, re.IGNORECASE)
        if not match:
            continue
        num, ext = match.groups()
        if ext.lower() == "mp4":
            videos[num] = path
        elif ext.lower() in ['jpg', 'jpeg','png']:
            images[num] = path
        elif ext.lower() == "json":
            jsons[num] = path

    pairs = []
    for num in sorted(videos.keys(), key=lambda x: int(x)):
        if num in images:
            pairs.append((os.path.abspath(videos[num]), os.path.abspath(images[num]), os.path.abspath(jsons[num]) if num in jsons else None, num))
        else:
            print(f"[skip] Missing .jpg for video {num}")

    return pairs


def process_pair(video_path, image_path, json_path, num, output_dir):
    """Run DRS pipeline for a single (video, image) pair with UTF-8 log redirection."""
    pair_output_dir = os.path.join(output_dir, f"case_{num}")
    os.makedirs(pair_output_dir, exist_ok=True)
    log_file_path = os.path.join(pair_output_dir, f"case_{num}.log")
    metadata_file = os.path.join(pair_output_dir, "metadata.json")

    try:
        with open(log_file_path, "w", buffering=1, encoding="utf-8") as log_file, \
             redirect_stdout(log_file), redirect_stderr(log_file):

            print(f"[start] case {num}")
            print(f"Video: {video_path}")
            print(f"Image: {image_path}")
            print(f"JSON: {json_path}\n")

            if not os.path.exists(video_path):
                print(f"[error] Video not found: {video_path}")
                return None
            if not os.path.exists(image_path):
                print(f"[error] Image not found: {image_path}")
                return None
            if not json_path or not os.path.exists(json_path):
                print(f"[warn] JSON not found: {json_path} (continuing without it)")
                BATSMAN_SIDE = True
                ACTUAL_PITCH_FRAME = None
                ACTUAL_IMPACT_FRAME = None
                ACTUAL_FULL_TOSS_FLAG = False
            else:
                print(f"JSON found: {json_path}")
                with open(json_path, "r") as file:
                    data = json.load(file)
                    BATSMAN_SIDE = data.get("BATSMAN_SIDE", "unknown")
                    ACTUAL_PITCH_FRAME = data.get("ACTUAL_PITCH_FRAME")
                    ACTUAL_IMPACT_FRAME = data.get("ACTUAL_IMPACT_FRAME")
                    ACTUAL_FULL_TOSS_FLAG = data.get("FULL_TOSS", False)

            # Get results from all models or best model
            results = run_drs_pipeline(
                input_video_path=video_path,
                stump_img_path=image_path,
                batsman_side=BATSMAN_SIDE,
                umpiresCall=0,
                #reviewer=1,
                return_all=TEST_ALL_MODELS
            )
            if TEST_ALL_MODELS:
                metadata = {}
                for modelname, model_result in results.items():  # ✅ Unpack dict: modelname -> [video, percent, time]
                    if len(model_result) == 9:  # Error: [None, None, None, "error msg"]
                        _, _, _, _, _, _, _, _, errormsg = model_result
                        print(f"error {modelname} failed: {errormsg}")
                        metadata[modelname] = {
                            "video": None,
                            "detectionpercent": None,
                            "timetaken": None,
                            "annotated_image": None,
                            "DETECTED_PITCH_FRAME": None,
                            "DETECTED_IMPACT_FRAME": None,
                            "FULL_TOSS_FLAG": None,
                            "ACTUAL_PITCH_FRAME": ACTUAL_PITCH_FRAME if ACTUAL_PITCH_FRAME is not None else None,
                            "ACTUAL_IMPACT_FRAME": ACTUAL_IMPACT_FRAME if ACTUAL_IMPACT_FRAME is not None else None,
                            "ACTUAL_FULL_TOSS_FLAG": ACTUAL_FULL_TOSS_FLAG if ACTUAL_FULL_TOSS_FLAG is not None else None,
                            "CORRECT_PITCH_FRAME": None if ACTUAL_PITCH_FRAME is None else (DETECTED_PITCH_FRAME - ACTUAL_PITCH_FRAME)==0 if DETECTED_PITCH_FRAME is not None else None,
                            "CORRECT_IMPACT_FRAME": None if ACTUAL_IMPACT_FRAME is None else (DETECTED_IMPACT_FRAME - ACTUAL_IMPACT_FRAME)==0 if DETECTED_IMPACT_FRAME is not None else None,
                            "model_log_file": None,
                            "error": errormsg
                        }
                    else:  # Success: [videofile, percent, timetaken]
                        videofile, percent, timetaken, annotated_image, DETECTED_PITCH_FRAME, DETECTED_IMPACT_FRAME, FULL_TOSS_FLAG, log_file = model_result
                        if videofile and os.path.exists(videofile):
                            newoutputpath = os.path.join(pair_output_dir, f"output{modelname}.mp4")
                            os.replace(videofile, newoutputpath)
                            annotated_dest = copy_artifact_to_case_dir(annotated_image, pair_output_dir, f"annotated_{modelname}.jpg")
                            model_log_dest = copy_artifact_to_case_dir(log_file, pair_output_dir, f"model_{modelname}.log")
                            print(f"done {modelname} output saved to {newoutputpath}")
                            metadata[modelname] = {
                                "video": f"output{modelname}.mp4",
                                "detection_percent": float(percent),
                                "time_taken": round(timetaken, 3),
                                "annotated_image": annotated_dest,
                                "DETECTED_PITCH_FRAME": DETECTED_PITCH_FRAME,
                                "DETECTED_IMPACT_FRAME": DETECTED_IMPACT_FRAME,
                                "FULL_TOSS_FLAG": FULL_TOSS_FLAG,
                                "ACTUAL_PITCH_FRAME": ACTUAL_PITCH_FRAME if ACTUAL_PITCH_FRAME is not None else None,
                                "ACTUAL_IMPACT_FRAME": ACTUAL_IMPACT_FRAME if ACTUAL_IMPACT_FRAME is not None else None,
                                "ACTUAL_FULL_TOSS_FLAG": ACTUAL_FULL_TOSS_FLAG if ACTUAL_FULL_TOSS_FLAG is not None else None,
                                "CORRECT_PITCH_FRAME": None if ACTUAL_PITCH_FRAME is None else (DETECTED_PITCH_FRAME - ACTUAL_PITCH_FRAME)==0 if DETECTED_PITCH_FRAME is not None else None,
                                "CORRECT_IMPACT_FRAME": None if ACTUAL_IMPACT_FRAME is None else (DETECTED_IMPACT_FRAME - ACTUAL_IMPACT_FRAME)==0 if DETECTED_IMPACT_FRAME is not None else None,
                                "model_log_file": model_log_dest,
                                "log_file": os.path.relpath(log_file_path, BASE_DIR)
                            }
                        else:
                            print(f"warn Output not found for model {modelname}")
                            metadata[modelname] = {
                                "video": None,
                                "detection_percent": None if percent is None else float(percent),
                                "time_taken": round(timetaken, 3) if timetaken else None,
                                "annotated_image": None,
                                "DETECTED_PITCH_FRAME": None if DETECTED_PITCH_FRAME is None else DETECTED_PITCH_FRAME,
                                "DETECTED_IMPACT_FRAME": None if DETECTED_IMPACT_FRAME is None else DETECTED_IMPACT_FRAME,
                                "FULL_TOSS_FLAG": None if FULL_TOSS_FLAG is None else FULL_TOSS_FLAG,
                                "ACTUAL_PITCH_FRAME": ACTUAL_PITCH_FRAME if ACTUAL_PITCH_FRAME is not None else None,
                                "ACTUAL_IMPACT_FRAME": ACTUAL_IMPACT_FRAME if ACTUAL_IMPACT_FRAME is not None else None,
                                "ACTUAL_FULL_TOSS_FLAG": ACTUAL_FULL_TOSS_FLAG if ACTUAL_FULL_TOSS_FLAG is not None else None,
                                "CORRECT_PITCH_FRAME": None if ACTUAL_PITCH_FRAME is None else (DETECTED_PITCH_FRAME - ACTUAL_PITCH_FRAME)==0 if DETECTED_PITCH_FRAME is not None else None,
                                "CORRECT_IMPACT_FRAME": None if ACTUAL_IMPACT_FRAME is None else (DETECTED_IMPACT_FRAME - ACTUAL_IMPACT_FRAME)==0 if DETECTED_IMPACT_FRAME is not None else None,
                                "model_log_file": None if log_file_path is None else log_file_path,
                                "error": "Output not found"
                            }
                
                # Write metadata ONCE after all models
                with open(metadata_file, 'w', encoding='utf-8') as mf:
                    json.dump(metadata, mf, indent=2)
                print(f"info Metadata saved to {metadata_file}")
                return metadata


            # Handle results based on return_all flag
            # if TEST_ALL_MODELS:
            #     # results is a dict: {model_name: (video_path, percentDetection) or (None, None, error_msg)}
            #     metadata = {}
            #     for model_name, result_data, time_taken in results.items():
            #         # Check if result contains error (3-tuple) or success (2-tuple)
            #         if len(result_data) == 4:  # Error case
            #             video_file, percent, time_taken, error_msg = result_data
            #             print(f"[error] {model_name} failed: {error_msg}")
            #             metadata[model_name] = {
            #                 "video": None,
            #                 "detection_percent": None,
            #                 "time_taken": None,
            #                 "error": error_msg
            #             }
            #         else:  # Success case
            #             video_file, percent, time_taken = result_data
            #             if video_file and os.path.exists(video_file):
            #                 new_output_path = os.path.join(pair_output_dir, f"output_{model_name}.mp4")
            #                 os.replace(video_file, new_output_path)
            #                 print(f"[done] {model_name} output saved to: {new_output_path}")
            #                 metadata[model_name] = {
            #                     "video": f"output_{model_name}.mp4",
            #                     "detection_percent": float(percent),
            #                     "time_taken": round(elapsed, 3)
            #                 }
            #             else:
            #                 print(f"[warn] Output not found for model {model_name}")
            #                 metadata[model_name] = {
            #                     "video": None,
            #                     "detection_percent": None,
            #                     "time_taken": None,
            #                     "error": "Output not found"
            #                 }
                
            #     # Save metadata
            #     with open(metadata_file, "w", encoding="utf-8") as mf:
            #         json.dump(metadata, mf, indent=2)
            #     print(f"[info] Metadata saved to: {metadata_file}")
            #     print(f"DEBUG case {num}: results type={type(results)}, content={results}")
            #     print(f"DEBUG TESTALLMODELS={TESTALLMODELS}")
            #     if TESTALLMODELS:
            #         print(f"DEBUG metadatafile exists after write? {os.path.exists(metadatafile)}")

            #     return metadata
            else:
                # results is a single video path (best model)
                best_video_path = results
                if best_video_path and os.path.exists(best_video_path):
                    new_output_path = os.path.join(pair_output_dir, os.path.basename(best_video_path))
                    os.replace(best_video_path, new_output_path)
                    print(f"[done] Output video saved to: {new_output_path}")
                    return new_output_path
                else:
                    print(f"[warn] Output not found or empty for case {num}")
                    return None

    except Exception as e:
        # Ensure even the error append is UTF-8 encoded
        with open(log_file_path, "a", encoding="utf-8") as log_file:
            log_file.write(f"\n[error] case {num} failed: {str(e)}\n")
        return None



def main():
    pairs = get_pairs(INPUT_DIR)
    if not pairs:
        print("No valid (mp4, jpg) pairs found.")
        return

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.abspath(os.path.join(OUTPUT_BASE_DIR, f"test_run_{timestamp}"))
    os.makedirs(output_dir, exist_ok=True)

    print(f"Found {len(pairs)} valid pairs.")
    print(f"Results will be saved to: {output_dir}")
    print("Running sequentially...\n")

    for video_path, image_path, json_path, num in pairs:
        print("################################################################")
        print(f"→ Running case {num} ...")
        print("################################################################")
        print(f"Input video: {video_path}")
        print(f"Input image: {image_path}")
        if json_path:
            print(f"Input JSON: {json_path}")
        else:
            print("Input JSON: None")
        process_pair(video_path, image_path, json_path, num, output_dir)

    print(f"\n✅ All pipelines completed.\nOutputs saved in: {output_dir}")


if __name__ == "__main__":
    main()
