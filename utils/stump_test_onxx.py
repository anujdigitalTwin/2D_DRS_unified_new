# import cv2
# import time
# import numpy as np
# import onnxruntime as ort
# import os
# # =========================================================
# # CONFIG
# # =========================================================

# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# PROJECT_ROOT = os.path.dirname(BASE_DIR)
# VIDEO_PATH = "input/1_new.mp4"

# STUMP_MODEL_PATH = os.path.join(PROJECT_ROOT,"AI_models","stump_detection_1.onnx")

# PERSON_MODEL_PATH = os.path.join(PROJECT_ROOT,"AI_models","yolo11n.onnx")

# IMG_SIZE = 416
# CHECK_EVERY_N_FRAMES = 5

# STUMP_CONF = 0.60
# PERSON_CONF = 0.30

# BLUR_THRESHOLD = 100

# USE_FP16 = False  # True if your ONNX model supports FP16

# # =========================================================
# # PRELOAD ONNX MODEL
# # =========================================================
# def pre_load_model_onnx(model_path):

#     print("\n===================================")
#     print(f"🚀 Loading ONNX Model")
#     print("===================================\n")

#     # -----------------------------------------------------
#     # SESSION OPTIONS
#     # -----------------------------------------------------
#     sess_options = ort.SessionOptions()

#     sess_options.graph_optimization_level = (
#         ort.GraphOptimizationLevel.ORT_ENABLE_ALL
#     )

#     sess_options.execution_mode = (
#         ort.ExecutionMode.ORT_SEQUENTIAL
#     )

#     sess_options.intra_op_num_threads = 2
#     sess_options.inter_op_num_threads = 2

#     sess_options.enable_mem_pattern = True
#     sess_options.enable_mem_reuse = True

#     # -----------------------------------------------------
#     # GPU PROVIDERS
#     # -----------------------------------------------------
#     providers = [

#         (
#             "CUDAExecutionProvider",
#             {
#                 "device_id": 0,
#                 "arena_extend_strategy": "kSameAsRequested",
#                 "cudnn_conv_algo_search": "HEURISTIC",
#                 "do_copy_in_default_stream": True,
#             }
#         ),

#         "CPUExecutionProvider"
#     ]

#     # -----------------------------------------------------
#     # CREATE SESSION
#     # -----------------------------------------------------
#     session = ort.InferenceSession(
#         model_path,
#         sess_options=sess_options,
#         providers=providers
#     )

#     print(f"✅ Model Loaded: {model_path}")

#     print(
#         "🧠 Active Providers:",
#         session.get_providers()
#     )

#     # -----------------------------------------------------
#     # INPUT / OUTPUT NAMES
#     # -----------------------------------------------------
#     input_name = session.get_inputs()[0].name

#     output_name = session.get_outputs()[0].name

#     # -----------------------------------------------------
#     # MODEL INPUT SHAPE
#     # -----------------------------------------------------
#     input_shape = session.get_inputs()[0].shape

#     print(f"📐 Input Shape: {input_shape}")

#     # -----------------------------------------------------
#     # WARMUP
#     # -----------------------------------------------------
#     try:

#         print("🔥 Starting Warmup")

#         dtype = (
#             np.float16
#             if USE_FP16
#             else np.float32
#         )

#         dummy_input = np.zeros(
#             (1, 3, IMG_SIZE, IMG_SIZE),
#             dtype=dtype
#         )

#         for _ in range(3):

#             _ = session.run(
#                 [output_name],
#                 {input_name: dummy_input}
#             )

#         print("✅ Warmup Complete")

#     except Exception as e:

#         print(f"[WARNING] Warmup failed: {e}")

#     return session, input_name, output_name

# # =========================================================
# # PREPROCESS FRAME
# # =========================================================
# def preprocess_frame(frame):

#     resized = cv2.resize(frame,(IMG_SIZE, IMG_SIZE))

#     rgb = cv2.cvtColor(resized,cv2.COLOR_BGR2RGB)

#     dtype = (np.float16 if USE_FP16 else np.float32)

#     image = rgb.astype(dtype) / 255.0

#     image = np.transpose(image,(2, 0, 1))

#     image = np.expand_dims(image, axis=0 )

#     return image

# # =========================================================
# # NMS
# # =========================================================
# def non_max_suppression(boxes,scores,score_threshold,nms_threshold):

#     if len(boxes) == 0:
#         return []

#     indices = cv2.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),score_threshold,nms_threshold)

#     if len(indices) == 0:
#         return []

#     return indices.flatten()

# # =========================================================
# # RUN INFERENCE
# # =========================================================
# def run_model_inference(session,input_name,output_name,frame,conf_threshold=0.5,class_filter=None):

#     input_tensor = preprocess_frame(frame)

#     inference_start = time.time()

#     outputs = session.run([output_name],{input_name: input_tensor})[0]

#     inference_end = time.time()

#     inference_time = (inference_end - inference_start)

#     # -----------------------------------------------------
#     # OUTPUT SHAPE FIX
#     # -----------------------------------------------------
#     predictions = np.squeeze(outputs)

#     # Handle both:
#     # (84,8400) and (8400,84)
#     if predictions.shape[0] < predictions.shape[1]:

#         predictions = predictions.T

#     boxes = []
#     scores = []
#     class_ids = []

#     frame_h, frame_w = frame.shape[:2]

#     x_factor = frame_w / IMG_SIZE
#     y_factor = frame_h / IMG_SIZE

#     # -----------------------------------------------------
#     # PARSE YOLO OUTPUT
#     # -----------------------------------------------------
#     for row in predictions:

#         # YOLOv8 ONNX format
#         class_scores = row[4:]

#         class_id = np.argmax(class_scores)

#         final_score = class_scores[class_id]

#         if final_score < conf_threshold:
#             continue

#         # Class filter
#         if class_filter is not None:

#             if class_id not in class_filter:
#                 continue

#         cx, cy, w, h = row[:4]

#         x1 = int((cx - w / 2) * x_factor)
#         y1 = int((cy - h / 2) * y_factor)

#         width = int(w * x_factor)
#         height = int(h * y_factor)

#         boxes.append(
#             [x1, y1, width, height]
#         )

#         scores.append(float(final_score))

#         class_ids.append(class_id)

#     # -----------------------------------------------------
#     # EMPTY DETECTIONS
#     # -----------------------------------------------------
#     if len(boxes) == 0:

#         return (
#             np.array([]),
#             np.array([]),
#             np.array([]),
#             inference_time
#         )

#     # -----------------------------------------------------
#     # NMS
#     # -----------------------------------------------------
#     indices = non_max_suppression(
#         np.array(boxes),
#         np.array(scores),
#         conf_threshold,
#         0.45
#     )

#     final_boxes = []
#     final_scores = []
#     final_class_ids = []

#     for i in indices:

#         x, y, w, h = boxes[i]

#         final_boxes.append(
#             [x, y, x + w, y + h]
#         )

#         final_scores.append(scores[i])

#         final_class_ids.append(class_ids[i])

#     return (
#         np.array(final_boxes),
#         np.array(final_scores),
#         np.array(final_class_ids),
#         inference_time
#     )

# # =========================================================
# # OVERLAP CHECK
# # =========================================================
# def overlap(box1, box2):

#     x1, y1, x2, y2 = box1
#     a1, b1, a2, b2 = box2

#     return not (
#         x2 < a1 or
#         x1 > a2 or
#         y2 < b1 or
#         y1 > b2
#     )

# # =========================================================
# # BLUR CHECK
# # =========================================================
# def is_blurry(frame):

#     gray = cv2.cvtColor(
#         frame,
#         cv2.COLOR_BGR2GRAY
#     )

#     variance = cv2.Laplacian(
#         gray,
#         cv2.CV_64F
#     ).var()

#     return variance < BLUR_THRESHOLD

# # =========================================================
# # PROCESS VIDEO
# # =========================================================
# def process_video():

#     # -----------------------------------------------------
#     # LOAD MODELS
#     # -----------------------------------------------------
#     (stump_session,stump_input,stump_output) = pre_load_model_onnx(STUMP_MODEL_PATH)

#     (person_session, person_input,person_output) = pre_load_model_onnx(PERSON_MODEL_PATH)

#     # -----------------------------------------------------
#     # VIDEO
#     # -----------------------------------------------------
#     cap = cv2.VideoCapture(VIDEO_PATH)

#     if not cap.isOpened():

#         print("❌ Failed to open video")
#         return

#     frame_id = 0

#     print("\n===================================")
#     print("🎥 PROCESSING VIDEO")
#     print("===================================\n")

#     while True:

#         ret, frame = cap.read()

#         if not ret:
#             break

#         frame_id += 1

#         # -------------------------------------------------
#         # FRAME SKIP
#         # -------------------------------------------------
#         if frame_id % CHECK_EVERY_N_FRAMES != 0:
#             continue

#         # -------------------------------------------------
#         # BLUR CHECK
#         # -------------------------------------------------
#         if is_blurry(frame):

#             print(
#                 f"⚠️ Frame {frame_id} skipped "
#                 f"(Blurry)"
#             )

#             continue

#         print(f"\n🔍 Checking Frame: {frame_id}")

#         # -------------------------------------------------
#         # STUMP DETECTION
#         # -------------------------------------------------
#         (stump_boxes, stump_scores,_, stump_time) = run_model_inference(stump_session,stump_input,stump_output,frame,conf_threshold=STUMP_CONF)

#         # -------------------------------------------------
#         # EXACTLY 2 STUMPS
#         # -------------------------------------------------
#         if len(stump_boxes) != 2:

#             print("❌ Not exactly 2 stumps")

#             continue

#         print("✅ 2 strong stumps detected")

#         # -------------------------------------------------
#         # PERSON DETECTION
#         # -------------------------------------------------
#         (person_boxes, _, _,person_time) = run_model_inference(person_session, person_input,person_output,frame,conf_threshold=PERSON_CONF,class_filter=[0])

#         # -------------------------------------------------
#         # OVERLAP CHECK
#         # -------------------------------------------------
#         overlap_found = False

#         for stump in stump_boxes:

#             for person in person_boxes:

#                 if overlap(
#                     stump,
#                     person
#                 ):

#                     overlap_found = True
#                     break

#             if overlap_found:
#                 break

#         # -------------------------------------------------
#         # BEST FRAME FOUND
#         # -------------------------------------------------
#         if not overlap_found:

#             total_time = (
#                 stump_time +
#                 person_time
#             )

#             print(
#                 f"🏆 BEST FRAME FOUND: "
#                 f"{frame_id}"
#             )

#             print(
#                 f"⚡ Total Inference Time: "
#                 f"{total_time:.4f} sec"
#             )

#             cv2.imwrite(
#                 "best_frame.jpg",
#                 frame
#             )

#             print(
#                 "✅ Saved as best_frame.jpg"
#             )

#             break

#     cap.release()

#     cv2.destroyAllWindows()

#     print("\n✅ Finished")

# # =========================================================
# # MAIN
# # =========================================================
# if __name__ == "__main__":

#     process_video()



import cv2
import time
import numpy as np
import onnxruntime as ort
import os
from glob import glob
from datetime import datetime

# =========================================================
# CONFIG
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

STUMP_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "AI_models",
    "stump_detection_1.onnx"
)

PERSON_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "AI_models",
    "yolo11n.onnx"
)

STUMP_FOLDER = os.path.join(
    PROJECT_ROOT,
    "stump_images"
)

os.makedirs(STUMP_FOLDER, exist_ok=True)

IMG_SIZE = 416

CHECK_EVERY_N_FRAMES = 5

STUMP_CONF = 0.60
PERSON_CONF = 0.30

BLUR_THRESHOLD = 100

USE_FP16 = False

# =========================================================
# PRELOAD ONNX MODEL
# =========================================================

def pre_load_model_onnx(model_path):

    print("\n===================================")
    print(f"🚀 Loading ONNX Model")
    print("===================================\n")

    sess_options = ort.SessionOptions()

    sess_options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    sess_options.execution_mode = (
        ort.ExecutionMode.ORT_SEQUENTIAL
    )

    sess_options.intra_op_num_threads = 2
    sess_options.inter_op_num_threads = 2

    sess_options.enable_mem_pattern = True
    sess_options.enable_mem_reuse = True

    providers = [

        (
            "CUDAExecutionProvider",
            {
                "device_id": 0,
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
                "do_copy_in_default_stream": True,
            }
        ),

        "CPUExecutionProvider"
    ]

    session = ort.InferenceSession(
        model_path,
        sess_options=sess_options,
        providers=providers
    )

    print(f"✅ Model Loaded: {model_path}")

    print(
        "🧠 Active Providers:",
        session.get_providers()
    )

    input_name = session.get_inputs()[0].name

    output_name = session.get_outputs()[0].name

    input_shape = session.get_inputs()[0].shape

    print(f"📐 Input Shape: {input_shape}")

    # -----------------------------------------------------
    # WARMUP
    # -----------------------------------------------------

    try:

        print("🔥 Starting Warmup")

        dtype = (
            np.float16
            if USE_FP16
            else np.float32
        )

        dummy_input = np.zeros(
            (1, 3, IMG_SIZE, IMG_SIZE),
            dtype=dtype
        )

        for _ in range(3):

            _ = session.run(
                [output_name],
                {input_name: dummy_input}
            )

        print("✅ Warmup Complete")

    except Exception as e:

        print(f"[WARNING] Warmup failed: {e}")

    return session, input_name, output_name


# =========================================================
# GLOBAL MODEL PRELOAD
# =========================================================

(
    STUMP_SESSION,
    STUMP_INPUT,
    STUMP_OUTPUT
) = pre_load_model_onnx(STUMP_MODEL_PATH)

(
    PERSON_SESSION,
    PERSON_INPUT,
    PERSON_OUTPUT
) = pre_load_model_onnx(PERSON_MODEL_PATH)

# =========================================================
# PREPROCESS FRAME
# =========================================================

def preprocess_frame(frame):

    resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))

    rgb = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB
    )

    dtype = (
        np.float16
        if USE_FP16
        else np.float32
    )

    image = rgb.astype(dtype) / 255.0

    image = np.transpose(image, (2, 0, 1))

    image = np.expand_dims(image, axis=0)

    return image

# =========================================================
# NMS
# =========================================================

def non_max_suppression(
    boxes,
    scores,
    score_threshold,
    nms_threshold
):

    if len(boxes) == 0:
        return []

    indices = cv2.dnn.NMSBoxes(
        boxes.tolist(),
        scores.tolist(),
        score_threshold,
        nms_threshold
    )

    if len(indices) == 0:
        return []

    return indices.flatten()

# =========================================================
# RUN INFERENCE
# =========================================================

def run_model_inference(
    session,
    input_name,
    output_name,
    frame,
    conf_threshold=0.5,
    class_filter=None
):

    input_tensor = preprocess_frame(frame)

    inference_start = time.time()

    outputs = session.run(
        [output_name],
        {input_name: input_tensor}
    )[0]

    inference_end = time.time()

    inference_time = (
        inference_end - inference_start
    )

    predictions = np.squeeze(outputs)

    if predictions.shape[0] < predictions.shape[1]:

        predictions = predictions.T

    boxes = []
    scores = []
    class_ids = []

    frame_h, frame_w = frame.shape[:2]

    x_factor = frame_w / IMG_SIZE
    y_factor = frame_h / IMG_SIZE

    for row in predictions:

        class_scores = row[4:]

        class_id = np.argmax(class_scores)

        final_score = class_scores[class_id]

        if final_score < conf_threshold:
            continue

        if class_filter is not None:

            if class_id not in class_filter:
                continue

        cx, cy, w, h = row[:4]

        x1 = int((cx - w / 2) * x_factor)
        y1 = int((cy - h / 2) * y_factor)

        width = int(w * x_factor)
        height = int(h * y_factor)

        boxes.append(
            [x1, y1, width, height]
        )

        scores.append(float(final_score))

        class_ids.append(class_id)

    if len(boxes) == 0:

        return (
            np.array([]),
            np.array([]),
            np.array([]),
            inference_time
        )

    indices = non_max_suppression(
        np.array(boxes),
        np.array(scores),
        conf_threshold,
        0.45
    )

    final_boxes = []
    final_scores = []
    final_class_ids = []

    for i in indices:

        x, y, w, h = boxes[i]

        final_boxes.append(
            [x, y, x + w, y + h]
        )

        final_scores.append(scores[i])

        final_class_ids.append(class_ids[i])

    return (
        np.array(final_boxes),
        np.array(final_scores),
        np.array(final_class_ids),
        inference_time
    )

# =========================================================
# OVERLAP CHECK
# =========================================================

def overlap(box1, box2):

    x1, y1, x2, y2 = box1
    a1, b1, a2, b2 = box2

    return not (
        x2 < a1 or
        x1 > a2 or
        y2 < b1 or
        y1 > b2
    )

# =========================================================
# BLUR CHECK
# =========================================================

def is_blurry(frame):

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    variance = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    return variance < BLUR_THRESHOLD

# =========================================================
# FALLBACK STUMP IMAGE
# =========================================================

def get_last_saved_stump():

    images = glob(
        os.path.join(STUMP_FOLDER, "*.jpg")
    )

    if not images:
        return None

    latest = max(
        images,
        key=os.path.getctime
    )

    print(f"📂 Using old stump image: {latest}")

    return latest

# =========================================================
# MAIN FUNCTION
# =========================================================

def get_stump_image(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        print("❌ Failed to open video")

        return get_last_saved_stump()

    frame_id = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_id += 1

        if frame_id % CHECK_EVERY_N_FRAMES != 0:
            continue

        if is_blurry(frame):
            continue

        print(f"🔍 Checking frame: {frame_id}")

        # =====================================================
        # STUMP DETECTION
        # =====================================================

        (
            stump_boxes,
            _,
            _,
            stump_time

        ) = run_model_inference(
            STUMP_SESSION,
            STUMP_INPUT,
            STUMP_OUTPUT,
            frame,
            conf_threshold=STUMP_CONF
        )

        if len(stump_boxes) != 2:
            continue

        # =====================================================
        # PERSON DETECTION
        # =====================================================

        (
            person_boxes,
            _,
            _,
            person_time

        ) = run_model_inference(
            PERSON_SESSION,
            PERSON_INPUT,
            PERSON_OUTPUT,
            frame,
            conf_threshold=PERSON_CONF,
            class_filter=[0]
        )

        overlap_found = False

        for stump in stump_boxes:

            for person in person_boxes:

                if overlap(stump, person):

                    overlap_found = True
                    break

            if overlap_found:
                break

        # =====================================================
        # GOOD FRAME FOUND
        # =====================================================

        if not overlap_found:

            total_time = (
                stump_time +
                person_time
            )

            print(
                f"🏆 BEST FRAME FOUND: {frame_id}"
            )

            print(
                f"⚡ Total Inference Time: "
                f"{total_time:.4f} sec"
            )

            # timestamp = datetime.now().strftime(
            #     "%Y%m%d_%H%M%S"
            # )

            save_path = os.path.join(
                STUMP_FOLDER,
                f"stump_img.jpg"
            )

            cv2.imwrite(save_path, frame)

            print(f"✅ Saved stump image: {save_path}")

            cap.release()

            return save_path

    cap.release()

    print("⚠️ No stump detected from video")

    return get_last_saved_stump()