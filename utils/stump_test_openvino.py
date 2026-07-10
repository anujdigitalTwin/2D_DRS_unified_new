import cv2
import time
import numpy as np
import os
import openvino as ov

# =========================================================
# CONFIG
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

# ---------------------------------------------------------
# MODELS
# ---------------------------------------------------------

STUMP_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "AI_models",
    "stump_detection_openvino_model",
    "stump_detection.xml"
)

PERSON_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "AI_models",
    "yolo11n_openvino_model",
    "yolo11n.xml"
)

# ---------------------------------------------------------
# STUMP IMAGE FOLDER
# ---------------------------------------------------------

STUMP_FOLDER = os.path.join(
    PROJECT_ROOT,
    "stump_images"
)

os.makedirs(STUMP_FOLDER, exist_ok=True)

# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

IMG_SIZE = 640

PERSON_IMG_SIZE = 640

CHECK_EVERY_N_FRAMES = 5

STUMP_CONF = 0.25

PERSON_CONF = 0.50

BLUR_THRESHOLD = 10

USE_FP16 = False

# =========================================================
# LOAD OPENVINO MODEL
# =========================================================

def pre_load_model_openvino(model_path):

    print("\n===================================")
    print("🚀 Loading OpenVINO Model")
    print("===================================\n")

    if not os.path.exists(model_path):

        raise Exception(
            f"❌ Model not found:\n{model_path}"
        )

    core = ov.Core()

    model = core.read_model(model=model_path)

    compiled_model = core.compile_model(
        model=model,
        device_name="CPU"
    )

    input_layer = compiled_model.input(0)

    output_layer = compiled_model.output(0)

    print(f"✅ Model Loaded")

    print(f"📐 Input Shape: {input_layer.shape}")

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

        input_shape = input_layer.shape

        dummy_input = np.zeros(
            [
                int(dim)
                for dim in input_shape
            ],
            dtype=dtype
        )

        for _ in range(3):

            _ = compiled_model(
                [dummy_input]
            )[output_layer]

        print("✅ Warmup Complete")

    except Exception as e:

        print(f"⚠️ Warmup failed: {e}")

    return compiled_model, output_layer

# =========================================================
# GLOBAL MODEL PRELOAD
# =========================================================

(
    STUMP_MODEL,
    STUMP_OUTPUT
) = pre_load_model_openvino(
    STUMP_MODEL_PATH
)

(
    PERSON_MODEL,
    PERSON_OUTPUT
) = pre_load_model_openvino(
    PERSON_MODEL_PATH
)

# =========================================================
# PREPROCESS
# =========================================================

def preprocess_frame(frame, img_size):

    resized = cv2.resize(
        frame,
        (img_size, img_size)
    )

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

    image = np.transpose(
        image,
        (2, 0, 1)
    )

    image = np.expand_dims(
        image,
        axis=0
    )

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
    compiled_model,
    output_layer,
    frame,
    img_size,
    conf_threshold=0.5,
    class_filter=None
):

    input_tensor = preprocess_frame(
        frame,
        img_size
    )

    start_time = time.time()

    outputs = compiled_model(
        [input_tensor]
    )[output_layer]

    inference_time = (
        time.time() - start_time
    )

    predictions = np.squeeze(outputs)

    if predictions.shape[0] < predictions.shape[1]:

        predictions = predictions.T

    boxes = []
    scores = []
    class_ids = []

    frame_h, frame_w = frame.shape[:2]

    x_factor = frame_w / img_size
    y_factor = frame_h / img_size

    for row in predictions:

        class_scores = row[4:]

        class_id = np.argmax(class_scores)

        score = class_scores[class_id]

        if score < conf_threshold:
            continue

        # -------------------------------------------------
        # CLASS FILTER
        # -------------------------------------------------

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

        scores.append(float(score))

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

    latest = os.path.join(
        STUMP_FOLDER,
        "stump_img.jpg"
    )

    if not os.path.exists(latest):

        return None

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

        # -------------------------------------------------
        # FRAME SKIP
        # -------------------------------------------------

        if frame_id % CHECK_EVERY_N_FRAMES != 0:
            continue

        # -------------------------------------------------
        # BLUR CHECK
        # -------------------------------------------------

        # if is_blurry(frame):
        #     continue

        print(f"🔍 Checking frame: {frame_id}")

        # =====================================================
        # STUMP DETECTION
        # =====================================================

        (
            stump_boxes,
            stump_scores,
            _,
            stump_time

        ) = run_model_inference(
            STUMP_MODEL,
            STUMP_OUTPUT,
            frame,
            IMG_SIZE,
            conf_threshold=STUMP_CONF
        )

        print(f"Detected Stumps: {len(stump_boxes)}")

        # -------------------------------------------------
        # NEED AT LEAST 2 STUMPS
        # -------------------------------------------------

        if len(stump_boxes) < 2:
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
            PERSON_MODEL,
            PERSON_OUTPUT,
            frame,
            PERSON_IMG_SIZE,
            conf_threshold=PERSON_CONF,
            class_filter=[0]
        )

        # =====================================================
        # OVERLAP CHECK
        # =====================================================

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

            save_path = os.path.join(
                STUMP_FOLDER,
                "stump_img.jpg"
            )

            cv2.imwrite(
                save_path,
                frame
            )

            print(
                f"✅ Saved stump image: {save_path}"
            )

            cap.release()

            return save_path

    cap.release()

    print("⚠️ No stump detected from video")

    return get_last_saved_stump()