import numpy as np
import cv2


def gamma_correction(image, gamma=1.5):
    """Apply gamma correction to an image.

    gamma > 1 makes the image darker (reduces exposure).
    """
    inv_gamma = 1.0 / gamma
    table = np.array([
        ((i / 255.0) ** inv_gamma) * 255 for i in np.arange(256)
    ]).astype("uint8")
    return cv2.LUT(image, table)


def create_gamma_video(input_path: str, output_path: str, gamma: float):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to create output video: {output_path}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = gamma_correction(frame, gamma=gamma)
        writer.write(frame)

    cap.release()
    writer.release()
