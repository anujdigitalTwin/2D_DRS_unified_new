import numpy as np
import cv2
import os
from utils.convert_to_720 import _convert_inputs_to_720p

def mask_video_except_roi(
    self,
    mask_color=(0, 0, 0)
):
    """
    Masks the entire video except a rectangular ROI and writes a new video.

    Args:
        input_video_path (str): Path to input video
        output_video_path (str): Path to output masked video
        roi (tuple): (x, y, w, h) rectangle to keep visible
        mask_color (tuple): BGR color for mask (default: black)
    """
    avg_y = [((box[1] + box[3]) / 2) for box in self.DETECTED_BOXES]
    sort_idx = np.argsort(avg_y)
    batting_stump = self.DETECTED_BOXES[sort_idx[0]]  # Nearer stumps (higher avg y)
    bowling_stump = self.DETECTED_BOXES[sort_idx[1]]

    ylimit = bowling_stump[3]
    xright =  max([box[0] for box in self.DETECTED_BOXES]) + 7 * (bowling_stump[2] - bowling_stump[0])
    xleft =  min([box[0] for box in self.DETECTED_BOXES]) - 7 * (bowling_stump[2] - bowling_stump[0])
    # w = min(w, width - x)
    # h = min(h, height - y)
    width = int(self.frames[0].shape[1])
    height = int(self.frames[0].shape[0])
    print(f"Video dimensions: width={width}, height={height}")
    print(f"Calculated ROI - xleft: {xleft}, xright: {xright}, ylimit: {ylimit}")
    roi = (max(0, int(xleft)), 0, min(int(xright - xleft), width - max(0, int(xleft))), min(int(ylimit), height))
    print(f"Masking with ROI: {roi}")
    cap = cv2.VideoCapture(self.input_video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {self.input_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_video_path = os.path.join(self.output_dir, "masked_" + os.path.basename(self.input_video_path))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))

    x, y, w, h = roi

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Create full mask
        masked_frame = frame.copy()
        masked_frame[:, :] = mask_color

        # Copy ROI from original frame
        masked_frame[y:y+h, x:x+w] = frame[y:y+h, x:x+w]

        out.write(masked_frame)

    cap.release()
    out.release()

    print(f"Masked video saved to: {out_video_path}")
    return out_video_path







def extract_masked_region_video_and_image(self):
    """
    Extracts only the ROI region from the video and stump image,
    writes cropped outputs, and returns both output paths.
    """

    # ---- ROI calculation (unchanged logic) ----
    avg_y = [((box[1] + box[3]) / 2) for box in self.DETECTED_BOXES]
    sort_idx = np.argsort(avg_y)

    batting_stump = self.DETECTED_BOXES[sort_idx[0]]
    bowling_stump = self.DETECTED_BOXES[sort_idx[1]]

    ylimit = bowling_stump[3]
    xright = max([box[0] for box in self.DETECTED_BOXES]) + \
             7 * (bowling_stump[2] - bowling_stump[0])
    xleft = min([box[0] for box in self.DETECTED_BOXES]) - \
            7 * (bowling_stump[2] - bowling_stump[0])

    frame_height, frame_width = cv2.imread(self.stump_img_path).shape[:2]

    x = max(0, int(xleft))
    y = 0
    w = min(int(xright - xleft), frame_width - x)
    h = min(int(ylimit), frame_height)

    roi = (x, y, w, h)
    print(f"Extracting ROI with: {roi}")

    # ---- VIDEO PROCESSING ----
    cap = cv2.VideoCapture(self.input_video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {self.input_video_path}")

    fps = int(cap.get(cv2.CAP_PROP_FPS))

    roi_video_path = os.path.join(
        self.output_dir,
        "roi_" + os.path.basename(self.input_video_path)
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(roi_video_path, fourcc, fps, (w, h))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        roi_frame = frame[y:y+h, x:x+w]
        out.write(roi_frame)

    cap.release()
    out.release()

    print(f"ROI video saved to: {roi_video_path}")

    # ---- STUMP IMAGE PROCESSING ----
    stump_img = cv2.imread(self.stump_img_path)
    if stump_img is None:
        raise IOError(f"Cannot read stump image: {self.stump_img_path}")

    img_h, img_w = stump_img.shape[:2]

    # Safety clamp in case image size differs slightly
    img_x = min(x, img_w - 1)
    img_w_roi = min(w, img_w - img_x)
    img_h_roi = min(h, img_h)

    roi_stump_img = stump_img[y:y+img_h_roi, img_x:img_x+img_w_roi]

    roi_image_path = os.path.join(
        self.output_dir,
        "roi_" + os.path.basename(self.stump_img_path)
    )

    cv2.imwrite(roi_image_path, roi_stump_img)

    print(f"ROI stump image saved to: {roi_image_path}")
    
    roi_video_path, roi_image_path = _convert_inputs_to_720p(
        input_video_path=roi_video_path,
        stump_img_path=roi_image_path,
        output_dir=self.output_dir
    )
    print("➡ Converted ROI video path:", roi_video_path)
    print
    return roi_video_path, roi_image_path
