import numpy as np
import cv2
import os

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

