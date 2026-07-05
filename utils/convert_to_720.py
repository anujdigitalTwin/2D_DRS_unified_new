import os
import cv2
import numpy as np

def _convert_inputs_to_720p(input_video_path, stump_img_path, output_dir=None, TARGET_W=2560, TARGET_H=1440):
        os.makedirs(output_dir, exist_ok=True)

        # TARGET_W, TARGET_H = 1280, 720

        # -------------------------
        # Helper: resize with padding
        # -------------------------
        def resize_with_padding(img, target_w, target_h):
            h, w = img.shape[:2]
            scale = min(target_w / w, target_h / h)

            new_w, new_h = int(w * scale), int(h * scale)
            resized = cv2.resize(img, (new_w, new_h))

            canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            x_offset = (target_w - new_w) // 2
            y_offset = (target_h - new_h) // 2

            canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
            return canvas

        # =========================
        # 1. Convert VIDEO
        # =========================
        video_out_path = os.path.join(output_dir, "input.mp4")

        cap = cv2.VideoCapture(input_video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {input_video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            video_out_path, fourcc, fps, (TARGET_W, TARGET_H)
        )

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_720p = resize_with_padding(frame, TARGET_W, TARGET_H)
            writer.write(frame_720p)

        cap.release()
        writer.release()

        # self.input_video_path = video_out_path

        # =========================
        # 2. Convert STUMP IMAGE
        # =========================
        img = cv2.imread(stump_img_path)
        if img is None:
            raise RuntimeError(f"Cannot read image: {stump_img_path}")

        img_720p = resize_with_padding(img, TARGET_W, TARGET_H)
        image_out_path = os.path.join(output_dir, "stump.jpg")

        cv2.imwrite(image_out_path, img_720p)
        # stump_img_path = image_out_path

        print("✔ 720p Conversion completed")
        # print("Video:", input_video_path)
        # print("Image:", stump_img_path)
        return video_out_path, image_out_path