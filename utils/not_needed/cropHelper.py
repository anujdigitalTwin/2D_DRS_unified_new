import cv2
import os

def crop_image(image_path, top_left, bottom_right, output_path="cropped_image.jpg"):
    # Read the image
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    x1, y1 = top_left
    x2, y2 = bottom_right

    # Crop
    cropped = img[y1:y2, x1:x2]

    # Save
    cv2.imwrite(output_path, cropped)
    print(f"Cropped image saved to {output_path}")


def crop_video(video_path, top_left, bottom_right, output_path="cropped_video.mp4"):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video not found: {video_path}")

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    # print(fps)
    # fps = 60
    # fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fourcc = cv2.VideoWriter_fourcc(*'mjpg')

    x1, y1 = top_left
    x2, y2 = bottom_right
    width, height = x2 - x1, y2 - y1

    # Video writer
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    # out = ffmpegcv.VideoWriter('output.mp4', 'libx265', fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Crop each frame
        cropped_frame = frame[y1:y2, x1:x2]

        out.write(cropped_frame)

    cap.release()
    out.release()
    print(f"Cropped video saved to {output_path}")

""""
# Example usage
img_path = "input.png"
video_path = "input.mp4"

# Define crop region
top_left = (700, 100)      # (x1, y1)
bottom_right = (1350, 800) # (x2, y2)

crop_image(img_path, top_left, bottom_right, "output_image.jpg")
crop_video(video_path, top_left, bottom_right, "output_video.mp4")
"""