import cv2

# --- Input video path ---
video_path = r"input_ground_red.mp4"
output_path = r"stump-red.png"

# --- Open the video ---
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise IOError(f"Cannot open video: {video_path}")

# --- Get total frame count ---
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# --- Go to the last frame ---
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)

# --- Read the frame ---
ret, frame = cap.read()
if not ret:
    raise ValueError("Failed to read the last frame.")

# --- Save as PNG ---
cv2.imwrite(output_path, frame)

# --- Clean up ---
cap.release()
print(f"Last frame saved as {output_path}")
