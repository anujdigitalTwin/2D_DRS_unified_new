import cv2

def stitch_cropped_into_full(full_video_path, cropped_video_path, top_left, bottom_right, output_path="stitched_video.mp4"):
    """
    Inserts frames from a cropped video into the corresponding region of a full-sized video.

    Args:
        full_video_path (str): Path to the full-size base video.
        cropped_video_path (str): Path to the cropped video.
        top_left (tuple): (x1, y1) top-left coordinates where the cropped video should be placed.
        bottom_right (tuple): (x2, y2) bottom-right coordinates defining the region size.
        output_path (str): Path to save the resulting stitched video.
    """
    # --- Load full-size video ---
    full_cap = cv2.VideoCapture(full_video_path)
    if not full_cap.isOpened():
        raise FileNotFoundError(f"Full video not found: {full_video_path}")

    full_fps = full_cap.get(cv2.CAP_PROP_FPS)
    full_width = int(full_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    full_height = int(full_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    full_frame_count = int(full_cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # --- Load cropped video ---
    crop_cap = cv2.VideoCapture(cropped_video_path)
    if not crop_cap.isOpened():
        raise FileNotFoundError(f"Cropped video not found: {cropped_video_path}")

    crop_fps = crop_cap.get(cv2.CAP_PROP_FPS)
    crop_width = int(crop_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    crop_height = int(crop_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    crop_frame_count = int(crop_cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # --- Validate FPS compatibility ---
    if abs(full_fps - crop_fps) > 0.1:
        print(f"⚠️ Warning: FPS mismatch ({full_fps:.2f} vs {crop_fps:.2f}). Proceeding with full video FPS.")

    # --- Define output writer ---
    fourcc = cv2.VideoWriter_fourcc(*"mjpg")
    out = cv2.VideoWriter(output_path, fourcc, full_fps, (full_width, full_height))

    # --- Calculate placement coordinates ---
    x1, y1 = top_left
    x2, y2 = bottom_right
    target_w = x2 - x1
    target_h = y2 - y1

    # --- Frame stitching loop ---
    frame_idx = 0
    while True:
        ret_full, full_frame = full_cap.read()
        ret_crop, crop_frame = crop_cap.read()

        # Stop when full video ends
        if not ret_full:
            break

        # If cropped video ends early, keep last frame frozen
        if not ret_crop:
            crop_cap.set(cv2.CAP_PROP_POS_FRAMES, crop_frame_count - 1)
            ret_crop, crop_frame = crop_cap.read()

        # Resize cropped frame if needed
        if (crop_width, crop_height) != (target_w, target_h):
            crop_frame = cv2.resize(crop_frame, (target_w, target_h))

        # Insert cropped frame into full frame
        full_frame[y1:y2, x1:x2] = crop_frame

        out.write(full_frame)
        frame_idx += 1

        # Optional: stop if both videos are done
        if frame_idx >= min(full_frame_count, crop_frame_count):
            break

    # --- Cleanup ---
    full_cap.release()
    crop_cap.release()
    out.release()
    print(f"✅ Stitched video saved to {output_path}")


"""
# Example usage
# stitch_cropped_into_full(
#     full_video_path="full_video.mp4",
#     cropped_video_path="cropped_video.mp4",
#     top_left=(100, 50),
#     bottom_right=(500, 400),
#     output_path="stitched_output.mp4"
# )
"""