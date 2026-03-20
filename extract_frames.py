from pathlib import Path

import cv2


def extract_frames(video_path: Path) -> int:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    frames_dir = video_path.parent / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    frame_index = 1

    while True:
        success, frame = capture.read()
        if not success:
            break

        output_file = frames_dir / f"{frame_index:03d}.jpg"
        write_ok = cv2.imwrite(str(output_file), frame)
        if not write_ok:
            capture.release()
            raise RuntimeError(f"Failed to write frame: {output_file}")

        frame_index += 1

    capture.release()
    return frame_index - 1


if __name__ == "__main__":
    target_video = Path(
        "/mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/output/20260308071120_v4_modified/annotated_delivery.mp4"
    )
    total = extract_frames(target_video)
    print(f"Extracted {total} frames to {target_video.parent / 'frames'}")