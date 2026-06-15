import argparse
import json
import os
from pathlib import Path

import cv2
from ultralytics import YOLO

from dotenv import load_dotenv,find_dotenv
print("Looking for .env file at:", find_dotenv())
load_dotenv()

def detect_stumps(image_path: Path, model_path: Path, conf: float = 0.25):
    model = YOLO(str(model_path))
    results = model(str(image_path), conf=conf, verbose=False)

    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is None or boxes.xyxy is None:
            continue

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy() if boxes.conf is not None else []
        cls_ids = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else []

        for index, box in enumerate(xyxy):
            x1, y1, x2, y2 = map(int, box)
            score = float(confs[index]) if len(confs) > index else None
            class_id = int(cls_ids[index]) if len(cls_ids) > index else None

            detections.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "confidence": score,
                    "class_id": class_id,
                }
            )

    return results, detections


def main():
    repo_root = Path(__file__).resolve().parents[1]
    # default_model = repo_root / "AI_models" / "stump_detection.pt"
    default_model = os.path.join(os.getenv("STUMP_DETECTION_MODEL_PATH", repo_root / "AI_models/stump-detection"), "stump-detection.pt")
    default_image = repo_root / "output" / "test_outputs" / "stump.jpg"
    default_annotated = repo_root / "output" / "test_outputs" / "stump_detections.jpg"
    default_json = repo_root / "output" / "test_outputs" / "stump_detections.json"

    parser = argparse.ArgumentParser(description="Detect cricket stumps and return bbox coordinates")
    parser.add_argument("--image", type=Path, default=default_image, help="Path to input image")
    parser.add_argument("--model", type=Path, default=default_model, help="Path to YOLO stump model")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--save-image", type=Path, default=default_annotated, help="Path to save annotated image")
    parser.add_argument("--save-json", type=Path, default=default_json, help="Path to save detections JSON")
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Model file not found: {args.model}")
    if not args.image.exists():
        raise FileNotFoundError(f"Image file not found: {args.image}")

    results, detections = detect_stumps(args.image, args.model, conf=args.conf)

    args.save_image.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.parent.mkdir(parents=True, exist_ok=True)

    annotated = results[0].plot() if results else cv2.imread(str(args.image))
    cv2.imwrite(str(args.save_image), annotated)

    with open(args.save_json, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "image": str(args.image),
                "model": str(args.model),
                "count": len(detections),
                "detections": detections,
                "bboxes": [item["bbox"] for item in detections],
            },
            handle,
            indent=2,
        )

    print(f"Image: {args.image}")
    print(f"Model: {args.model}")
    print(f"Detections: {len(detections)}")
    print("BBoxes:")
    for item in detections:
        print(item["bbox"])
    print(f"Annotated image saved to: {args.save_image}")
    print(f"Detection JSON saved to: {args.save_json}")


if __name__ == "__main__":
    main()

