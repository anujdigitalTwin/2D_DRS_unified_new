#!/usr/bin/env python3
"""
Simple utility to draw bounding boxes on an image and save the result beside
it.

Usage:
    python plot_stumps.py /path/to/image "x1,y1,x2,y2;x1,y1,x2,y2"

Example:
    python plot_stumps.py output/.../stump.jpg "633,561,690,719;645,215,687,321"
"""

import sys
import os
import cv2

def parse_bboxes(arg: str):
    boxes = []
    for part in arg.split(";"):
        if not part.strip():
            continue
        coords = part.split(",")
        if len(coords) != 4:
            raise ValueError(f"invalid bbox '{part}'")
        boxes.append(tuple(int(c) for c in coords))
    return boxes


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)

    img_path = sys.argv[1]
    bboxes_arg = sys.argv[2]

    if not os.path.isfile(img_path):
        print(f"image not found: {img_path}")
        sys.exit(1)

    try:
        bboxes = parse_bboxes(bboxes_arg)
    except Exception as e:
        print(f"failed to parse bbox list: {e}")
        sys.exit(1)

    img = cv2.imread(img_path)
    if img is None:
        print(f"failed to read image: {img_path}")
        sys.exit(1)

    # draw boxes in green
    for (x1, y1, x2, y2) in bboxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    dirname = os.path.dirname(img_path)
    basename = os.path.basename(img_path)
    name, ext = os.path.splitext(basename)
    out_path = os.path.join(dirname, f"{name}_bboxes{ext}")

    cv2.imwrite(out_path, img)
    print(f"saved annotated image to {out_path}")


if __name__ == "__main__":
    main()
