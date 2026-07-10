from PIL.ImageChops import overlay
import numpy as np
import cv2
from pathlib import Path

from utils.gaussian_polygon_overlay import draw_gaussian_polygon

def get_stump_height(self):
    """
    Calculate the height of the batting and bowling stump bounding boxes
    and estimate the height of a single stump.
    """

    print("========== ENTERED get_stump_height() ==========")

    print("DETECTED_BOXES:", self.DETECTED_BOXES)

    if len(self.DETECTED_BOXES) != 2:
        print("Two stump detections are required.")
        print("Current number of detections:", len(self.DETECTED_BOXES))
        return None

    print("Sorting stump detections...")

    # Sort by vertical position (top stump first)
    avg_y = [((box[1] + box[3]) / 2) for box in self.DETECTED_BOXES]
    print("Average Y values:", avg_y)

    sort_idx = np.argsort(avg_y)
    print("Sort indices:", sort_idx)

    batting_stump = self.DETECTED_BOXES[sort_idx[0]]
    bowling_stump = self.DETECTED_BOXES[sort_idx[1]]

    print("Batting Stump :", batting_stump)
    print("Bowling Stump :", bowling_stump)

    x1a, y1a, x2a, y2a = batting_stump
    x1b, y1b, x2b, y2b = bowling_stump

    print("Batting coordinates:", x1a, y1a, x2a, y2a)
    print("Bowling coordinates:", x1b, y1b, x2b, y2b)

    batting_width = x2a - x1a
    bowling_width = x2b - x1b

    print("Batting Width :", batting_width)
    print("Bowling Width :", bowling_width)

    # Width of one stump (5 stumps)
    batting_stump_width = batting_width / 5
    bowling_stump_width = bowling_width / 5

    try:
        img_path = getattr(self, 'stump_img_path', self.two_boxes_image)
        img = cv2.imread(img_path)

        if img is None:
            raise FileNotFoundError("Image not found")

        # Work directly in BGR
        final_img = img.copy()
        img_h, img_w = final_img.shape[:2]
    except Exception as exc:
        print(f"Failed to load image for stump size drawing: {exc}")
        final_img = None

    if final_img is not None:
        overlay = final_img.copy()
        colors = [
            (0, 0, 255),      # Red
            (0, 255, 0),      # Green
            (255, 0, 0),      # Blue
            (0, 255, 255),    # Yellow
            (255, 255, 0),    # Cyan
        ]

        for i in range(5):
            offset = i

            stump_tl_side_1 = (x1a + offset * batting_stump_width, y1a)

            stump_tl_side_2 = (x1a + (offset + 1) * batting_stump_width,y1a)

            stump_ll_side_1 = (x2a + offset * batting_stump_width,y2a)
            stump_ll_side_2 = (x2a + (offset + 1) * batting_stump_width,y2a)    


            pts = np.array([
                stump_tl_side_1,
                stump_tl_side_2,
                stump_ll_side_2,
                stump_ll_side_1
            ], dtype=np.int32)

            cv2.fillConvexPoly(overlay, pts, colors[i])
            cv2.addWeighted(
                                overlay,
                                0.5,
                                final_img,
                                0.5,
                                0,
                                final_img
                        )

        # ================= RE-OVERLAY STUMPS =================
        # for box in self.DETECTED_BOXES:
        #     sx1 = max(0, int(box[0]))
        #     sy1 = max(0, int(box[1]))
        #     sx2 = min(img.shape[1], int(box[2]))
        #     sy2 = min(img.shape[0], int(box[3]))

        #     if sx2 > sx1 and sy2 > sy1:
        #         final_img[sy1:sy2, sx1:sx2] = img[sy1:sy2, sx1:sx2]

        overlay_path = (
            Path(img_path).parent /
            f"{Path(img_path).stem}_stump_height_overlay_new.png"
        )

        cv2.imwrite(str(overlay_path), final_img)
        print(f"✅ Stump overlay saved to: {overlay_path}")

    print("Single Batting Stump Width :", batting_stump_width)
    print("Single Bowling Stump Width :", bowling_stump_width)
    print("========== EXITING get_stump_height() ==========")

    print("Returning stump information...")

    return {
        "batting_stump": batting_stump,
        "bowling_stump": bowling_stump,
        "batting_stump_width": batting_stump_width,
        "bowling_stump_width": bowling_stump_width,
        "batting_stump_size": batting_stump_width,
        "bowling_stump_size": bowling_stump_width,
    }