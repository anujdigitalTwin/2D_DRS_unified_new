from PIL.ImageChops import overlay
import numpy as np
import cv2
from pathlib import Path
import os

from utils.gaussian_polygon_overlay import draw_gaussian_polygon

def get_stump_size(self):
    """
    Calculate the width of the batting and bowling stump bounding boxes
    and estimate the width of a single stump.
    """
    print("========== ENTERED get_stump_size() ==========")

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

    batting_stump_size = batting_width / 5
    bowling_stump_size = bowling_width / 5

    # Centre of the middle stump
    bat_middle_x = x1a + batting_width / 2 #x1a + 2 * batting_stump_size
    bowl_middle_x = x1b + bowling_width / 2 #x1b + 2 * bowling_stump_size

    print("PITCH_POINT     :", self.PITCH_POINT)
    print("BALL_LINE_POINT :", self.BALL_LINE_POINT)
    print("Bat middle x    :", bat_middle_x)
    print("Bowl middle x   :", bowl_middle_x)

    ball_line = None

    if final_img is not None:
        overlay = final_img.copy()

        colors = [
            (0, 0, 255),      # Red
            (8, 17, 25),      # Green
            (128, 128, 240),      # Blue
            (14, 128, 20),     # Yellow
            (0, 0, 128),
            (50, 55, 139),      
            (0, 255, 0),      
            (255, 0, 0),      
            (0, 140, 255),     
            (11, 134, 184),
            (15, 140, 205),      # Red
            (10, 255, 70),      # Green
            (255, 25, 50),      # Blue
            (144, 255, 255),     # Yellow
            (100, 77, 77),
            (0, 0, 255),      # Red
            (0, 255, 0),      # Green
            (255, 0, 0),      # Blue
            (0, 255, 255),     # Yellow
            (120, 77, 47),
            (40, 60, 205),      # Red
            (60, 205, 100),      # Green
            (255, 0, 0),      # Blue
            (0, 255, 255),     # Yellow
            (10, 7, 7)        
            ]
        
        ball_pt = (
            (float(self.BALL_LINE_POINT[0])),
            (float(self.BALL_LINE_POINT[1]))
        )

        right_strip_names = [
        "Middle Stump",
        "Leg Stump",
        "2nd Leg Stump",
        "3rd Leg Stump",
        "4th Leg Stump",
        "5th Leg Stump",
        "6th Leg Stump",
        "7th Leg Stump",
        "8th Leg Stump",
        "9th Leg Stump",
        "10th Leg Stump",
        ]
        left_strip_names = [
        "Middle Stump",
        "Off Stump",
        "2nd Off Stump",
        "3rd Off Stump",
        "4th Off Stump",
        "5th Off Stump",
        "6th Off Stump",
        "7th Off Stump",
        "8th Off Stump",
        "9th Off Stump",
        "10th Off Stump",
        ]

        if self.batsman_side:          # Right-handed batsman
            right_names = right_strip_names
            left_names = left_strip_names
            right_beyond = "Right Beyond 10th Stump"
            left_beyond = "Left Beyond 10th Stump"
        else:                          # Left-handed batsman
            right_names = left_strip_names
            left_names = right_strip_names
            right_beyond = "Left Beyond 10th Stump"
            left_beyond = "Right Beyond 10th Stump"

        def _strip_name(index, names, beyond_name):
            if index < len(names):
                return names[index]
            return beyond_name

        for i in range(25):

            offset = i

            bat_start = (
                bat_middle_x + offset * batting_stump_size,
                y2a
            )

            bat_end = (
                bat_middle_x + (offset + 1) * batting_stump_size,
                y2a
            )

            bowl_start = (
                bowl_middle_x + offset * bowling_stump_size,
                y2b
            )

            bowl_end = (
                bowl_middle_x + (offset + 1) * bowling_stump_size,
                y2b
            )

            pts = np.array([
                bat_start,
                bowl_start,
                bowl_end,
                bat_end
            ], dtype=np.int32)

            cv2.fillConvexPoly(overlay, pts, colors[i])

            if ball_line is None and cv2.pointPolygonTest(pts, ball_pt, False) >= 0:
                ball_line = _strip_name(
                    i,
                    right_names,
                    right_beyond
                )
                print("RIGHT STRIP MATCH:", i)
                

        for i in range(25):

            offset = i

            bat_start = (
                bat_middle_x - offset * batting_stump_size,
                y2a
            )

            bat_end = (
                bat_middle_x - (offset + 1) * batting_stump_size,
                y2a
            )

            bowl_start = (
                bowl_middle_x - offset * bowling_stump_size,
                y2b
            )

            bowl_end = (
                bowl_middle_x - (offset + 1) * bowling_stump_size,
                y2b
            )

            pts = np.array([
                bat_start,
                bowl_start,
                bowl_end,
                bat_end
            ], dtype=np.int32)

            cv2.fillConvexPoly(overlay, pts, colors[i])

            if cv2.pointPolygonTest(pts, ball_pt, False) >= 0:
                print(f"LEFT MATCH strip={i}")
                print("Polygon:", pts.tolist())
                print("Ball:", ball_pt)

            if ball_line is None and cv2.pointPolygonTest(pts, ball_pt, False) >= 0:
                ball_line = _strip_name(
                    i,
                    left_names,
                    left_beyond
                )

        cv2.addWeighted(overlay, 0.5, final_img, 0.5, 0, final_img)

        if ball_line is not None:
            print(f"✅ Ball Line: {ball_line}")

            ball_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "images",
                "ball.png"
            )

            ball_cv = cv2.imread(ball_path, cv2.IMREAD_UNCHANGED)

            if ball_cv is not None:

                bs = 25

                ball_cv = cv2.resize(ball_cv, (bs, bs))

                bx = int(ball_pt[0] - bs // 2)
                by = int(ball_pt[1] - bs // 2)

                if (
                    0 <= bx < final_img.shape[1] - bs
                    and
                    0 <= by < final_img.shape[0] - bs
                ):

                    # ================= SHADOW =================

                    shadow_layer = final_img.copy()

                    shadow_center = (
                        bx + bs // 2 - 3,
                        by + bs // 2
                    )

                    cv2.circle(
                        shadow_layer,
                        shadow_center,
                        int(bs * 0.40),
                        (0, 0, 0),
                        -1,
                        cv2.LINE_AA
                    )

                    shadow_layer = cv2.GaussianBlur(
                        shadow_layer,
                        (15, 15),
                        0
                    )

                    final_img = cv2.addWeighted(
                        shadow_layer,
                        0.40,
                        final_img,
                        0.60,
                        0
                    )

                    # ================= BALL PNG =================

                    alpha_ball = ball_cv[:, :, 3] / 255.0

                    for c in range(3):
                        final_img[
                            by:by + bs,
                            bx:bx + bs,
                            c
                        ] = (
                            alpha_ball * ball_cv[:, :, c]
                            +
                            (1 - alpha_ball)
                            * final_img[
                                by:by + bs,
                                bx:bx + bs,
                                c
                            ]
                        )

                    # Optional: Write strip name beside the ball
                    cv2.putText(
                        final_img,
                        ball_line,
                        (bx + bs + 5, by),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA
                    )

        # ================= RE-OVERLAY STUMPS =================
        for box in self.DETECTED_BOXES:
            sx1 = max(0, int(box[0]))
            sy1 = max(0, int(box[1]))
            sx2 = min(img.shape[1], int(box[2]))
            sy2 = min(img.shape[0], int(box[3]))

            if sx2 > sx1 and sy2 > sy1:
                final_img[sy1:sy2, sx1:sx2] = img[sy1:sy2, sx1:sx2]

        overlay_path = (
            Path(img_path).parent /
            f"{Path(img_path).stem}_stump_overlay_new.png"
        )

        cv2.imwrite(str(overlay_path), final_img)

        self.stump_overlay_path = str(overlay_path)
        print(f"✅ Stump overlay saved to: {overlay_path}")


    print("Single Batting Stump Width :", batting_stump_size)
    print("Single Bowling Stump Width :", bowling_stump_size)
    print("========== EXITING get_stump_size() ==========")

    print("Returning stump information...")

    return {
        "batting_stump": batting_stump,
        "bowling_stump": bowling_stump,
        "batting_width": batting_width,
        "bowling_width": bowling_width,
        "batting_stump_size": batting_stump_size,
        "bowling_stump_size": bowling_stump_size,
        "ball_line": ball_line,
    }