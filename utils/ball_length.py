import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

def ball_length(self):
    REAL_PITCH_LENGTH = 20.12
    
    if self.PITCH_POINT is None or len(self.DETECTED_BOXES) < 2:
        print("Insufficient data for ball length calculation.")
        return None, None

    def line_from_points(p1, p2):
        p1 = np.array([p1[0], p1[1], 1.0])
        p2 = np.array([p2[0], p2[1], 1.0])
        return np.cross(p1, p2)

    def dist_pixels(p1, p2):
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    # def get_y_at_distance(start_y, end_y, distance_m,
    #                     pitch_length_m=20.12):
    #     ratio = distance_m / pitch_length_m
    #     return int(start_y + ratio * (end_y - start_y))

    def point_on_pitch_edge(x_top, y_top, x_bottom, y_bottom, distance_m):
        ratio = distance_m / REAL_PITCH_LENGTH

        x = x_top + ratio * (x_bottom - x_top)
        y = y_top + ratio * (y_bottom - y_top)

        return x, y

    # ====================== STUMP COORDINATES ======================
    avg_y = [((box[1] + box[3]) / 2) for box in self.DETECTED_BOXES]
    sort_idx = np.argsort(avg_y)
    batting_stump = self.DETECTED_BOXES[sort_idx[0]]
    bowling_stump = self.DETECTED_BOXES[sort_idx[1]]

    print(f"Batting Stump: {batting_stump}")

    x1, y1 = batting_stump[0], batting_stump[3]
    x2, y2 = bowling_stump[0], bowling_stump[3]
    x3, y3 = batting_stump[2], batting_stump[3]
    x4, y4 = bowling_stump[2], bowling_stump[3]

    stump1_width = batting_stump[2] - batting_stump[0]
    stump2_width = bowling_stump[2] - bowling_stump[0]

    L1 = line_from_points((x1, y1), (x2, y2))
    L2 = line_from_points((x3, y3), (x4, y4))

    vp = np.cross(L1, L2) / np.cross(L1, L2)[2]

    px = x1 + (self.PITCH_POINT[1] - y1) * (x2 - x1) / (y2 - y1)
    pitch_point = (px, self.PITCH_POINT[1])

    # Ball length calculation
    pitch_to_vp = dist_pixels(pitch_point, vp[:2])
    bowl_to_vp = dist_pixels((bowling_stump[0], bowling_stump[3]), vp[:2])
    pitch_to_bat = dist_pixels(pitch_point, (batting_stump[0], batting_stump[3]))
    bat_to_bowl = dist_pixels((batting_stump[0], batting_stump[3]), (bowling_stump[0], bowling_stump[3]))

    length_of_ball = REAL_PITCH_LENGTH * pitch_to_bat * bowl_to_vp / (pitch_to_vp * bat_to_bowl)

    # if length_of_ball < 3.66:
    #     length_category = "Full Toss / Yorker"
    # elif length_of_ball < 6.1:
    #     length_category = "Slot"
    # elif length_of_ball < 9.14:
    #     length_category = "Good Length"
    # elif length_of_ball < 14.0:
    #     length_category = "Back of Length"
    # else:
    #     length_category = "Short"

    if length_of_ball <= 2:
        length_category = "Full Toss"
    elif 2 < length_of_ball <= 4:
        length_category = "Yorker"
    elif 4 < length_of_ball < 6:
        length_category = "Full Length"
    elif 6 < length_of_ball < 8:
        length_category = "Good Length"
    else:
        length_category = "Short"

    # ====================== ROI LOGIC (for consistent boundaries) ======================
    ylimit = bowling_stump[3]
    stump_width = bowling_stump[2] - bowling_stump[0]
    xright = max([box[0] for box in self.DETECTED_BOXES])
    xleft = min([box[0] for box in self.DETECTED_BOXES])

    # ====================== OVERLAY ON ORIGINAL IMAGE ======================
    try:
        img_path = getattr(self, 'stump_img_path', self.two_boxes_image)
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError("Image not found")

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb).convert("RGBA")
        overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        try:
            font = ImageFont.truetype("C:\Windows\Fonts\GOTHICB.TTF", 20)
        except:
            font = ImageFont.load_default()

        stump_width = bowling_stump[2] - bowling_stump[0]

        xright = max(box[0] for box in self.DETECTED_BOXES) + 7 * stump_width
        xleft  = min(box[0] for box in self.DETECTED_BOXES) - 7 * stump_width

        # Clamp to image boundaries
        img_h, img_w = img.shape[:2]

        xleft = max(0, int(xleft))
        xright = min(img_w, int(xright))

        # Use same vertical limit
        top_y = int(y1)
        bottom_y = int(y2)

        # left_bat = (xleft, top_y)
        # left_bowl = (xleft, bottom_y)

        # right_bat = (xright, top_y)
        # right_bowl = (xright, bottom_y)



        # Zones (Quadrilaterals)
        zones = {
            "Full Toss": (0.0, 2),
            "Yorker": (2, 4),
            "Full Length": (4, 6),
            "Good Length": (6, 8),
            "Short": (8, 20.12)
        }

        colors = {
            "Full Toss": (255, 0, 0, 255),
            "Yorker": (255,116, 63,255),
            "Full Length": (0, 118, 0, 255),
            "Good Length": (80, 210, 80, 255),
            "Short": (0, 120, 180, 100)
        }
        # Same trapezoid logic as your working OpenCV code
        stump1_width = batting_stump[2] - batting_stump[0]
        stump2_width = bowling_stump[2] - bowling_stump[0]
        i = 5
        top_left_x = x1 - i * stump1_width
        top_right_x = x3 + i * stump1_width

        bottom_left_x = x2 - i * stump2_width
        bottom_right_x = x4 + i * stump2_width

        pitch_top_y = y1
        pitch_bottom_y = y2 #+ length_expand

        for zone_name, (start_m, end_m) in zones.items():
            left_start, start_y = point_on_pitch_edge(
                top_left_x, pitch_top_y,
                bottom_left_x, pitch_bottom_y,
                start_m
            )

            left_end, end_y = point_on_pitch_edge(
                top_left_x, pitch_top_y,
                bottom_left_x, pitch_bottom_y,
                end_m
            )

            right_start, _ = point_on_pitch_edge(
                top_right_x, pitch_top_y,
                bottom_right_x, pitch_bottom_y,
                start_m
            )

            right_end, _ = point_on_pitch_edge(
                top_right_x, pitch_top_y,
                bottom_right_x, pitch_bottom_y,
                end_m
            )


            pts = [
                (int(left_start), start_y),
                (int(right_start), start_y),
                (int(right_end), end_y),
                (int(left_end), end_y)
            ]

            # draw.polygon(pts, fill=colors[zone_name])
            # thick = 6 if zone_name == length_category else 3
            # draw.line(pts + [pts[0]], fill=(255, 255, 255, 255), width=thick)

            # text_x = int((left_start + right_start + left_end + right_end) / 4)
            # text_y = (start_y + end_y) // 2 - 12
            # # draw.text((text_x - 78, text_y + 3), zone_name, font=font, fill=(0, 0, 0, 0))
            # draw.text((text_x - 78, text_y + 3), zone_name, font=font, fill=(0, 0, 0))
            # # Draw several times to make it thicker

            # bbox = draw.textbbox((0, 0), zone_name, font=font)
            # text_w = bbox[2] - bbox[0]

            # Draw the colored zone
            draw.polygon(pts, fill=colors[zone_name])

            # Draw the border
            # thick = 6 if zone_name == length_category else 3
            thick = 3
            draw.line(pts + [pts[0]], fill=(255, 255, 255), width=thick)

            # Measure text
            bbox = draw.textbbox((0, 0), zone_name, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]

            # Find center of the trapezoid
            center_x = int((left_start + right_start + left_end + right_end) / 4)
            center_y = int((start_y + end_y) / 2)

            # Position text so it is centered
            text_x = center_x - text_w // 2
            text_y = center_y - text_h // 2

            # Draw text once
            draw.text(
                (text_x, text_y),
                zone_name,
                font=font,
                fill=(0, 0, 0)
            )

        # Blend overlay with original image
        final_pil = Image.alpha_composite(pil_img, overlay)
        final_img = np.array(final_pil.convert("RGB"))
        
        # ================= BALL WITH SHADOW =================

        ball_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "images",
            "ball.png"
        )

        ball_cv = cv2.imread(ball_path, cv2.IMREAD_UNCHANGED)

        if ball_cv is not None:

            bs = 25

            ball_cv = cv2.resize(ball_cv, (bs, bs))

            bx = int(pitch_point[0] - bs // 2)
            by = int(pitch_point[1] - bs // 2)

            if (
                0 <= bx < final_img.shape[1] - bs
                and
                0 <= by < final_img.shape[0] - bs
            ):

                # ================= SHADOW =================

                shadow_layer = final_img.copy()

                shadow_offset_x = 3
                shadow_offset_y = 5

                shadow_center = (
                    bx + bs // 2 + shadow_offset_x,
                    by + bs // 2 + shadow_offset_y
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

        # Save final result
        overlay_path = (Path(img_path).parent / f"{Path(img_path).stem}_length_overlay.png")
        cv2.imwrite(str(overlay_path), cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR))

        print(f"✅ Overlay with original pitch & stumps saved: {overlay_path}")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    return round(length_of_ball, 2), length_category



