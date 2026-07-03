# import os
# import numpy as np
# import cv2
# from pathlib import Path
# from utils.gaussian_polygon_overlay import (
#     draw_gaussian_polygon,
#     draw_polygon_border,
#     draw_centered_text,
#     draw_zone_text,
# )


# zone_names = [
#     "Full Toss or Yorker",
#     "The Slot",
#     "Good Length",
#     "Back of Length",
#     "Short"
# ]

# zones = {
#     zone_names[0]: (0.0, 3.66),
#     zone_names[1]: (3.66, 6.1),
#     zone_names[2]: (6.1, 8.74),
#     zone_names[3]: (8.74, 11.06),
#     zone_names[4]: (11.06, 20.12)
# }

# zone_colors_bgr = {
#     zone_names[0]: (0,   220, 255),  # Yellow  (BGR)
#     zone_names[1]: (200,  80,   0),  # Blue    (BGR)
#     zone_names[2]: (200,   0, 220),  # Pink    (BGR)
#     zone_names[3]: (30,  160,  30),  # Green   (BGR)
#     zone_names[4]: (0,    10, 210),  # Red     (BGR)
# }


# def ball_length(self):
#     REAL_PITCH_LENGTH = 20.12
    
#     if self.PITCH_POINT is None or len(self.DETECTED_BOXES) < 2:
#         print("Insufficient data for ball length calculation.")
#         return None, None

#     def line_from_points(p1, p2):
#         p1 = np.array([p1[0], p1[1], 1.0])
#         p2 = np.array([p2[0], p2[1], 1.0])
#         return np.cross(p1, p2)

#     def dist_pixels(p1, p2):
#         return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

#     # def get_y_at_distance(start_y, end_y, distance_m,
#     #                     pitch_length_m=20.12):
#     #     ratio = distance_m / pitch_length_m
#     #     return int(start_y + ratio * (end_y - start_y))

#     def point_on_pitch_edge(x_top, y_top, x_bottom, y_bottom, distance_m, S):
#         ratio = distance_m / S #REAL_PITCH_LENGTH

#         x = x_top + ratio * (x_bottom - x_top)
#         y = y_top + ratio * (y_bottom - y_top)

#         return x, y

#     def metre_to_pixel_power(d, L, S, V, alpha=1.5):
#         """
#         alpha<1 : concave
#         alpha>1 : convex
#         """
#         return S * (d / L) ** alpha

#     # ====================== STUMP COORDINATES ======================
#     avg_y = [((box[1] + box[3]) / 2) for box in self.DETECTED_BOXES]
#     sort_idx = np.argsort(avg_y)
#     batting_stump = self.DETECTED_BOXES[sort_idx[0]]
#     bowling_stump = self.DETECTED_BOXES[sort_idx[1]]

#     print(f"Batting Stump: {batting_stump}")

#     x1, y1 = batting_stump[0], batting_stump[3]
#     x2, y2 = bowling_stump[0], bowling_stump[3]
#     x3, y3 = batting_stump[2], batting_stump[3]
#     x4, y4 = bowling_stump[2], bowling_stump[3]

#     stump1_width = batting_stump[2] - batting_stump[0]
#     stump2_width = bowling_stump[2] - bowling_stump[0]

#     L1 = line_from_points((x1, y1), (x2, y2))
#     L2 = line_from_points((x3, y3), (x4, y4))

#     vp = np.cross(L1, L2) / np.cross(L1, L2)[2]

#     px = x1 + (self.PITCH_POINT[1] - y1) * (x2 - x1) / (y2 - y1)
#     pitch_point = (px, self.PITCH_POINT[1])

#     # Ball length calculation
#     pitch_to_vp = dist_pixels(pitch_point, vp[:2])
#     bowl_to_vp = dist_pixels((bowling_stump[0], bowling_stump[3]), vp[:2])
#     pitch_to_bat = dist_pixels(pitch_point, (batting_stump[0], batting_stump[3]))
#     bat_to_bowl = dist_pixels((batting_stump[0], batting_stump[3]), (bowling_stump[0], bowling_stump[3]))

#     pitch_to_vp_pixels = dist_pixels(pitch_point, vp[:2]) #BV

#     ball_stump_to_vp_pixels = dist_pixels((bowling_stump[0], bowling_stump[3]), vp[:2]) #AV
    
#     pitch_to_bat_stump_pixels = dist_pixels(pitch_point, (batting_stump[0], batting_stump[3])) #BC

#     bat_stump_to_bowl_stump_pixels = dist_pixels((batting_stump[0], batting_stump[3]), (bowling_stump[0], bowling_stump[3])) #AC

#     length_of_ball = REAL_PITCH_LENGTH * pitch_to_bat * bowl_to_vp / (pitch_to_vp * bat_to_bowl)


#     length_category = None
#     for zone_name, (lower, upper) in zones.items():
#         if lower <= length_of_ball < upper:
#             length_category = zone_name
#             break

#     # Include the upper bound of the last zone
#     if length_category is None and length_of_ball >= zones[zone_names[-1]][1]:
#         length_category = zone_names[-1]

#     L = REAL_PITCH_LENGTH  # pitch length in metres
#     S = dist_pixels((batting_stump[0], batting_stump[3]), (bowling_stump[0], bowling_stump[3]))     # batting → bowling stump pixels
#     V = dist_pixels((batting_stump[0], batting_stump[3]), vp[:2])     # batting → vanishing point pixels
    
#     print(f"Batting stump to bowling stump (S): {S} pixels")
#     print(f"Batting stump to vanishing point (V): {V} pixels")
    
#     print("Power mapping:")
#     for d in [0, 1, 2, 5, 10, 15, 20.12]:
#         print(f"{d}: {metre_to_pixel_power(d, L, S, V)}")
#     for d in zones.values():
#         print(f"{d[1]}: {metre_to_pixel_power(d[1], L, S, V)}")

#     # ====================== ROI LOGIC (for consistent boundaries) ======================
#     ylimit = bowling_stump[3]
#     stump_width = bowling_stump[2] - bowling_stump[0]
#     xright = max([box[0] for box in self.DETECTED_BOXES])
#     xleft = min([box[0] for box in self.DETECTED_BOXES])

#     # ====================== OVERLAY ON ORIGINAL IMAGE ======================
#     # Pure OpenCV + NumPy rendering — no PIL required.
#     # Zone colours: (B, G, R) tuples matching the original RGBA colours.


#     try:
#         img_path = getattr(self, 'stump_img_path', self.two_boxes_image)
#         img = cv2.imread(img_path)
#         if img is None:
#             raise FileNotFoundError("Image not found")

#         # Work directly in BGR — no RGB conversion needed.
#         final_img = img.copy()
#         img_h, img_w = final_img.shape[:2]

#         # Use same vertical limit
#         top_y = int(y1)
#         bottom_y = int(y2)

#         # Same trapezoid geometry as before
#         stump1_width = batting_stump[2] - batting_stump[0]
#         stump2_width = bowling_stump[2] - bowling_stump[0]
#         i = 5
#         top_left_x = x1 - i * stump1_width
#         top_right_x = x3 + i * stump1_width

#         bottom_left_x = x2 - i * stump2_width
#         bottom_right_x = x4 + i * stump2_width

#         pitch_top_y = y1
#         pitch_bottom_y = y2

#         for index, (zone_name, (start_m, end_m)) in enumerate(zones.items()):
#             left_start, start_y = point_on_pitch_edge(
#                 top_left_x, pitch_top_y,
#                 bottom_left_x, pitch_bottom_y,
#                 metre_to_pixel_power(start_m, L, S, V), S
#             )

#             left_end, end_y = point_on_pitch_edge(
#                 top_left_x, pitch_top_y,
#                 bottom_left_x, pitch_bottom_y,
#                 metre_to_pixel_power(end_m, L, S, V), S
#             )

#             right_start, _ = point_on_pitch_edge(
#                 top_right_x, pitch_top_y,
#                 bottom_right_x, pitch_bottom_y,
#                 metre_to_pixel_power(start_m, L, S, V), S
#             )

#             right_end, _ = point_on_pitch_edge(
#                 top_right_x, pitch_top_y,
#                 bottom_right_x, pitch_bottom_y,
#                 metre_to_pixel_power(end_m, L, S, V), S
#             )

#             pts = np.array([
#                 [int(left_start),  int(start_y)],
#                 [int(right_start), int(start_y)],
#                 [int(right_end),   int(end_y)],
#                 [int(left_end),    int(end_y)],
#             ], dtype=np.int32)

#             color_bgr = zone_colors_bgr[zone_name]

#             # --- Gaussian heatmap fill (replaces draw.polygon) -----------
#             # sigma_x / sigma_y control the ellipse spread in pixels.
#             # peak_alpha=160 gives semi-transparent zones (tune to taste).
#             # anchor="top_center" puts the brightest spot where the ball
#             # pitches (top edge of each zone band).
#             draw_gaussian_polygon(
#                 final_img, pts,
#                 color=color_bgr,
#                 sigma_x=80,
#                 sigma_y=50,
#                 peak_alpha=160,
#                 anchor="top_center",
#             )

#             # --- White border (replaces draw.line) -----------------------
#             # draw_polygon_border(final_img, pts, color=(255, 255, 255), thickness=0)

#             # --- Zone label: CAPS, right-aligned, adaptive size, semi-transparent ----
#             # Box width / height drive font scale so text fits the shrinking zones.
#             box_w_px = int(right_start - left_start)   # top edge width (wider)
#             box_h_px = int(end_y - start_y)            # zone height in pixels
#             right_edge_x = int(right_start)            # right-align anchor
#             center_y     = int((start_y + end_y) / 2)  # vertical centre
#             draw_zone_text(
#                 final_img, zone_name,
#                 right_x=right_edge_x,
#                 center_y=center_y,
#                 box_w=box_w_px,
#                 box_h=box_h_px,
#                 # text_alpha=0.65,
#             )
        
#         # ================= BALL WITH SHADOW =================

#         ball_path = os.path.join(
#             os.path.dirname(os.path.dirname(__file__)),
#             "images",
#             "ball.png"
#         )

#         ball_cv = cv2.imread(ball_path, cv2.IMREAD_UNCHANGED)

#         if ball_cv is not None:

#             bs = 25

#             ball_cv = cv2.resize(ball_cv, (bs, bs))

#             bx = int(pitch_point[0] - bs // 2)
#             by = int(pitch_point[1] - bs // 2)

#             if (
#                 0 <= bx < final_img.shape[1] - bs
#                 and
#                 0 <= by < final_img.shape[0] - bs
#             ):

#                 # ================= SHADOW =================

#                 shadow_layer = final_img.copy()

#                 shadow_offset_x = 3
#                 shadow_offset_y = 5

#                 shadow_center = (
#                     bx + bs // 2 - shadow_offset_x,
#                     by + bs // 2 #- shadow_offset_y
#                 )

#                 cv2.circle(
#                     shadow_layer,
#                     shadow_center,
#                     int(bs * 0.40),
#                     (0, 0, 0),
#                     -1,
#                     cv2.LINE_AA
#                 )

#                 shadow_layer = cv2.GaussianBlur(
#                     shadow_layer,
#                     (15, 15),
#                     0
#                 )

#                 final_img = cv2.addWeighted(
#                     shadow_layer,
#                     0.40,
#                     final_img,
#                     0.60,
#                     0
#                 )

#                 # ================= BALL PNG =================

#                 alpha_ball = ball_cv[:, :, 3] / 255.0

#                 for c in range(3):

#                     final_img[
#                         by:by + bs,
#                         bx:bx + bs,
#                         c
#                     ] = (
#                         alpha_ball * ball_cv[:, :, c]
#                         +
#                         (1 - alpha_ball)
#                         * final_img[
#                             by:by + bs,
#                             bx:bx + bs,
#                             c
#                         ]
#                     )

#         # Save final result
        
#         overlay_path = (Path(img_path).parent / f"{Path(img_path).stem}_length_overlay.png")
#         cv2.imwrite(str(overlay_path), final_img)


#         print(f"✅ Overlay with original pitch & stumps saved: {overlay_path}")

#     except Exception as e:
#         print(f"Error: {e}")
#         import traceback
#         traceback.print_exc()

#     return round(length_of_ball, 2), length_category

import os
import numpy as np
import cv2
from pathlib import Path
from utils.gaussian_polygon_overlay import (
    draw_gaussian_polygon,
    draw_polygon_border,
    draw_centered_text,
    draw_zone_text,
)


zone_names = [
    "Full Toss or Yorker",
    "The Slot",
    "Good Length",
    "Back of Length",
    "Short"
]

zones = {
    zone_names[0]: (0.0, 3.66),
    zone_names[1]: (3.66, 6.1),
    zone_names[2]: (6.1, 8.74),
    zone_names[3]: (8.74, 11.06),
    zone_names[4]: (11.06, 20.12)
}

zone_colors_bgr = {
    zone_names[0]: (0,   220, 255),  # Yellow  (BGR)
    zone_names[1]: (200,  80,   0),  # Blue    (BGR)
    zone_names[2]: (200,   0, 220),  # Pink    (BGR)
    zone_names[3]: (30,  160,  30),  # Green   (BGR)
    zone_names[4]: (0,    10, 210),  # Red     (BGR)
}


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

    def point_on_pitch_edge(x_top, y_top, x_bottom, y_bottom, distance_m, S):
        ratio = distance_m / S #REAL_PITCH_LENGTH

        x = x_top + ratio * (x_bottom - x_top)
        y = y_top + ratio * (y_bottom - y_top)

        return x, y

    def metre_to_pixel_power(d, L, S, V, alpha=1.5):
        """
        alpha<1 : concave
        alpha>1 : convex
        """
        return S * (d / L) ** alpha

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

    pitch_to_vp_pixels = dist_pixels(pitch_point, vp[:2]) #BV

    ball_stump_to_vp_pixels = dist_pixels((bowling_stump[0], bowling_stump[3]), vp[:2]) #AV
    
    pitch_to_bat_stump_pixels = dist_pixels(pitch_point, (batting_stump[0], batting_stump[3])) #BC

    bat_stump_to_bowl_stump_pixels = dist_pixels((batting_stump[0], batting_stump[3]), (bowling_stump[0], bowling_stump[3])) #AC

    length_of_ball = REAL_PITCH_LENGTH * pitch_to_bat * bowl_to_vp / (pitch_to_vp * bat_to_bowl)


    length_category = None
    for zone_name, (lower, upper) in zones.items():
        if lower <= length_of_ball < upper:
            length_category = zone_name
            break

    # Include the upper bound of the last zone
    if length_category is None and length_of_ball >= zones[zone_names[-1]][1]:
        length_category = zone_names[-1]

    L = REAL_PITCH_LENGTH  # pitch length in metres
    S = dist_pixels((batting_stump[0], batting_stump[3]), (bowling_stump[0], bowling_stump[3]))     # batting → bowling stump pixels
    V = dist_pixels((batting_stump[0], batting_stump[3]), vp[:2])     # batting → vanishing point pixels
    
    print(f"Batting stump to bowling stump (S): {S} pixels")
    print(f"Batting stump to vanishing point (V): {V} pixels")
    
    print("Power mapping:")
    for d in [0, 1, 2, 5, 10, 15, 20.12]:
        print(f"{d}: {metre_to_pixel_power(d, L, S, V)}")
    for d in zones.values():
        print(f"{d[1]}: {metre_to_pixel_power(d[1], L, S, V)}")

    # ====================== ROI LOGIC (for consistent boundaries) ======================
    ylimit = bowling_stump[3]
    stump_width = bowling_stump[2] - bowling_stump[0]
    xright = max([box[0] for box in self.DETECTED_BOXES])
    xleft = min([box[0] for box in self.DETECTED_BOXES])

    # ====================== OVERLAY ON ORIGINAL IMAGE ======================
    # Pure OpenCV + NumPy rendering — no PIL required.
    # Zone colours: (B, G, R) tuples matching the original RGBA colours.


    try:
        img_path = getattr(self, 'stump_img_path', self.two_boxes_image)
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError("Image not found")

        # Work directly in BGR — no RGB conversion needed.
        final_img = img.copy()
        img_h, img_w = final_img.shape[:2]

        # Use same vertical limit
        top_y = int(y1)
        bottom_y = int(y2)

        # Same trapezoid geometry as before
        stump1_width = batting_stump[2] - batting_stump[0]
        stump2_width = bowling_stump[2] - bowling_stump[0]
        i = 5
        top_left_x = x1 - i * stump1_width
        top_right_x = x3 + i * stump1_width

        bottom_left_x = x2 - i * stump2_width
        bottom_right_x = x4 + i * stump2_width

        pitch_top_y = y1
        pitch_bottom_y = y2

        for index, (zone_name, (start_m, end_m)) in enumerate(zones.items()):
            left_start, start_y = point_on_pitch_edge(
                top_left_x, pitch_top_y,
                bottom_left_x, pitch_bottom_y,
                metre_to_pixel_power(start_m, L, S, V), S
            )

            left_end, end_y = point_on_pitch_edge(
                top_left_x, pitch_top_y,
                bottom_left_x, pitch_bottom_y,
                metre_to_pixel_power(end_m, L, S, V), S
            )

            right_start, _ = point_on_pitch_edge(
                top_right_x, pitch_top_y,
                bottom_right_x, pitch_bottom_y,
                metre_to_pixel_power(start_m, L, S, V), S
            )

            right_end, _ = point_on_pitch_edge(
                top_right_x, pitch_top_y,
                bottom_right_x, pitch_bottom_y,
                metre_to_pixel_power(end_m, L, S, V), S
            )

            pts = np.array([
                [int(left_start),  int(start_y)],
                [int(right_start), int(start_y)],
                [int(right_end),   int(end_y)],
                [int(left_end),    int(end_y)],
            ], dtype=np.int32)

            color_bgr = zone_colors_bgr[zone_name]

            # --- Gaussian heatmap fill (replaces draw.polygon) -----------
            # sigma_x / sigma_y control the ellipse spread in pixels.
            # peak_alpha=160 gives semi-transparent zones (tune to taste).
            # anchor="top_center" puts the brightest spot where the ball
            # pitches (top edge of each zone band).
            draw_gaussian_polygon(
                final_img, pts,
                color=color_bgr,
                sigma_x=80,
                sigma_y=70,
                peak_alpha=160,
                anchor="top_center",
            )

            # --- White border (replaces draw.line) -----------------------
            # draw_polygon_border(final_img, pts, color=(255, 255, 255), thickness=0)

            # --- Zone label: CAPS, right-aligned, adaptive size, semi-transparent ----
            # Box width / height drive font scale so text fits the shrinking zones.
            box_w_px = int(right_start - left_start)   # top edge width (wider)
            box_h_px = int(end_y - start_y)            # zone height in pixels
            right_edge_x = int(right_start)            # right-align anchor
            center_y     = int((start_y + end_y) / 2)  # vertical centre
            draw_zone_text(
                final_img, zone_name,
                right_x=right_edge_x,
                center_y=center_y,
                box_w=box_w_px,
                box_h=box_h_px,
                # text_alpha=0.65,
            )
        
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
                    bx + bs // 2 - shadow_offset_x,
                    by + bs // 2 #- shadow_offset_y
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

        # ================= RE-OVERLAY STUMPS =================
        # The last zone's Gaussian heatmap can cover the bowling stumps.
        # Fix: copy each stump's bounding-box region directly from the
        # original unmodified image (img) back onto final_img so they
        # are always visible on top of the coloured zone bands.

        for box in self.DETECTED_BOXES:
            # box = [x_left, y_top, x_right, y_bottom]
            sx1 = max(0, int(box[0]))
            sy1 = max(0, int(box[1]))
            sx2 = min(img_w, int(box[2]))
            sy2 = min(img_h, int(box[3]))

            if sx2 > sx1 and sy2 > sy1:
                final_img[sy1:sy2, sx1:sx2] = img[sy1:sy2, sx1:sx2]

        # Save final result
        
        overlay_path = (Path(img_path).parent / f"{Path(img_path).stem}_length_overlay.png")
        cv2.imwrite(str(overlay_path), final_img)



        print(f"✅ Overlay with original pitch & stumps saved: {overlay_path}")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    return round(length_of_ball, 2), length_category





