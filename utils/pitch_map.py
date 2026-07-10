import os
import json
import numpy as np
import cv2
from pathlib import Path

from utils.gaussian_polygon_overlay import (
    draw_gaussian_polygon,
    draw_polygon_border,
    draw_zone_text,
)

# Reuse the same zone definitions as ball_length()
zone_names = [
    "Full Toss or Yorker",
    "The Slot",
    "Good Length",
    "BACK OF LENGTH",
    "SHORT"
]

zones = {
    zone_names[0]: (0.0, 3.66),
    zone_names[1]: (3.66, 6.1),
    zone_names[2]: (6.1, 8.74),
    zone_names[3]: (8.74, 11.06),
    zone_names[4]: (11.06, 20.12)
}

zone_colors_bgr = {
    zone_names[0]: (0,   220, 255),
    zone_names[1]: (200,  80,   0),
    zone_names[2]: (200,   0, 220),
    zone_names[3]: (30,  160,  30),
    zone_names[4]: (0,    10, 210),
}

REAL_PITCH_LENGTH = 20.12


# ------------------------------------------------------------------
# Shared geometry helpers (same math as in ball_length)
# ------------------------------------------------------------------
def _line_from_points(p1, p2):
    p1 = np.array([p1[0], p1[1], 1.0])
    p2 = np.array([p2[0], p2[1], 1.0])
    return np.cross(p1, p2)


def _dist_pixels(p1, p2):
    return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def _point_on_pitch_edge(x_top, y_top, x_bottom, y_bottom, distance_m, S):
    ratio = distance_m / S
    x = x_top + ratio * (x_bottom - x_top)
    y = y_top + ratio * (y_bottom - y_top)
    return x, y


def _metre_to_pixel_power(d, L, S, alpha=1.5):
    return S * (d / L) ** alpha


def _vanishing_point(batting_stump, bowling_stump):
    x1, y1 = batting_stump[0], batting_stump[3]
    x2, y2 = bowling_stump[0], bowling_stump[3]
    x3, y3 = batting_stump[2], batting_stump[3]
    x4, y4 = bowling_stump[2], bowling_stump[3]

    L1 = _line_from_points((x1, y1), (x2, y2))
    L2 = _line_from_points((x3, y3), (x4, y4))
    vp = np.cross(L1, L2) / np.cross(L1, L2)[2]
    return vp, (x1, y1, x2, y2, x3, y3, x4, y4)


def _draw_zones(final_img, batting_stump, bowling_stump):
    """Draws the 5 length zones on final_img using stump coords only
    (no detection / vanishing-point-based ball position needed)."""
    vp, (x1, y1, x2, y2, x3, y3, x4, y4) = _vanishing_point(
        batting_stump, bowling_stump
    )

    L = REAL_PITCH_LENGTH
    S = _dist_pixels((x1, y1), (x2, y2))

    stump1_width = batting_stump[2] - batting_stump[0]
    stump2_width = bowling_stump[2] - bowling_stump[0]
    i = 5
    top_left_x = x1 - i * stump1_width
    top_right_x = x3 + i * stump1_width
    bottom_left_x = x2 - i * stump2_width
    bottom_right_x = x4 + i * stump2_width

    pitch_top_y = y1
    pitch_bottom_y = y2

    for zone_name, (start_m, end_m) in zones.items():
        left_start, start_y = _point_on_pitch_edge(
            top_left_x, pitch_top_y, bottom_left_x, pitch_bottom_y,
            _metre_to_pixel_power(start_m, L, S), S
        )
        left_end, end_y = _point_on_pitch_edge(
            top_left_x, pitch_top_y, bottom_left_x, pitch_bottom_y,
            _metre_to_pixel_power(end_m, L, S), S
        )
        right_start, _ = _point_on_pitch_edge(
            top_right_x, pitch_top_y, bottom_right_x, pitch_bottom_y,
            _metre_to_pixel_power(start_m, L, S), S
        )
        right_end, _ = _point_on_pitch_edge(
            top_right_x, pitch_top_y, bottom_right_x, pitch_bottom_y,
            _metre_to_pixel_power(end_m, L, S), S
        )

        pts = np.array([
            [int(left_start),  int(start_y)],
            [int(right_start), int(start_y)],
            [int(right_end),   int(end_y)],
            [int(left_end),    int(end_y)],
        ], dtype=np.int32)

        color_bgr = zone_colors_bgr[zone_name]

        draw_gaussian_polygon(
            final_img, pts, color=color_bgr,
            sigma_x=80, sigma_y=70, peak_alpha=160, anchor="top_center",
        )

        box_w_px = int(right_start - left_start)
        box_h_px = int(end_y - start_y)
        right_edge_x = int(right_start)
        center_y = int((start_y + end_y) / 2)
        draw_zone_text(
            final_img, zone_name,
            right_x=right_edge_x, center_y=center_y,
            box_w=box_w_px, box_h=box_h_px, zone_pts=pts,
        )


# def _draw_ball_marker(final_img, pitch_point, color_bgr, radius=8, label=None):
#     """Marks a single stored pitch_point on the image (used for both
#     single-delivery replay and combined pitch maps)."""
#     center = (float(pitch_point[0]), float(pitch_point[1]))

#     ball_path = os.path.join(
#         os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
#         "images",
#         "ball.png",
#     )
#     ball_cv = cv2.imread(ball_path, cv2.IMREAD_UNCHANGED)

#     if ball_cv is not None:
#         bs = 25
#         ball_cv = cv2.resize(ball_cv, (bs, bs))

#         bx = int(center[0] - bs // 2)
#         by = int(center[1] - bs // 2)

#         if (
#             0 <= bx < final_img.shape[1] - bs
#             and 0 <= by < final_img.shape[0] - bs
#         ):
#             shadow_layer = final_img.copy()
#             shadow_offset_x = 3
#             shadow_offset_y = 5
#             shadow_center = (
#                 bx + bs // 2 - shadow_offset_x,
#                 by + bs // 2 - shadow_offset_y,
#             )

#             cv2.circle(
#                 shadow_layer,
#                 shadow_center,
#                 int(bs * 0.40),
#                 (0, 0, 0),
#                 -1,
#                 cv2.LINE_AA,
#             )

#             shadow_layer = cv2.GaussianBlur(shadow_layer, (15, 15), 0)
#             cv2.addWeighted(shadow_layer, 0.40, final_img, 0.60, 0, dst=final_img)

#             alpha_ball = ball_cv[:, :, 3] / 255.0
#             for c in range(3):
#                 final_img[by:by + bs, bx:bx + bs, c] = (
#                     alpha_ball * ball_cv[:, :, c]
#                     + (1 - alpha_ball) * final_img[by:by + bs, bx:bx + bs, c]
#                 )
#     else:
#         # fallback for environments without the PNG asset
#         shadow_layer = final_img.copy()
#         cv2.circle(
#             shadow_layer,
#             (center[0] - 3, center[1] + 2),
#             radius + 3,
#             (0, 0, 0),
#             -1,
#             cv2.LINE_AA,
#         )
#         shadow_layer = cv2.GaussianBlur(shadow_layer, (15, 15), 0)
#         cv2.addWeighted(shadow_layer, 0.4, final_img, 0.6, 0, dst=final_img)

#         cv2.circle(final_img, center, radius, color_bgr, -1, cv2.LINE_AA)
#         cv2.circle(final_img, center, radius, (255, 255, 255), 2, cv2.LINE_AA)

#     if label is not None:
#         cv2.putText(
#             final_img,
#             str(label),
#             (center[0] + 16, center[1] + 4),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.5,
#             (255, 255, 255),
#             1,
#             cv2.LINE_AA,
#         )

#     return final_img
def _draw_ball_marker(final_img, pitch_point, color_bgr, radius=8, label=None):
    """Marks a single stored pitch_point on the image (used for both
    single-delivery replay and combined pitch maps)."""
    center_f = (float(pitch_point[0]), float(pitch_point[1]))
    center_i = (int(round(center_f[0])), int(round(center_f[1])))

    ball_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "images",
        "ball.png",
    )
    ball_cv = cv2.imread(ball_path, cv2.IMREAD_UNCHANGED)

    if ball_cv is not None:
        bs = 25
        ball_cv = cv2.resize(ball_cv, (bs, bs))

        bx = int(center_f[0] - bs // 2)
        by = int(center_f[1] - bs // 2)

        if (
            0 <= bx < final_img.shape[1] - bs
            and 0 <= by < final_img.shape[0] - bs
        ):
            # ---- shadow, localized to a small padded region only ----
            pad = 15
            rx1 = max(0, bx - pad)
            ry1 = max(0, by - pad)
            rx2 = min(final_img.shape[1], bx + bs + pad)
            ry2 = min(final_img.shape[0], by + bs + pad)

            shadow_offset_x = 3
            shadow_offset_y = 5
            shadow_center = (
                bx + bs // 2 - shadow_offset_x - rx1,
                by + bs // 2 - shadow_offset_y - ry1,
            )

            shadow_overlay = final_img[ry1:ry2, rx1:rx2].copy()
            cv2.circle(
                shadow_overlay,
                shadow_center,
                int(bs * 0.40),
                (0, 0, 0),
                -1,
                cv2.LINE_AA,
            )
            final_img[ry1:ry2, rx1:rx2] = cv2.addWeighted(
                shadow_overlay, 0.25, final_img[ry1:ry2, rx1:rx2], 0.75, 0
            )

            # ---- ball png ----
            alpha_ball = ball_cv[:, :, 3] / 255.0
            for c in range(3):
                final_img[by:by + bs, bx:bx + bs, c] = (
                    alpha_ball * ball_cv[:, :, c]
                    + (1 - alpha_ball) * final_img[by:by + bs, bx:bx + bs, c]
                )
    else:
        # fallback for environments without the PNG asset
        pad = radius + 10
        rx1 = max(0, center_i[0] - pad)
        ry1 = max(0, center_i[1] - pad)
        rx2 = min(final_img.shape[1], center_i[0] + pad)
        ry2 = min(final_img.shape[0], center_i[1] + pad)

        shadow_center = (
            center_i[0] - 3 - rx1,
            center_i[1] + 2 - ry1,
        )
        shadow_overlay = final_img[ry1:ry2, rx1:rx2].copy()
        cv2.circle(
            shadow_overlay,
            shadow_center,
            radius + 3,
            (0, 0, 0),
            -1,
            cv2.LINE_AA,
        )
        final_img[ry1:ry2, rx1:rx2] = cv2.addWeighted(
            shadow_overlay, 0.25, final_img[ry1:ry2, rx1:rx2], 0.75, 0
        )

        cv2.circle(final_img, center_i, radius, color_bgr, -1, cv2.LINE_AA)
        cv2.circle(final_img, center_i, radius, (255, 255, 255), 2, cv2.LINE_AA)

    if label is not None:
        cv2.putText(
            final_img,
            str(label),
            (center_i[0] + 16, center_i[1] + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return final_img
# ------------------------------------------------------------------
# Public entry point
# ------------------------------------------------------------------
def ball_length_from_history(
    self,
    history_file=None,
    delivery_no=None,          # int -> replay one delivery, None -> plot all/filtered
    delivery_numbers=None,     # list[int] -> plot only these deliveries together
    base_image_path=None,      # override which stump image to use as canvas
    output_path=None,
    last_n=None,
):
    """
    Reads the shared delivery history (written by DeliveryHistory.add_delivery)
    and redraws the pitch-length overlay WITHOUT needing fresh detection.

    - delivery_no=5            -> replay exactly delivery #5 on its own stump image
    - delivery_numbers=[1,2,3] -> combined pitch map of those deliveries
    - last_n=5                 -> combined pitch map of the last 5 deliveries
    - neither given            -> combined pitch map of the whole history
    """
    from utils.database_reader import DatabaseReader

    db = DatabaseReader()

    # ---- Read from PostgreSQL ----
    if delivery_no is not None:

        if delivery_no == -1:
            selected = db.get_latest_delivery()

        else:
            selected = db.get_delivery(delivery_no)

    elif delivery_numbers is not None:

        selected = db.get_deliveries(delivery_numbers)

    elif last_n is not None:

        if last_n <= 0:
            print("last_n must be a positive integer.")
            return None

        selected = db.get_last_n(last_n)

    else:

        selected = db.get_all_deliveries()

    if not selected:
        print("No deliveries found in database.")
        return None

    # ---- Always use the latest stump reference ----
    reference = db.get_latest_reference()

    if reference is None:
        print("No reference delivery found.")
        return None

    img_path = base_image_path or reference["stump_image"]
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Base image not found: {img_path}")

    final_img = img.copy()

    # ---- Draw the zone bands once, using the reference delivery's stumps ----
    batting_stump = reference["batting_stump"]
    bowling_stump = reference["bowling_stump"]
    _draw_zones(final_img, batting_stump, bowling_stump)

    # ---- Plot every selected delivery's stored pitch_point ----
    for d in selected:
        ball_length = d["ball_length"]

        pitch_zone = None

        for zone_name, (start_m, end_m) in zones.items():

            if start_m <= ball_length < end_m:

                pitch_zone = zone_name

                break

        if pitch_zone is None:
            pitch_zone = zone_names[-1]

        color = zone_colors_bgr[pitch_zone]
        final_img = _draw_ball_marker(
            final_img,
            d["pitch_point"],
            color,
            label=d["delivery_no"] if len(selected) > 1 else None,
        )

    # ---- Re-overlay stumps from the reference (unmodified) image on top ----
    # img_h, img_w = final_img.shape[:2]
    # sx1 = max(0, int(min(batting_stump[0], bowling_stump[0])) - 40)
    # sy1 = max(0, int(min(batting_stump[1], bowling_stump[1])) - 10)
    # sx2 = min(img_w, int(max(batting_stump[2], bowling_stump[2])) + 40)
    # sy2 = min(img_h, int(max(batting_stump[3], bowling_stump[3])) + 10)
    # if sx2 > sx1 and sy2 > sy1:
    #     final_img[sy1:sy2, sx1:sx2] = img[sy1:sy2, sx1:sx2]

    # ---- Save ----
    if output_path is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(project_root, "output")
        os.makedirs(output_dir, exist_ok=True)

        if delivery_no == -1:
            suffix = "latest"
        elif last_n is not None:
            suffix = f"last{last_n}"
        elif delivery_no is not None:
            suffix = f"delivery_{delivery_no}"
        else:
            suffix = "all"

        output_path = os.path.join(output_dir, f"pitch_map_{suffix}.png")

    cv2.imwrite(output_path, final_img)
    print(f"✅ Overlay from history saved: {output_path}")

    return output_path


class PitchMapRenderer:

    def __init__(self):
        pass

    def last_five(self):
        return ball_length_from_history(self, last_n=10)

    def latest(self):
        return ball_length_from_history(self, delivery_no=-1)

    def delivery(self, delivery_no):
        return ball_length_from_history(self, delivery_no=delivery_no)

    def deliveries(self, delivery_numbers):
        return ball_length_from_history(
            self,
            delivery_numbers=delivery_numbers
        )

    def all(self):
        return ball_length_from_history(self)


if __name__ == "__main__":

    renderer = PitchMapRenderer()

    renderer.last_five()
    