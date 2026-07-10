import os
import numpy as np
import cv2

from utils.database_reader import DatabaseReader


colors = [
    (0, 0, 255),      # Red
    (8, 17, 25),      # Green
    (128, 128, 240),  # Blue
    (14, 128, 20),    # Yellow
    (0, 0, 128),
    (50, 55, 139),
    (0, 255, 0),
    (255, 0, 0),
    (0, 140, 255),
    (11, 134, 184),
    (15, 140, 205),
    (10, 255, 70),
    (255, 25, 50),
    (144, 255, 255),
    (100, 77, 77),
    (0, 0, 255),
    (0, 255, 0),
    (255, 0, 0),
    (0, 255, 255),
    (120, 77, 47),
    (40, 60, 205),
    (60, 205, 100),
    (255, 0, 0),
    (0, 255, 255),
    (10, 7, 7)
]


def _draw_strips(final_img, batting_stump, bowling_stump):
    """Rebuilds the 25-strips-each-side stump-line overlay purely from
    stump geometry (same math as get_stump_size), no detection needed."""
    x1a, y1a, x2a, y2a = batting_stump
    x1b, y1b, x2b, y2b = bowling_stump

    batting_width = x2a - x1a
    bowling_width = x2b - x1b

    batting_stump_size = batting_width / 5
    bowling_stump_size = bowling_width / 5

    bat_middle_x = x1a + batting_width / 2
    bowl_middle_x = x1b + bowling_width / 2

    overlay = final_img.copy()

    for i in range(25):
        offset = i
        bat_start = (bat_middle_x + offset * batting_stump_size, y2a)
        bat_end = (bat_middle_x + (offset + 1) * batting_stump_size, y2a)
        bowl_start = (bowl_middle_x + offset * bowling_stump_size, y2b)
        bowl_end = (bowl_middle_x + (offset + 1) * bowling_stump_size, y2b)

        pts = np.array([bat_start, bowl_start, bowl_end, bat_end], dtype=np.int32)
        cv2.fillConvexPoly(overlay, pts, colors[i])

    for i in range(25):
        offset = i
        bat_start = (bat_middle_x - offset * batting_stump_size, y2a)
        bat_end = (bat_middle_x - (offset + 1) * batting_stump_size, y2a)
        bowl_start = (bowl_middle_x - offset * bowling_stump_size, y2b)
        bowl_end = (bowl_middle_x - (offset + 1) * bowling_stump_size, y2b)

        pts = np.array([bat_start, bowl_start, bowl_end, bat_end], dtype=np.int32)
        cv2.fillConvexPoly(overlay, pts, colors[i])

    cv2.addWeighted(overlay, 0.5, final_img, 0.5, 0, final_img)


# def _draw_ball_with_label(final_img, ball_pt, ball_line_label):
#     ball_path = os.path.join(
#         os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
#         "images",
#         "ball.png"
#     )
#     ball_cv = cv2.imread(ball_path, cv2.IMREAD_UNCHANGED)

#     if ball_cv is None:
#         return

#     bs = 25
#     ball_cv = cv2.resize(ball_cv, (bs, bs))

#     bx = int(ball_pt[0] - bs // 2)
#     by = int(ball_pt[1] - bs // 2)

#     if not (0 <= bx < final_img.shape[1] - bs and 0 <= by < final_img.shape[0] - bs):
#         return

#     # shadow
#     shadow_layer = final_img.copy()
#     shadow_center = (bx + bs // 2 - 3, by + bs // 2)
#     cv2.circle(shadow_layer, shadow_center, int(bs * 0.40), (0, 0, 0), -1, cv2.LINE_AA)
#     shadow_layer = cv2.GaussianBlur(shadow_layer, (15, 15), 0)
#     final_img[:] = cv2.addWeighted(shadow_layer, 0.40, final_img, 0.60, 0)

#     # ball png
#     alpha_ball = ball_cv[:, :, 3] / 255.0
#     for c in range(3):
#         final_img[by:by + bs, bx:bx + bs, c] = (
#             alpha_ball * ball_cv[:, :, c]
#             + (1 - alpha_ball) * final_img[by:by + bs, bx:bx + bs, c]
#         )

#     if ball_line_label:
#         cv2.putText(
#             final_img, ball_line_label,
#             (bx + bs + 5, by),
#             cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA
#         )
def _draw_ball_with_label(final_img, ball_pt, ball_line_label, label_offset=0):
    ball_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "images",
        "ball.png"
    )
    ball_cv = cv2.imread(ball_path, cv2.IMREAD_UNCHANGED)

    if ball_cv is None:
        return

    bs = 25
    ball_cv = cv2.resize(ball_cv, (bs, bs))

    bx = int(ball_pt[0] - bs // 2)
    by = int(ball_pt[1] - bs // 2)

    if not (0 <= bx < final_img.shape[1] - bs and 0 <= by < final_img.shape[0] - bs):
        return

    # ---- shadow, localized to a small padded region around the ball only ----
    pad = 20
    rx1 = max(0, bx - pad)
    ry1 = max(0, by - pad)
    rx2 = min(final_img.shape[1], bx + bs + pad)
    ry2 = min(final_img.shape[0], by + bs + pad)

    roi = final_img[ry1:ry2, rx1:rx2].copy()
    shadow_center = (bx + bs // 2 - 3 - rx1, by + bs // 2 - ry1)
    cv2.circle(roi, shadow_center, int(bs * 0.40), (0, 0, 0), -1, cv2.LINE_AA)
    roi_blurred = cv2.GaussianBlur(roi, (15, 15), 0)

    final_img[ry1:ry2, rx1:rx2] = cv2.addWeighted(
        roi_blurred, 0.20, final_img[ry1:ry2, rx1:rx2], 0.80, 0
    )

    # ---- ball png ----
    alpha_ball = ball_cv[:, :, 3] / 255.0
    for c in range(3):
        final_img[by:by + bs, bx:bx + bs, c] = (
            alpha_ball * ball_cv[:, :, c]
            + (1 - alpha_ball) * final_img[by:by + bs, bx:bx + bs, c]
        )

    if ball_line_label:
        cv2.putText(
            final_img, ball_line_label,
            (bx + bs + 5, by + label_offset),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA
        )


def render_stump_map(
    self,
    history_file=None,
    delivery_no=None,
    output_path=None,
    last_n=None,
    delivery_numbers=None,
):
    """
    Database-driven twin of get_stump_size(). Reads deliveries from PostgreSQL
    and redraws the stump-strip overlay + ball marker without needing fresh detection.

    - delivery_no=5         -> replay delivery #5
    - delivery_no=-1        -> replay the latest delivery
    - delivery_numbers=[1,2,3] -> replay those deliveries together
    - last_n=5              -> replay the last 5 deliveries
    - delivery_no=None      -> replay all deliveries
    """
    db = DatabaseReader()

    reference = db.get_latest_reference()

    if reference is None:
        print("Database is empty.")
        return None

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
    img_path = reference["stump_image"]

    img = cv2.imread(img_path)

    if img is None:
        raise FileNotFoundError(f"Base image not found: {img_path}")

    final_img = img.copy()

    # ---- Draw the stump strips once using the latest stump geometry ----
    batting_stump = reference["batting_stump"]
    bowling_stump = reference["bowling_stump"]

    _draw_strips(
        final_img,
        batting_stump,
        bowling_stump
    )

    # ---- Plot every selected delivery's stored ball position ----
    for d in selected:

        _draw_ball_with_label(
            final_img,
            d["pitch_point"],
            d["ball_line"]
        )

    # re-overlay stumps on top, from the stored (unmodified) image
    img_h, img_w = final_img.shape[:2]
    for box in (batting_stump, bowling_stump):
        sx1 = max(0, int(box[0]))
        sy1 = max(0, int(box[1]))
        sx2 = min(img_w, int(box[2]))
        sy2 = min(img_h, int(box[3]))
        if sx2 > sx1 and sy2 > sy1:
            final_img[sy1:sy2, sx1:sx2] = img[sy1:sy2, sx1:sx2]

    if output_path is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(project_root, "output")
        os.makedirs(output_dir, exist_ok=True)
        if delivery_no is None:
            suffix = "all"
        elif delivery_no == -1:
            suffix = "latest"
        else:
            suffix = f"delivery_{delivery_no}"
        output_path = os.path.join(output_dir, f"stump_strip_{suffix}.png")

    cv2.imwrite(output_path, final_img)
    print(f"✅ Stump strip overlay from database saved: {output_path}")

    return output_path


class StumpMapRenderer:

    def __init__(self):
        pass

    def last_five(self):
        return render_stump_map(self, last_n=5)

    def latest(self):
        return render_stump_map(self, delivery_no=-1)

    def delivery(self, delivery_no):
        return render_stump_map(self, delivery_no=delivery_no)

    def deliveries(self, delivery_numbers):
        return render_stump_map(
            self,
            delivery_numbers=delivery_numbers
        )

    def all(self):
        return render_stump_map(self)


if __name__ == "__main__":
    render_stump_map(None, delivery_no=None)