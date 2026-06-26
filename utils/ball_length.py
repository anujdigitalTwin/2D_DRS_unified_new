def ball_length(self):
    REAL_PITCH_LENGTH = 20.12  # in metres
    if self.PITCH_POINT is None or len(self.DETECTED_BOXES) < 2:
        print("Insufficient data for ball length calculation.")
        return None
    
    import numpy as np
    import os
    import cv2
    import numpy as np
    import matplotlib.pyplot as plt

    def line_from_points(p1, p2):
        p1 = np.array([p1[0], p1[1], 1.0])
        p2 = np.array([p2[0], p2[1], 1.0])
        return np.cross(p1, p2)
    
    def dist_pixels(p1, p2):
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    
    avg_y = [((box[1] + box[3]) / 2) for box in self.DETECTED_BOXES]
    sort_idx = np.argsort(avg_y)
    batting_stump = self.DETECTED_BOXES[sort_idx[0]]  # Nearer stumps (higher avg y)
    bowling_stump = self.DETECTED_BOXES[sort_idx[1]]
    print("Batting stump for hitting check:", batting_stump)
    print("Bowling stump for hitting check:", bowling_stump)

    x1, y1, x2, y2 = batting_stump[0], batting_stump[3], bowling_stump[0], bowling_stump[3]
    x3, y3, x4, y4 = batting_stump[2], batting_stump[3], bowling_stump[2], bowling_stump[3]

    L1 = line_from_points((x1,y1), (x2,y2))
    L2 = line_from_points((x3,y3), (x4,y4))

    vp = np.cross(L1, L2)
    vp /= vp[2]

    print(f"Vanishing point: {vp[:2]}")

    pitch_length_pixels = dist_pixels((x1, y1), (x2, y2))
    print(f"Pitch point: {self.PITCH_POINT}")
    px = x1 + (self.PITCH_POINT[1] - y1) * (x2 - x1) / (y2 - y1)
    pitch_point = (px, self.PITCH_POINT[1])
    print(f"Projected pitch point: {pitch_point}")

    pitch_to_vp_pixels = dist_pixels(pitch_point, vp[:2]) #BV

    ball_stump_to_vp_pixels = dist_pixels((bowling_stump[0], bowling_stump[3]), vp[:2]) #AV
    
    pitch_to_bat_stump_pixels = dist_pixels(pitch_point, (batting_stump[0], batting_stump[3])) #BC

    bat_stump_to_bowl_stump_pixels = dist_pixels((batting_stump[0], batting_stump[3]), (bowling_stump[0], bowling_stump[3])) #AC

    length_of_ball = REAL_PITCH_LENGTH * pitch_to_bat_stump_pixels * ball_stump_to_vp_pixels / (pitch_to_vp_pixels * bat_stump_to_bowl_stump_pixels)

    print(f"Estimated Ball Length (metres): {length_of_ball:.2f}")

    length_category = None
    if length_of_ball < 1.22:
        length_category = "Full Toss"
    elif length_of_ball < 3.66:
        length_category = "Yorker"
    elif length_of_ball < 6.1:
        length_category = "Slot"
    elif length_of_ball < 9.14:
        length_category = "Good Length"
    else:
        length_category = "Short"
    # ==========================================================
    # DEBUG VISUALIZATION
    # ==========================================================
    try:
        import cv2
        import matplotlib.pyplot as plt
        from pathlib import Path

        img = cv2.imread(self.two_boxes_image)

        if img is not None:

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            fig, ax = plt.subplots(figsize=(12, 8))
            ax.imshow(img)

            # --------------------------------------------------
            # Draw stump boxes
            # --------------------------------------------------
            for i, box in enumerate(self.DETECTED_BOXES):
                x1b, y1b, x2b, y2b = box

                rect = plt.Rectangle(
                    (x1b, y1b),
                    x2b - x1b,
                    y2b - y1b,
                    fill=False,
                    linewidth=2,
                    label=f"Box {i}"
                )
                ax.add_patch(rect)

            # --------------------------------------------------
            # Draw perspective lines
            # --------------------------------------------------
            ax.plot(
                [x1, x2],
                [y1, y2],
                linewidth=2,
                label="Left stump edge"
            )

            ax.plot(
                [x3, x4],
                [y3, y4],
                linewidth=2,
                label="Right stump edge"
            )

            # Extend lines towards VP
            ax.plot(
                [x1, vp[0]],
                [y1, vp[1]],
                linestyle="--",
                alpha=0.7
            )

            ax.plot(
                [x3, vp[0]],
                [y3, vp[1]],
                linestyle="--",
                alpha=0.7
            )

            # --------------------------------------------------
            # Important points
            # --------------------------------------------------
            A = (bowling_stump[0], bowling_stump[3])      # Bowling stump
            B = pitch_point                               # Projected pitch point
            C = (batting_stump[0], batting_stump[3])      # Batting stump
            V = (vp[0], vp[1])

            ax.scatter(*A, s=100)
            ax.scatter(*B, s=100)
            ax.scatter(*C, s=100)
            ax.scatter(*V, s=150, marker='x')

            ax.text(A[0], A[1], "A", fontsize=12)
            ax.text(B[0], B[1], "B", fontsize=12)
            ax.text(C[0], C[1], "C", fontsize=12)
            ax.text(V[0], V[1], "V", fontsize=12)

            # --------------------------------------------------
            # Distances used in formula
            # --------------------------------------------------
            ax.plot(
                [B[0], C[0]],
                [B[1], C[1]],
                linewidth=2,
                label=f"BC={pitch_to_bat_stump_pixels:.1f}"
            )

            ax.plot(
                [A[0], V[0]],
                [A[1], V[1]],
                linewidth=2,
                label=f"AV={ball_stump_to_vp_pixels:.1f}"
            )

            ax.plot(
                [B[0], V[0]],
                [B[1], V[1]],
                linewidth=2,
                label=f"BV={pitch_to_vp_pixels:.1f}"
            )

            # --------------------------------------------------
            # Pitch point horizontal reference
            # --------------------------------------------------
            ax.axhline(
                y=self.PITCH_POINT[1],
                linestyle=":",
                alpha=0.6
            )

            ax.set_title(
                f"Ball Length Debug\n"
                f"Length = {length_of_ball:.2f} m"
                f" ({length_category})"
            )

            ax.legend()

            # --------------------------------------------------
            # Save image
            # --------------------------------------------------
            debug_path = (
                Path(self.two_boxes_image).parent
                / f"{Path(self.two_boxes_image).stem}_ball_length_debug.png"
            )

            plt.savefig(debug_path, bbox_inches="tight", dpi=200)
            plt.close()

            print(f"Saved debug image: {debug_path}")

    except Exception as e:
        print(f"Failed to generate debug plot: {e}")
    return length_of_ball, length_category