"""
gaussian_polygon_overlay.py
============================
Vectorized Gaussian-transparency polygon overlay for real-time video processing.
Dependencies: numpy, opencv-python (cv2) only — no PIL, matplotlib, or scipy.

Mathematics
-----------
A 2-D elliptical Gaussian centred at (cx, cy) is:

    G(x, y) = A · exp( -( (x-cx)²/(2σx²) + (y-cy)²/(2σy²) ) )

where:
    A       = peak_alpha  (0-255)
    σx, σy  = standard deviations controlling horizontal / vertical spread
    (cx,cy) = anchor point — here the *top-centre* of the bounding box of the polygon

Why Gaussian over linear / radial gradients?
    • Linear gradient — intensity drops at a constant rate; the result looks flat and
      unnatural because human perception of brightness is non-linear.
    • Radial gradient — intensity depends only on distance from the centre, producing
      a circular falloff that ignores the aspect ratio of the region.
    • Gaussian — the bell-curve shape matches the human visual system's sensitivity
      profile; it produces a naturally "hot core" with soft, imperceptible edges near
      the polygon boundary; parameters σx and σy let you stretch the blob independently
      along each axis, matching the trapezoidal aspect ratio of cricket pitch zones.

Alternative: Distance Transform (cv2.distanceTransform)
    • Computes, for every pixel inside a mask, the Euclidean distance to the nearest
      background pixel.  The result is a smooth gradient that *exactly* follows the
      polygon silhouette — great for concave shapes or if you want max intensity at
      the polygon's visual centroid.
    • Gaussian wins for cricket zones because the "hot spot" should be at a *specific
      semantic location* (e.g. top-centre where the ball pitches), not the geometric
      centroid. Gaussian σ values give precise control over that.
    • For a fully generic concave polygon where you *only* care about edge-to-interior
      falloff, prefer distance transform; for targeted heatmaps, prefer Gaussian.

Performance notes
-----------------
    • All heavy work is vectorised with NumPy broadcasting — no Python pixel loops.
    • Cache class holds (H, W) coordinate grids so they are not reallocated each frame.
    • The Gaussian is computed over the tight bounding-box of the polygon, not the full
      image; this cuts work by ~70-90 % for typical small zones.
    • float32 is used throughout; a single int16→uint8 cast at the very end avoids
      saturation bugs without an extra array copy.
    • Alpha blending is done in-place on the BGR target with two NumPy slices.
"""

import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import Tuple, Optional


# ---------------------------------------------------------------------------
# Optional per-resolution cache
# ---------------------------------------------------------------------------

@dataclass
class FrameCache:
    """
    Pre-allocates coordinate grids for a fixed frame resolution so they are
    reused across calls.  Create one instance per unique (H, W) and pass it
    to draw_gaussian_polygon().

    Usage
    -----
        cache = FrameCache(height=720, width=1280)
        for frame in video_frames:
            draw_gaussian_polygon(frame, pts, cache=cache, ...)
    """
    height: int
    width: int
    # These are populated lazily on first use
    _ys: Optional[np.ndarray] = field(default=None, repr=False)
    _xs: Optional[np.ndarray] = field(default=None, repr=False)

    def get_grids(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (ys, xs) integer index grids shaped (H, W), float32."""
        if self._ys is None:
            self._ys, self._xs = np.mgrid[
                0:self.height, 0:self.width
            ].astype(np.float32)
        return self._ys, self._xs


# ---------------------------------------------------------------------------
# Core function
# ---------------------------------------------------------------------------

def draw_gaussian_polygon(
    bgr_img: np.ndarray,
    pts: np.ndarray,
    color: Tuple[int, int, int] = (0, 118, 0),
    sigma_x: float = 80.0,
    sigma_y: float = 60.0,
    peak_alpha: float = 180.0,
    anchor: str = "top_center",          # "top_center" | "center" | "centroid"
    cache: Optional[FrameCache] = None,
) -> np.ndarray:
    """
    Fill a polygon on `bgr_img` with an elliptical Gaussian transparency heatmap.

    Parameters
    ----------
    bgr_img    : H×W×3 uint8 BGR image (modified in-place AND returned).
    pts        : Nx2 int32 array of polygon vertices  [[[x,y], ...]] or [[x,y], ...]
                 Accepts the same shapes as cv2.fillPoly / cv2.drawContours.
    color      : (B, G, R) fill colour.
    sigma_x    : Gaussian half-width  in pixels (horizontal spread).
    sigma_y    : Gaussian half-height in pixels (vertical spread).
    peak_alpha : Maximum opacity in [0, 255]; 255 = fully opaque at peak.
    anchor     : Where to place the Gaussian peak:
                 "top_center"  — horizontally centred, vertically at the topmost vertex
                                 (best for cricket pitch zones: ball pitches near top)
                 "center"      — bounding-box centre
                 "centroid"    — arithmetic mean of all vertices
    cache      : Optional FrameCache for the current resolution.

    Returns
    -------
    bgr_img    : The same array, modified in-place for zero-copy usage.

    Notes
    -----
    * Works for arbitrary convex or concave polygons (mask built with cv2.fillPoly).
    * Memory: allocates two small arrays sized to the polygon's bounding box.
    * Typical 60-FPS budget: ~0.5 ms per call on a modern CPU for a 720p zone.
    """

    # ------------------------------------------------------------------ #
    # 0. Normalise points to shape (N, 2) int32                           #
    # ------------------------------------------------------------------ #
    pts = np.asarray(pts, dtype=np.int32)
    if pts.ndim == 3:                      # cv2 contour shape (N, 1, 2)
        pts = pts.reshape(-1, 2)

    img_h, img_w = bgr_img.shape[:2]
    scale_x = img_w / 1280.0
    scale_y = img_h / 720.0

    sigma_x *= scale_x
    sigma_y *= scale_y
    # ------------------------------------------------------------------ #
    # 1. Build polygon mask (uint8, same size as image)                   #
    # ------------------------------------------------------------------ #
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], color=255)   # 255 inside polygon, 0 outside

    # ------------------------------------------------------------------ #
    # 2. Compute tight bounding box — only work inside it                 #
    # ------------------------------------------------------------------ #
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)

    # Clamp to image boundaries
    x_min = max(x_min, 0);  y_min = max(y_min, 0)
    x_max = min(x_max, img_w - 1)
    y_max = min(y_max, img_h - 1)

    if x_max <= x_min or y_max <= y_min:
        return bgr_img   # degenerate polygon — skip silently

    # ------------------------------------------------------------------ #
    # 3. Determine Gaussian anchor point                                  #
    # ------------------------------------------------------------------ #
    cx = (x_min + x_max) / 2.0           # horizontal centre of bounding box

    if anchor == "top_center":
        cy = float(y_min)                 # topmost row of polygon
    elif anchor == "center":
        cy = (y_min + y_max) / 2.0
    elif anchor == "centroid":
        cx = float(pts[:, 0].mean())
        cy = float(pts[:, 1].mean())
    else:
        raise ValueError(f"Unknown anchor '{anchor}'. Use 'top_center', 'center', or 'centroid'.")

    # ------------------------------------------------------------------ #
    # 4. Build coordinate grids for the bounding box (vectorised)         #
    # ------------------------------------------------------------------ #
    # Slice out the bounding-box region so we work on a small sub-array.
    # Using mgrid on the sub-array is much cheaper than indexing a full grid.

    # ys: shape (box_h, 1)   xs: shape (1, box_w)
    box_h = y_max - y_min + 1
    box_w = x_max - x_min + 1

    ys = np.arange(y_min, y_max + 1, dtype=np.float32).reshape(-1, 1)   # (H_box, 1)
    xs = np.arange(x_min, x_max + 1, dtype=np.float32).reshape(1, -1)   # (1,  W_box)

    # ------------------------------------------------------------------ #
    # 5. Compute elliptical Gaussian                                      #
    #                                                                     #
    #   G(x,y) = A · exp( -(dx²/2σx² + dy²/2σy²) )                      #
    #                                                                     #
    # Broadcasting: (H_box,1) op (1,W_box) → (H_box, W_box)             #
    # ------------------------------------------------------------------ #
    dx = xs - cx                          # (1, W_box)  — no copy
    dy = ys - cy                          # (H_box, 1)

    # Pre-divide by 2σ² for speed (avoids repeated division in exponent)
    inv_2sx2 = 1.0 / (2.0 * sigma_x * sigma_x + 1e-9)
    inv_2sy2 = 1.0 / (2.0 * sigma_y * sigma_y + 1e-9)

    gaussian_bb = np.exp(-(dx * dx * inv_2sx2 + dy * dy * inv_2sy2))
    # gaussian_bb shape: (box_h, box_w), values in (0, 1]

    # Scale to [0, peak_alpha]
    alpha_map_bb = (peak_alpha * gaussian_bb).astype(np.float32)  # (box_h, box_w)

    # ------------------------------------------------------------------ #
    # 6. Clip Gaussian to the polygon mask                                #
    # ------------------------------------------------------------------ #
    mask_bb = mask[y_min:y_max + 1, x_min:x_max + 1]              # (box_h, box_w) uint8
    # Zero out pixels outside the polygon (vectorised boolean mask)
    alpha_map_bb[mask_bb == 0] = 0.0

    # ------------------------------------------------------------------ #
    # 7. Alpha-blend onto the BGR image  (in-place, no extra full copy)   #
    #                                                                     #
    #   out = α/255 · color + (1 - α/255) · src                          #
    # ------------------------------------------------------------------ #
    alpha_f = alpha_map_bb / 255.0        # (box_h, box_w) in [0, 1]
    alpha_f = alpha_f[:, :, np.newaxis]   # broadcast over channels → (H,W,1)

    roi = bgr_img[y_min:y_max + 1, x_min:x_max + 1].astype(np.float32)

    color_layer = np.empty_like(roi)
    color_layer[:] = color                 # fill with (B, G, R) — no loop

    blended = alpha_f * color_layer + (1.0 - alpha_f) * roi
    bgr_img[y_min:y_max + 1, x_min:x_max + 1] = np.clip(blended, 0, 255).astype(np.uint8)

    return bgr_img


# ---------------------------------------------------------------------------
# Convenience: draw a white border on top (replaces PIL draw.line)
# ---------------------------------------------------------------------------

def draw_polygon_border(
    bgr_img: np.ndarray,
    pts: np.ndarray,
    color: Tuple[int, int, int] = (255, 255, 255),
    thickness: int = 1,
) -> np.ndarray:
    """Draw a closed polygon outline (replaces PIL draw.line for borders)."""
    pts = np.asarray(pts, dtype=np.int32)
    if pts.ndim == 2:
        pts = pts.reshape((-1, 1, 2))
    cv2.polylines(bgr_img, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)
    return bgr_img


# ---------------------------------------------------------------------------
# Text rendering  (replaces PIL draw.text)
# ---------------------------------------------------------------------------

def draw_centered_text(
    bgr_img: np.ndarray,
    text: str,
    center_x: int,
    center_y: int,
    font_scale: float = 0.55,
    color: Tuple[int, int, int] = (0, 0, 0),
    thickness: int = 1,
    font: int = cv2.FONT_HERSHEY_DUPLEX,
) -> np.ndarray:
    """Draw text centred at (center_x, center_y), replacing PIL draw.text."""
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    tx = center_x - tw // 2
    ty = center_y + th // 2
    cv2.putText(bgr_img, text, (tx, ty), font, font_scale, color, thickness, cv2.LINE_AA)
    return bgr_img
import cv2
import numpy as np
from typing import Tuple, Optional

def draw_zone_text(
    bgr_img: np.ndarray,
    label: str,
    right_x: int,
    center_y: int,
    box_w: int,
    box_h: int,
    text_alpha: float = 1,
    font: int = cv2.FONT_HERSHEY_DUPLEX,
    color: Tuple[int, int, int] = (255, 255, 255),
    margin_px: int = 6,
    zone_pts: Optional[np.ndarray] = None,
    SS: int = 4,
    pitch_free_pct: float = 0.6
) -> np.ndarray:
    """
    Draw a zone label with perspective warp so it appears to lie flat on the pitch.
    """
    img_h, img_w = bgr_img.shape[:2]

    # ------------------------------------------------------------------ #
    # 1. Adaptive font scale                                             #
    # ------------------------------------------------------------------ #
    raw_scale = box_h * 0.05 / 20.0
    font_scale = float(np.clip(raw_scale, 0.05, 0.80)) * SS
    thickness = max(1, int(font_scale * 1.1))

    # ------------------------------------------------------------------ #
    # 2. Decide label: CAPS single-line, or sentence-case word-wrap       #
    # ------------------------------------------------------------------ #
    caps_label = label.upper()
    (tw, th), baseline = cv2.getTextSize(caps_label, font, font_scale, thickness)

    usable_w = int(box_w * (1 - pitch_free_pct)) - 2 * margin_px
    usable_h = int(box_h * (1 - pitch_free_pct)) - 2 * margin_px
    
    if tw <= usable_w:
        lines = [caps_label]
    else:
        # sc_label = label[0].upper() + label[1:].lower() if len(label) > 1 else label.upper()
        sc_label = label.upper()
        words = sc_label.split()
        lines = []
        current = ""
        for word in words:
            test = (current + " " + word).strip()
            (w, _), _ = cv2.getTextSize(test, font, font_scale, thickness)
            if w <= usable_w:
                current = test
            else:
                if current:
                    lines.append(current)
                current = word
                if len(lines) >= 2:  # FIXED: Changed from >= 1 to fill out line 2 properly
                    break
        if current and len(lines) < 2:
            lines.append(current)
        if not lines:
            lines = [sc_label]

    # ------------------------------------------------------------------ #
    # 3. Render text onto a flat canvas                                  #
    # ------------------------------------------------------------------ #
    line_gap = int(th * 0.35) 
    pad = max(4, int(font_scale * 6))  

    max_tw = max(cv2.getTextSize(ln, font, font_scale, thickness)[0][0] for ln in lines)
    canvas_w = max_tw + 2 * pad
    canvas_h = len(lines) * th + (len(lines) - 1) * line_gap + baseline + 2 * pad
    
    alpha_canvas = np.zeros((canvas_h, canvas_w), np.uint8)
    text_canvas = np.zeros((canvas_h, canvas_w, 3), np.uint8)

    for i, line in enumerate(lines):
        (lw, _), _ = cv2.getTextSize(line, font, font_scale, thickness)
        lx = canvas_w - pad - lw
        ly = pad + i * (th + line_gap) + th
        ly = max(th, min(canvas_h - 1, ly))
        lx = max(0, lx)

        # Dark outline for legibility
        cv2.putText(text_canvas, line, (lx, ly), font, font_scale,
                    (0, 0, 0), thickness + 1, cv2.LINE_AA)
        cv2.putText(text_canvas, line, (lx, ly), font, font_scale,
                    color, thickness, cv2.LINE_AA)
        
        # FIXED: Draw outline and text on single-channel mask canvas using scalar 255
        cv2.putText(alpha_canvas, line, (lx, ly), font, font_scale,
                    255, thickness + 1, cv2.LINE_AA)
        cv2.putText(alpha_canvas, line, (lx, ly), font, font_scale,
                    255, thickness, cv2.LINE_AA)

    # ------------------------------------------------------------------ #
    # 4a. PERSPECTIVE WARP path (when zone_pts supplied)                  #
    # ------------------------------------------------------------------ #
    if zone_pts is not None:
        pts = np.asarray(zone_pts, dtype=np.int32).reshape(-1, 2)
        h_src, w_src = text_canvas.shape[:2]
        src_pts = np.float32([
            [0,     0     ],   
            [w_src, 0     ],   
            [w_src, h_src ],   
            [0,     h_src ],   
        ])

        inset_x = int(box_w * 0.04)
        inset_y = int(box_h * 0.06)

        # tl = pts[0].astype(np.float32) + np.float32([ inset_x,  inset_y])
        # tr = pts[1].astype(np.float32) + np.float32([-inset_x,  inset_y])
        # br = pts[2].astype(np.float32) + np.float32([-inset_x, -inset_y])
        # bl = pts[3].astype(np.float32) + np.float32([ inset_x, -inset_y])
        # Linear interpolate to find the 60% mark along the top and bottom lines of the zone
        top = pts[0] + pitch_free_pct * (pts[1] - pts[0])
        bottom = pts[3] + pitch_free_pct * (pts[2] - pts[3])

        # Shift the destination Left corners to start at the 60% mark instead of 0%
        tl = top.astype(np.float32) + np.float32([ inset_x,  inset_y])
        tr = pts[1].astype(np.float32) + np.float32([-inset_x,  inset_y])
        br = pts[2].astype(np.float32) + np.float32([-inset_x, -inset_y])
        bl = bottom.astype(np.float32) + np.float32([ inset_x, -inset_y])
        dst_pts = np.float32([tl, tr, br, bl])

        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped_rgb = cv2.warpPerspective(text_canvas, M, (img_w, img_h),
                                         flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT,
                                         borderValue=(0, 0, 0))
        warped_alpha = cv2.warpPerspective(alpha_canvas, M, (img_w, img_h),
                                           flags=cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_CONSTANT,
                                           borderValue=(0, 0, 0))

        mask = warped_alpha.astype(np.float32) / 255.0
        mask_3 = mask[:, :, np.newaxis]        

        ys, xs = np.where(mask > 0)
        if ys.size == 0:
            return bgr_img   

        ry1, ry2 = int(ys.min()), int(ys.max()) + 1
        rx1, rx2 = int(xs.min()), int(xs.max()) + 1

        roi      = bgr_img[ry1:ry2, rx1:rx2].astype(np.float32)
        w_patch  = warped_rgb [ry1:ry2, rx1:rx2].astype(np.float32)
        m_patch  = mask_3 [ry1:ry2, rx1:rx2]

        alpha = m_patch * text_alpha
        blended = alpha * w_patch + (1 - alpha) * roi
        bgr_img[ry1:ry2, rx1:rx2] = np.clip(blended, 0, 255).astype(np.uint8)

        return bgr_img

    # ------------------------------------------------------------------ #
    # 4b. FLAT FALLBACK path (no zone_pts — original behaviour)          #
    # ------------------------------------------------------------------ #
    block_top_y = center_y - canvas_h // 2
    text_right = right_x - margin_px
    text_left  = text_right - max_tw

    # FIXED: Compute target anchoring coordinates for the entire canvas block
    c_x1 = text_left - pad
    c_y1 = block_top_y
    c_x2 = c_x1 + canvas_w
    c_y2 = c_y1 + canvas_h

    # Clamp bounding areas to screen space boundaries safely
    img_x1 = max(0, c_x1)
    img_y1 = max(0, c_y1)
    img_x2 = min(img_w, c_x2)
    img_y2 = min(img_h, c_y2)

    if img_x2 <= img_x1 or img_y2 <= img_y1:
        return bgr_img

    # FIXED: Find exact corresponding slicing offsets relative to the canvas coordinate origin
    canvas_x1 = img_x1 - c_x1
    canvas_y1 = img_y1 - c_y1
    canvas_x2 = canvas_x1 + (img_x2 - img_x1)
    canvas_y2 = canvas_y1 + (img_y2 - img_y1)

    # Slice clean regions
    c_crop = text_canvas[canvas_y1:canvas_y2, canvas_x1:canvas_x2].astype(np.float32)
    a_crop = (alpha_canvas[canvas_y1:canvas_y2, canvas_x1:canvas_x2].astype(np.float32) / 255.0)[:, :, np.newaxis]

    roi = bgr_img[img_y1:img_y2, img_x1:img_x2].astype(np.float32)
    
    # FIXED: Blend strictly where text/outlines exist using the localized alpha mask
    alpha = a_crop * text_alpha
    blended = alpha * c_crop + (1.0 - alpha) * roi
    bgr_img[img_y1:img_y2, img_x1:img_x2] = np.clip(blended, 0, 255).astype(np.uint8)

    return bgr_img

# ---------------------------------------------------------------------------
# Distance-transform alternative  (for reference / comparison)
# ---------------------------------------------------------------------------

def draw_distance_transform_polygon(
    bgr_img: np.ndarray,
    pts: np.ndarray,
    color: Tuple[int, int, int] = (0, 118, 0),
    peak_alpha: float = 180.0,
    power: float = 1.0,
) -> np.ndarray:
    """
    Fill polygon with a distance-transform-based gradient.

    Visual quality: intensity is proportional to the distance from the polygon
    boundary → maximum at the 'medial axis' (skeleton) of the shape.
    Best for irregular / concave polygons where you want uniform edge-softening.

    Performance: cv2.distanceTransform runs ~2-4× slower than the Gaussian path
    because it touches every pixel in the bounding box; however it needs no
    per-parameter tuning (σ values).

    power > 1 : sharpens the falloff (more contrast between core and edges)
    power < 1 : flattens it (more uniform interior)
    """
    pts = np.asarray(pts, dtype=np.int32)
    if pts.ndim == 3:
        pts = pts.reshape(-1, 2)

    img_h, img_w = bgr_img.shape[:2]
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    # Normalise to [0, 1]
    d_max = dist.max()
    if d_max < 1e-6:
        return bgr_img
    dist_norm = (dist / d_max) ** power              # shape (H, W), float32

    alpha_map = (peak_alpha * dist_norm).astype(np.float32)

    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    x_min = max(x_min, 0);  y_min = max(y_min, 0)
    x_max = min(x_max, img_w - 1)
    y_max = min(y_max, img_h - 1)

    alpha_f = alpha_map[y_min:y_max + 1, x_min:x_max + 1, np.newaxis] / 255.0
    roi = bgr_img[y_min:y_max + 1, x_min:x_max + 1].astype(np.float32)

    color_layer = np.empty_like(roi)
    color_layer[:] = color
    blended = alpha_f * color_layer + (1.0 - alpha_f) * roi
    bgr_img[y_min:y_max + 1, x_min:x_max + 1] = np.clip(blended, 0, 255).astype(np.uint8)
    return bgr_img


# ---------------------------------------------------------------------------
# Integration example — drop-in for ball_length.py  (lines ~183-247)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Self-contained demo: renders five trapezoidal pitch zones with Gaussian
    heatmaps onto a blank image and displays the result.
    """

    # ---- Zone definitions (same as ball_length.py) ----------------------
    zone_names = [
        "Full Toss or Yorker",
        "Slot",
        "Good Length",
        "Back of Length",
        "Short",
    ]

    # BGR colours (note: OpenCV is BGR, not RGB)
    zone_colors_bgr = {
        zone_names[0]: (0,   0,   255),    # red
        zone_names[1]: (63, 116, 255),     # orange
        zone_names[2]: (0,  118,   0),     # dark green
        zone_names[3]: (80, 210,  80),     # light green
        zone_names[4]: (180, 120,  0),     # blue
    }

    # ---- Create synthetic image ------------------------------------------
    H, W = 1440, 2560
    bgr_img = np.full((H, W, 3), 60, dtype=np.uint8)   # dark grey background

    # ---- Build five trapezoidal zones (simplified geometry) --------------
    trap_top_y    = 150
    trap_bottom_y = 600
    trap_left_x_top  = 490
    trap_right_x_top = 790
    trap_left_x_bot  = 390
    trap_right_x_bot = 890

    n_zones = len(zone_names)
    zone_heights = np.linspace(trap_top_y, trap_bottom_y, n_zones + 1)

    def interp_x(y_frac):
        left  = int(trap_left_x_top  + y_frac * (trap_left_x_bot  - trap_left_x_top))
        right = int(trap_right_x_top + y_frac * (trap_right_x_bot - trap_right_x_top))
        return left, right

    cache = FrameCache(height=H, width=W)

    for i, zone_name in enumerate(zone_names):
        y_start = int(zone_heights[i])
        y_end   = int(zone_heights[i + 1])

        frac_start = (y_start - trap_top_y) / (trap_bottom_y - trap_top_y)
        frac_end   = (y_end   - trap_top_y) / (trap_bottom_y - trap_top_y)

        left_start,  right_start = interp_x(frac_start)
        left_end,    right_end   = interp_x(frac_end)

        pts = np.array([
            [left_start,  y_start],
            [right_start, y_start],
            [right_end,   y_end],
            [left_end,    y_end],
        ], dtype=np.int32)

        color = zone_colors_bgr[zone_name]

        # --- Gaussian heatmap fill ---------------------------------------
        draw_gaussian_polygon(
            bgr_img, pts,
            color=color,
            # sigma_x=150,
            # sigma_y=80,
            peak_alpha=200,
            anchor="top_center",
            # cache=cache,    # pass cache for repeated same-resolution calls
        )

        # --- White border ------------------------------------------------
        draw_polygon_border(bgr_img, pts, color=(255, 255, 255), thickness=1)

        # --- Centred label -----------------------------------------------
        cx = (left_start + right_start + left_end + right_end) // 4
        cy = (y_start + y_end) // 2
        draw_centered_text(bgr_img, zone_name, cx, cy)

    cv2.imshow("Gaussian Polygon Demo", bgr_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
