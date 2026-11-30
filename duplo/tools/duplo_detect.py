"""DUPLO piece finder for the head camera (cam_high), right-arm grid R1-R9.

Why not the teacher's detect_high_cam_grid_target: it was made for a 27 mm cube and
measures blobs with cv2.contourArea. From the head camera a teal 1x2 is only about
5 x 9 pixels; contourArea undercounts such tiny blobs (22-48 on our demos), so even with
the 19 Nov size patch (min 30) it missed 5 of the 23 teal 1x2 demos, and R7 sat at 35.

What this does instead (tuned and tested on the first frame of all 99 right-arm demos,
see test_duplo_detect.py):
  - counts mask PIXELS (connected components), not polygon area;
  - same colour ranges as the teacher, except yellow ignores dark pixels (value < 120):
    the brown target pad is value ~90, yellow pieces ~150-165, so a yellow piece next to
    the pad no longer merges with it;
  - keeps the teacher's grid: HIGH_CAM_GRID_CENTERS_PX, GRID_HOVER_POSES, 11.5 px to a cell.
"""
from __future__ import annotations

import math

import numpy as np

from build_grasp_replay_cases import GRID_HOVER_POSES, HIGH_CAM_GRID_CENTERS_PX, parse_target_color

TABLE_ROI = (325, 210, 385, 265)     # teacher's head-camera grid area (u0, v0, u1, v1)
MIN_PIXELS = 20                      # smallest piece: teal 1x2 = 34-60 px on the demos
MAX_PIXELS = 700                     # largest piece: 2x4
MAX_ASPECT = 4.0                     # a 1x2 seen at 90 deg looked up to 3.3 long/wide
MAX_DIST_TO_CELL_PX = 11.5           # teacher's value
YELLOW_MIN_VALUE = 120               # brown pad ~90, yellow pieces ~150-165
YELLOW_MIN_SAT = 70
# Stricter yellow used only on/around the cork pad by duplo_recognize (25 Nov photos: the cork's
# bright spots pass the normal yellow as blobs up to 283 px; yellow pieces are S 217-255, V 146-180)
YELLOW_STRICT_MIN_SAT = 200
YELLOW_STRICT_MIN_VALUE = 135
TEAL_MIN_HUE = 70


def colour_mask(hsv, colour):
    import cv2
    c = parse_target_color(colour)
    if c == "red":
        return cv2.bitwise_or(cv2.inRange(hsv, (0, 70, 50), (14, 255, 255)),
                              cv2.inRange(hsv, (165, 70, 50), (180, 255, 255)))
    if c == "yellow":
        return cv2.inRange(hsv, (16, YELLOW_MIN_SAT, YELLOW_MIN_VALUE), (36, 255, 255))
    if c == "green":
        return cv2.inRange(hsv, (35, 50, 40), (85, 255, 255))
    if c == "blue":   # blue + cyan (teacher), cyan widened 75 -> 70: DUPLO teal is hue 76-80,
        # but demo row 59 (teal 1x2, R1, 45 deg) came out at 72-75
        return cv2.bitwise_or(cv2.inRange(hsv, (88, 50, 40), (135, 255, 255)),
                              cv2.inRange(hsv, (TEAL_MIN_HUE, 50, 40), (88, 255, 255)))
    raise ValueError(f"unknown colour {colour!r}")


def _load_bgr(image):
    import cv2
    if isinstance(image, (str, bytes, bytearray, memoryview)) or hasattr(image, "__fspath__"):
        if isinstance(image, (bytes, bytearray, memoryview)):
            return cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        return cv2.imread(str(image), cv2.IMREAD_COLOR)
    return np.asarray(image)


def find_pieces(image, colour):
    """All pieces of this colour on the grid: list of dicts, largest first."""
    import cv2
    bgr = _load_bgr(image)
    if bgr is None or bgr.ndim != 3:
        return []
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = colour_mask(hsv, colour)
    n, labels, stats, cents = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    u0, v0, u1, v1 = TABLE_ROI
    found = []
    for i in range(1, n):
        px = int(stats[i, cv2.CC_STAT_AREA])
        if not MIN_PIXELS <= px <= MAX_PIXELS:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        if not (u0 <= cx <= u1 and v0 <= cy <= v1):
            continue
        ys, xs = np.nonzero(labels == i)
        (_, _), (w, h), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        aspect = max(w, h) / max(1.0, min(w, h))
        if aspect > MAX_ASPECT:
            continue
        cell = min(HIGH_CAM_GRID_CENTERS_PX, key=lambda k: math.hypot(cx - HIGH_CAM_GRID_CENTERS_PX[k][0],
                                                                       cy - HIGH_CAM_GRID_CENTERS_PX[k][1]))
        dist = math.hypot(cx - HIGH_CAM_GRID_CENTERS_PX[cell][0], cy - HIGH_CAM_GRID_CENTERS_PX[cell][1])
        if dist > MAX_DIST_TO_CELL_PX:
            continue
        hover = GRID_HOVER_POSES[cell]
        found.append({"cell": cell, "cx": round(cx, 1), "cy": round(cy, 1), "area": px,
                      "aspect": round(aspect, 2), "dist_to_cell_px": round(dist, 1),
                      "color": parse_target_color(colour),
                      "hover_xyz": hover[:3].tolist(), "hover_pose": hover.tolist()})
    found.sort(key=lambda d: -d["area"])
    return found


def find_piece(image, colour):
    """The largest piece of this colour on the grid, or None."""
    found = find_pieces(image, colour)
    return found[0] if found else None
