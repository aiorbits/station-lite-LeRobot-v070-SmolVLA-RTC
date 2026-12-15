"""Where is the red 3-box container? One head-camera picture in, "in place / off / not there" out (7 Dec).

    look = judge([outline(picture), outline(next_picture), ...])
    -> {"state": "in_place" | "off" | "blocked" | "missing", "dx_mm": ..., "dy_mm": ..., "turn_deg": ..., "text": "..."}

The container is the one big red thing on the table (a brick is ~150 px, the container ~6800 px). Its outline
(smallest rectangle around it) is compared with HOME_*, the outline it had in the box recordings of 3 + 4 Dec
(checked by tests/test_container.py), which is the spot both box models were trained on.
Only looks; it never moves anything.
"""
from __future__ import annotations

import math

import numpy as np

TABLE = (50, 128, 600, 365)            # the table in the head picture (u0, v0, u1, v1)
MIN_AREA_PX = 2500                      # smaller = bricks, not the container
HOME_U, HOME_V = 323.1, 166.5           # on its mark: first pictures of the 150 box recordings (all within 2 px)
HOME_TURN_DEG = 2.0                     # the same 150: 0.0 to 4.1 (the three boxes are not in one straight line)
HOME_LONG_PX = 125.0                    # 123-127 there, 127-131 lying at the left end of the table (25 Nov photos)
MIN_LONG_PX = 112.0                     # shorter = something covers part of it
MM_PER_PX = 3.0                         # grid cells: 2.9-3.2 mm per px on both arms
TOL_MM, TOL_DEG = 15.0, 5.0             # first values, NOT tuned on the robot yet (recordings: within 6 mm, 2 deg)
WORK_AREA = (250, 128, 395, 270)        # mark + grids: no container in here in cork-pad mode


def outline(img) -> dict | None:
    """The container's middle (px), long side, short side (px), turn (deg, 0 = along the wall) and area."""
    import cv2
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 130, 45), (9, 255, 255)) | cv2.inRange(hsv, (172, 130, 45), (180, 255, 255))
    keep = np.zeros_like(mask)
    u0, v0, u1, v1 = TABLE
    keep[v0:v1, u0:u1] = mask[v0:v1, u0:u1]
    keep = cv2.morphologyEx(keep, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    found, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not found:
        return None
    big = max(found, key=cv2.contourArea)
    area = float(cv2.contourArea(big))
    if area < MIN_AREA_PX:
        return None
    rect = cv2.minAreaRect(big)
    (u, v), box = rect[0], cv2.boxPoints(rect)
    sides = [box[1] - box[0], box[2] - box[1]]
    long_side, short_side = sorted(sides, key=lambda s: -float(np.hypot(*s)))
    turn = math.degrees(math.atan2(float(long_side[1]), float(long_side[0])))
    turn = (turn + 90.0) % 180.0 - 90.0
    return {"u": float(u), "v": float(v), "long": float(np.hypot(*long_side)), "short": float(np.hypot(*short_side)),
            "turn": turn, "area": area}


def judge(outlines: list[dict | None]) -> dict:
    """Several looks (arms at Home) -> one answer. The middle value of each number, so one bad picture does not count."""
    seen = [o for o in outlines if o is not None]
    if len(seen) * 2 <= len(outlines):
        return {"state": "missing", "text": "I can't see the container on the table."}
    o = {k: float(np.median([x[k] for x in seen])) for k in ("u", "v", "long", "short")}
    d_turns = [(x["turn"] - HOME_TURN_DEG + 90.0) % 180.0 - 90.0 for x in seen]      # 89 and -89 deg are neighbours
    turn = sorted(d_turns, key=abs)[len(d_turns) // 2]
    dx, dy = (o["u"] - HOME_U) * MM_PER_PX, (o["v"] - HOME_V) * MM_PER_PX
    out = {"dx_mm": round(dx, 1), "dy_mm": round(dy, 1), "turn_deg": round(turn, 1), "u": o["u"], "v": o["v"]}
    if o["long"] < MIN_LONG_PX:
        return {**out, "state": "blocked", "text": "Something covers part of the container."}
    off = math.hypot(dx, dy)
    if off <= TOL_MM and abs(turn) <= TOL_DEG:
        return {**out, "state": "in_place", "text": "Container already in place!"}
    parts = []
    if abs(dx) > TOL_MM / 2:
        parts.append(f"{abs(dx) / 10:.0f} cm too far {'right' if dx > 0 else 'left'}")
    if abs(dy) > TOL_MM / 2:
        parts.append(f"{abs(dy) / 10:.0f} cm too {'close to the robot' if dy > 0 else 'close to the wall'}")
    if abs(turn) > TOL_DEG:
        parts.append(f"turned about {abs(turn):.0f}\u00b0")
    return {**out, "state": "off", "text": "The container is " + " and ".join(parts) + "."}


def in_work_area(outlines: list[dict | None]) -> bool:
    """Cork-pad mode: is the container (any part) on the mark or the grids?"""
    u0, v0, u1, v1 = WORK_AREA
    hits = 0
    for o in outlines:
        if o is None:
            continue
        t = math.radians(o["turn"])
        half_u = abs(math.cos(t)) * o["long"] / 2 + abs(math.sin(t)) * o["short"] / 2
        half_v = abs(math.sin(t)) * o["long"] / 2 + abs(math.cos(t)) * o["short"] / 2
        hits += (o["u"] + half_u > u0 and o["u"] - half_u < u1 and o["v"] + half_v > v0 and o["v"] - half_v < v1)
    return hits * 2 > len(outlines)

