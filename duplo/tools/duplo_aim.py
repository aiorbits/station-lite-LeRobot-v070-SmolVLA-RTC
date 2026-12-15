"""Wrist-camera aiming for DUPLO grasps (right arm): centre the gripper on the piece and
turn the wrist to the grip rule, before the grasp. Used by duplo_client.py --aim.

Reused from the teacher's repo (build_grasp_replay_cases.py, imported):
    detect_wrist_block_obb        piece outline (centre, long-axis angle) in the wrist image
    raycast_wrist_pixel_to_table  wrist pixel -> table point, calibrated right wrist camera
    project_wrist_world_point     table point -> wrist pixel at a given hand pose

Targets measured from the 99 right-arm DUPLO demos at the moment the gripper starts to close
(scratch script aim_measure.py, 24 Nov): the piece centre sits at wrist pixel (327, 314)
(spread about 8 px = 4 mm) for every piece; the piece's long axis is vertical in the image
(about -88 deg) for the long-side grip (0 and 45 deg pieces) and horizontal (about -4 deg)
for the short-end grip (90 deg pieces); square faces sit at about -5 deg (mod 90).

Grip rule (agreed 23 Nov): long sides at 0 / 45 / 135 deg, short ends at 90 deg (wrist not
turned), squares on a flat side. In wrist terms: use the long-side grip unless it needs more
than LONG_SIDE_MAX_TURN_DEG of wrist turn, then use the short-end grip.
"""
from __future__ import annotations

import math

import numpy as np

from build_grasp_replay_cases import (  # teacher's code
    WRIST_CAM_FX, WRIST_CAM_FY, WRIST_CAM_R_EE_TO_CAM, WRIST_CAM_T_EE_TO_CAM_M, WRIST_CAM_TABLE_OBJ_Z_M,
    WRIST_CAM_U0, WRIST_CAM_V0, _enrich_block_obb_geometry, _euler_xyz_to_matrix, parse_target_color,
)

# Wrist camera mount in use (hand -> camera rotation, offset) and the table-object plane height.
# Right = the teacher's calibration, unchanged. set_arm("left") switches to the left mount solved
# from the 64 left recordings (see LEFT_PROFILE). Lens numbers (fx, fy, centre) are the teacher's.
CAM_R_EE_TO_CAM = WRIST_CAM_R_EE_TO_CAM
CAM_T_EE_TO_CAM_M = WRIST_CAM_T_EE_TO_CAM_M
CAM_PLANE_Z_M = WRIST_CAM_TABLE_OBJ_Z_M
ACTIVE_ARM = "right"


def raycast_wrist_pixel_to_table(pose6, u_px, v_px, *, table_obj_z_m=None):
    """Same maths as the teacher's raycast_wrist_pixel_to_table, with the active arm's mount."""
    pose = np.asarray(pose6, dtype=float).reshape(-1)
    r_we = _euler_xyz_to_matrix(pose[3:6])
    cam_pos = pose[:3] + r_we @ CAM_T_EE_TO_CAM_M
    ray = r_we @ (CAM_R_EE_TO_CAM @ np.array([(float(u_px) - WRIST_CAM_U0) / WRIST_CAM_FX,
                                              (float(v_px) - WRIST_CAM_V0) / WRIST_CAM_FY, 1.0]))
    if ray[2] >= -0.10:
        return None
    z = CAM_PLANE_Z_M if table_obj_z_m is None else float(table_obj_z_m)
    lam = (z - float(cam_pos[2])) / float(ray[2])
    if lam <= 0.02:
        return None
    return cam_pos + lam * ray


def project_wrist_world_point(pose6, world_xyz):
    """Same maths as the teacher's project_wrist_world_point, with the active arm's mount."""
    pose = np.asarray(pose6, dtype=float).reshape(-1)
    r_we = _euler_xyz_to_matrix(pose[3:6])
    p_ee = r_we.T @ (np.asarray(world_xyz, dtype=float).reshape(3) - pose[:3])
    p_cam = CAM_R_EE_TO_CAM.T @ (p_ee - CAM_T_EE_TO_CAM_M)
    if p_cam[2] <= 0.02:
        return None
    return (float(WRIST_CAM_FX * (p_cam[0] / p_cam[2]) + WRIST_CAM_U0),
            float(WRIST_CAM_FY * (p_cam[1] / p_cam[2]) + WRIST_CAM_V0))

GRASP_U_PX, GRASP_V_PX = 327.0, 314.0      # piece centre when the demos START closing (median)
# Short-end (90 deg) grip only: where the piece sits AFTER the fingers have closed in the 2x4/1x2
# 90 deg demos (pushed exactly between the fingers): (322, 318), spread +-1 px left-right. The
# start-of-closing median above was ~5 px off-centre because the demos let the fingers push the
# piece over; on the robot (24 Nov) that left a 90 deg 2x4 ~4 mm toward one finger.
SHORT_END_GRASP_U_PX, SHORT_END_GRASP_V_PX = 322.0, 318.0
# Fine trim for the 90 deg grip, in mm. Positive = gripper ends further to the RIGHT as seen in the
# 24 Nov front photo (the side of the finger the piece used to sit against). User 25 Nov:
# "almost centred, move a tiny bit to the right" -> 2 mm. ~1.9 wrist pixels per mm at grip height.
SHORT_END_TRIM_MM = 2.0
PX_PER_MM_AT_GRIP = 1.9
LONG_SIDE_AXIS_DEG = -88.0                 # piece long axis in image, long-side grip
SHORT_END_AXIS_DEG = -4.0                  # piece long axis in image, short-end grip
SQUARE_FACE_DEG = -5.0                     # square face angle in image (mod 90)
LONG_SIDE_MAX_TURN_DEG = 60.0
SQUARE_MAX_ASPECT = 1.35                   # same split as the teacher's OBB code
DEMO_GRASP_Z_M = 0.180                     # hand height when the demos closed (0.177-0.185)
MAX_XY_CORRECTION_M = 0.060        # 26 Nov: 0.045 stopped a brick 48-52 mm off its cell centre; the wrist camera measures this well
# Where the hand was when the demos closed the gripper, per cell (median of 9-15 demos,
# spread ~12 mm), and the demos' mean grasp orientation for 0 deg / square pieces
# (rotation average of 60 demos, each within 5 deg median / 17 deg max of it). The code flies
# here before aiming, so the arm goes to the piece the operator asked for (24 Nov: with yellow
# and red on the grid, the model alone went for yellow when red was asked).
CELL_GRASP_XY = {"R1": (0.331, 0.239), "R2": (0.337, 0.176), "R3": (0.342, 0.144),
                 "R4": (0.295, 0.231), "R5": (0.291, 0.185), "R6": (0.296, 0.131),
                 "R7": (0.248, 0.234), "R8": (0.244, 0.188), "R9": (0.247, 0.141)}
HOVER_RPY = (-0.224, 1.419, 1.246)
# Where the 99 demos let go over the brown pad: median hand position (spread ~15 mm) and mean
# hand orientation. Used only when the model cannot take over the carry after a code grasp.
RELEASE_XY = (0.391, 0.265)
RELEASE_Z_M = 0.175          # demo median 0.171; 4 mm higher so the piece is set down, not pressed
RELEASE_RPY = (-0.671, 1.114, 0.682)
CARRY_Z_M = 0.240            # demos carried at about 0.227 (median of the highest point)                # bigger means the model is far off: stop instead
MAX_TURN_DEG = 100.0


def wrap_deg(a, period=180.0):
    """Wrap an angle to (-period/2, period/2]."""
    half = period / 2.0
    return (float(a) + half) % period - half


def camera_looks_down(pose6) -> bool:
    """The teacher's camera model only trusts the given orientation if the camera faces down."""
    r_we = _euler_xyz_to_matrix(np.asarray(pose6, dtype=float)[3:6])
    return float((r_we @ CAM_R_EE_TO_CAM)[2, 2]) < -0.50


def _image_axis_deg(pose6, p0, p1):
    a = project_wrist_world_point(pose6, p0)
    b = project_wrist_world_point(pose6, p1)
    if a is None or b is None:
        return None
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def _turn_for(pose6, p0, p1, target_deg, period):
    """Wrist turn (deg, about world z) that puts the piece axis at target_deg in the image."""
    limit = min(MAX_TURN_DEG, period / 2.0 + 10.0)
    cands = []
    for turn in np.arange(-limit, limit + 0.25, 0.5):
        pose = np.array(pose6, dtype=float)
        pose[5] += math.radians(turn)
        ang = _image_axis_deg(pose, p0, p1)
        if ang is not None:
            cands.append((abs(wrap_deg(ang - target_deg, period)), float(turn)))
    if not cands:
        return None, None
    best_err = min(c[0] for c in cands)
    # smallest wrist turn among the turns that line the piece up (within 1 deg of the best)
    err, turn = min((c for c in cands if c[0] <= best_err + 1.0), key=lambda c: abs(c[1]))
    return turn, err


def solve_aim(pose6, obb, force_square=None, short_end_trim_mm=SHORT_END_TRIM_MM, turn_override_deg=None):
    """From the hand pose and the wrist-image outline, return the aim correction.

    Returns dict with dx, dy (m, world), turn_deg (about world z), grip mode and details,
    or raises ValueError when the geometry cannot be trusted.
    turn_override_deg: work out dx, dy for this wrist turn instead of the ideal one (0 = keep the
    hand angle as it is; used by the VLA-led grasp when the model's own angle is close enough).
    turn_deg in the result is still the ideal turn.
    """
    pose6 = np.asarray(pose6, dtype=float).reshape(6)
    if not camera_looks_down(pose6):
        raise ValueError("wrist camera not facing down; calibration does not apply")
    cx, cy = float(obb["cx"]), float(obb["cy"])
    long_deg = float(obb["long_axis_deg"])
    half = 0.5 * float(obb["major_px"])
    du, dv = half * math.cos(math.radians(long_deg)), half * math.sin(math.radians(long_deg))
    centre = raycast_wrist_pixel_to_table(pose6, cx, cy)
    end0 = raycast_wrist_pixel_to_table(pose6, cx - du, cy - dv)
    end1 = raycast_wrist_pixel_to_table(pose6, cx + du, cy + dv)
    if centre is None or end0 is None or end1 is None:
        raise ValueError("wrist pixel ray does not hit the table")

    # force_square: keep the shape found in the first look, so a fingertip or shadow touching
    # the outline in a later look cannot switch a square to a long piece (seen offline, plate).
    square = (float(obb["aspect_ratio"]) < SQUARE_MAX_ASPECT) if force_square is None else bool(force_square)
    if square:
        turn, err = _turn_for(pose6, end0, end1, SQUARE_FACE_DEG, 90.0)
        mode = "square_flat_side"
    else:
        t_long, e_long = _turn_for(pose6, end0, end1, LONG_SIDE_AXIS_DEG, 180.0)
        t_short, e_short = _turn_for(pose6, end0, end1, SHORT_END_AXIS_DEG, 180.0)
        if t_long is not None and abs(t_long) <= LONG_SIDE_MAX_TURN_DEG:
            turn, err, mode = t_long, e_long, "long_sides"
        else:
            turn, err, mode = t_short, e_short, "short_ends"
    if turn is None or err > 3.0:
        raise ValueError("could not find a wrist turn that lines the piece up")

    # Where the hand must be (at grasp height, after the turn) so the piece centre sits
    # at the demos' grasp pixel: same construction as the teacher's solve_wrist_xy_correction.
    after = pose6.copy()
    after[5] += math.radians(turn if turn_override_deg is None else float(turn_override_deg))
    probe = np.r_[0.0, 0.0, DEMO_GRASP_Z_M, after[3:6]]
    u_t, v_t = ((SHORT_END_GRASP_U_PX - short_end_trim_mm * PX_PER_MM_AT_GRIP, SHORT_END_GRASP_V_PX)
                if mode == "short_ends" else (GRASP_U_PX, GRASP_V_PX))
    offset = raycast_wrist_pixel_to_table(probe, u_t, v_t)
    if offset is None:
        raise ValueError("grasp pixel ray does not hit the table")
    dx = float(centre[0] - offset[0] - pose6[0])
    dy = float(centre[1] - offset[1] - pose6[1])
    return {"dx": dx, "dy": dy, "turn_deg": turn, "mode": mode, "target_px": [u_t, v_t],
            "square": square, "piece_xy": [float(centre[0]), float(centre[1])],
            "long_axis_img_deg": long_deg, "aspect": float(obb["aspect_ratio"])}


# Wrist-camera piece finder. Not the teacher's detect_wrist_block_obb: that one takes the
# BIGGEST blob of the colour, and next to our grid there is a red "SP" logo label and a cork
# pad (hue ~16), so looking for red it found the logo in 17/84 teal and 6/78 yellow demo
# pictures (24 Nov). Here: red excludes the cork's hue, and the piece is the blob NEAREST the
# grasp pixel (pieces sat within ~100 px of it 1-2 s before every demo grasp; the logo is
# 160-230 px away in a corner).
WRIST_MIN_AREA_PX = 400          # smallest seen: teal 1x2 at hover ~530 px
WRIST_MAX_DIST_PX = 150
WRIST_WORK_BOX = (175, 120, 520, 430)   # teacher's workspace filter (cx0, cy0, cx1, cy1)


def wrist_mask(hsv, colour):
    import cv2
    c = parse_target_color(colour)
    if c == "red":      # red pieces: hue ~177, S >= 141. Cork pad: hue ~16 (left out)
        return cv2.bitwise_or(cv2.inRange(hsv, (0, 120, 60), (10, 255, 255)),
                              cv2.inRange(hsv, (165, 120, 60), (180, 255, 255)))
    if c == "yellow":   # teacher's range; yellow pieces hue ~20, S >= 200
        return cv2.inRange(hsv, (18, 130, 90), (34, 255, 255))
    if c == "blue":     # teal hue ~81 (teacher's cyan + blue, cyan from 70)
        return cv2.bitwise_or(cv2.inRange(hsv, (70, 60, 50), (105, 255, 255)),
                              cv2.inRange(hsv, (105, 60, 40), (135, 255, 255)))
    if c == "green":
        return cv2.inRange(hsv, (35, 60, 40), (82, 255, 255))
    raise ValueError(f"unknown colour {colour!r}")


# Red plate vs red 2x2, measured in the wrist camera AT GRIP HEIGHT (hand ~0.18 m, just before
# the fingers close). The taller 2x2 shows more of its sides, so its outline is bigger:
# outline length + width = 110-115 px for the 9 plate demos, 117-133 px for the 9 2x2 demos
# (one 2x2 demo at 117 is the closest). The head camera can only guess this pair (~82%).
RED_SIZE_SPLIT_PX = 116.5
RED_CLOSE_CALL_PX = 3.0


def red_square_kind(obb):
    """'plate' or '2x2' from a red outline seen at grip height, plus whether it is a close call."""
    size = float(obb["major_px"]) + float(obb["minor_px"])
    kind = "2x2" if size > RED_SIZE_SPLIT_PX else "plate"
    return kind, size, abs(size - RED_SIZE_SPLIT_PX) <= RED_CLOSE_CALL_PX


def detect_piece(wrist_image, target_color):
    """Outline (centre, axes, angle) of the target-colour piece nearest the grasp pixel, or None."""
    import cv2
    if isinstance(wrist_image, (bytes, bytearray, memoryview)):
        bgr = cv2.imdecode(np.frombuffer(wrist_image, dtype=np.uint8), cv2.IMREAD_COLOR)
    elif isinstance(wrist_image, str) or hasattr(wrist_image, "__fspath__"):
        bgr = cv2.imread(str(wrist_image), cv2.IMREAD_COLOR)
    else:
        bgr = np.asarray(wrist_image)
    if bgr is None or bgr.ndim != 3:
        return None
    mask = wrist_mask(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), target_color)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours[0] if len(contours) == 2 else contours[1]
    x0, y0, x1, y1 = WRIST_WORK_BOX
    best = None
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < WRIST_MIN_AREA_PX:
            continue
        (cx, cy), (w, h), angle = cv2.minAreaRect(c)
        if not (x0 <= cx <= x1 and y0 <= cy <= y1) or min(w, h) < 12.0:
            continue
        dist = math.hypot(cx - GRASP_U_PX, cy - GRASP_V_PX)
        if dist > WRIST_MAX_DIST_PX:
            continue
        if best is None or dist < best[0]:
            best = (dist, cx, cy, w, h, angle, area)
    if best is None:
        return None
    _, cx, cy, w, h, angle, area = best
    obb = _enrich_block_obb_geometry(cx, cy, w, h, angle, area, parse_target_color(target_color))
    obb["dist_to_grasp_px"] = round(best[0], 1)
    return obb


def detect_pieces_wide(wrist_image, target_color):
    """14 Dec (run 132540: the user shifted the brick; the wrist photo showed it 174 / 249 px from the grip point,
    beyond WRIST_MAX_DIST_PX and the work box, so it counted as "not seen"). Every blob of the colour anywhere in the
    picture, nearest the grip point first. Only for the one AIM FOLLOW; the caller keeps only bricks ON THE GRID
    (so the SP logo, the container and bricks already dropped are left out). detect_piece is unchanged."""
    import cv2
    bgr = np.asarray(wrist_image) if not isinstance(wrist_image, (bytes, bytearray, memoryview, str)) and not hasattr(
        wrist_image, "__fspath__") else None
    if bgr is None:
        bgr = (cv2.imread(str(wrist_image), cv2.IMREAD_COLOR) if isinstance(wrist_image, str) or hasattr(wrist_image, "__fspath__")
               else cv2.imdecode(np.frombuffer(wrist_image, dtype=np.uint8), cv2.IMREAD_COLOR))
    if bgr is None or bgr.ndim != 3:
        return []
    mask = wrist_mask(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), target_color)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours[0] if len(contours) == 2 else contours[1]
    found = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < WRIST_MIN_AREA_PX:
            continue
        (cx, cy), (w, h), angle = cv2.minAreaRect(c)
        if min(w, h) < 12.0:
            continue
        obb = _enrich_block_obb_geometry(cx, cy, w, h, angle, area, parse_target_color(target_color))
        obb["dist_to_grasp_px"] = round(math.hypot(cx - GRASP_U_PX, cy - GRASP_V_PX), 1)
        found.append(obb)
    return sorted(found, key=lambda o: o["dist_to_grasp_px"])


def on_grid(hand_xy, margin_m=0.04):
    """14 Dec: is this grasp position on this arm's grid (its cells' grasp spots, plus half a cell)?"""
    xs = [v[0] for v in CELL_GRASP_XY.values()]
    ys = [v[1] for v in CELL_GRASP_XY.values()]
    return min(xs) - margin_m <= hand_xy[0] <= max(xs) + margin_m and min(ys) - margin_m <= hand_xy[1] <= max(ys) + margin_m


# ---- finger-path check (27 Nov) ------------------------------------------------------------
# Pick 7 of run 124003: a red 2x2 was pressed against a yellow 2x4's long side, right where a finger comes
# down; the finger landed on the red brick's edge, the yellow was held crooked and slipped out on the lift.
# The head camera (~3 mm a pixel) cannot see a 3-5 mm gap, the wrist camera can. Not in the teacher's code
# (his cubes always sit in separate cells). Each finger sweeps the strip beyond the face it will press: from
# just past the face out to where the open finger stands (80 mm open = 40 mm from the centre, plus its
# thickness), as wide as the finger pad. Any OTHER brick in that strip is in the finger's way.
FINGER_REACH_MM = 46.0        # open finger's outer side, from the grip centre
FINGER_HALF_WIDTH_MM = 10.0   # half the finger pad width
FINGER_FACE_GAP_MM = 1.5      # the strip starts this far past the target's face
FINGER_BLOCK_MIN_MM2 = 30.0   # this much of another brick inside a strip = blocked
OTHER_BLOB_MIN_MM2 = 40.0     # smaller coloured specks (letters on the logo, cork bits) are ignored


def finger_path_blocked(wrist_image, obb, target_color, px_per_mm, closing_img_deg):
    """Is another brick in either finger's path? closing_img_deg = the direction the fingers close along in
    this picture. Returns {"blocked", "sides": {"-": mm2, "+": mm2}, "colours", "free_axis_mm2"} where
    free_axis_mm2 is the same measure for the closing axis turned 90 deg (squares can be gripped that way)."""
    import cv2
    if isinstance(wrist_image, (bytes, bytearray, memoryview)):
        bgr = cv2.imdecode(np.frombuffer(wrist_image, dtype=np.uint8), cv2.IMREAD_COLOR)
    else:
        bgr = np.asarray(wrist_image)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    cx, cy = float(obb["cx"]), float(obb["cy"])
    target_mask = wrist_mask(hsv, target_color)
    n, lab, st, _ = cv2.connectedComponentsWithStats(target_mask)
    own = np.zeros((h, w), np.uint8)
    k = lab[int(round(min(max(cy, 0), h - 1))), int(round(min(max(cx, 0), w - 1)))]
    if k > 0:
        own[lab == k] = 1
        own = cv2.dilate(own, np.ones((7, 7), np.uint8))
    min_px = OTHER_BLOB_MIN_MM2 * px_per_mm ** 2
    others = np.zeros((h, w), np.uint8)
    colour_of = np.zeros((h, w), np.int8)
    for ci, col in enumerate(("yellow", "red", "blue")):
        m = (wrist_mask(hsv, col) > 0).astype(np.uint8)
        m[own > 0] = 0
        nn, ll, ss, _ = cv2.connectedComponentsWithStats(m)
        for j in range(1, nn):
            if ss[j, 4] >= min_px:
                others[ll == j] = 1
                colour_of[ll == j] = ci + 1
    ys, xs = np.nonzero(others)
    long_deg = float(obb["long_axis_deg"])
    major, minor = float(obb["major_px"]), float(obb["minor_px"])

    def strips(axis_deg):
        a = math.radians(axis_deg)
        c = np.array([math.cos(a), math.sin(a)])
        p = np.array([-c[1], c[0]])
        rel = math.radians(axis_deg - long_deg)
        half_c = abs(math.cos(rel)) * major / 2 + abs(math.sin(rel)) * minor / 2     # target face along c
        if len(xs) == 0:
            return {"-": 0.0, "+": 0.0}, set()
        d = np.stack([xs - cx, ys - cy], 1)
        t, q = d @ c, d @ p
        out, cols = {}, set()
        for side, sgn in (("-", -1.0), ("+", 1.0)):
            inside = ((sgn * t) >= half_c + FINGER_FACE_GAP_MM * px_per_mm) & ((sgn * t) <= FINGER_REACH_MM * px_per_mm)                      & (np.abs(q) <= FINGER_HALF_WIDTH_MM * px_per_mm)
            out[side] = float(inside.sum()) / px_per_mm ** 2
            if out[side] >= FINGER_BLOCK_MIN_MM2:
                cols |= {("yellow", "red", "teal")[v - 1] for v in colour_of[ys[inside], xs[inside]]}
        return out, cols

    sides, cols = strips(closing_img_deg)
    turned, _ = strips(closing_img_deg + 90.0)
    blocked = max(sides.values()) >= FINGER_BLOCK_MIN_MM2
    return {"blocked": blocked, "sides": {k: round(v, 1) for k, v in sides.items()}, "colours": sorted(cols),
            "turned_free": max(turned.values()) < FINGER_BLOCK_MIN_MM2,
            "turned_sides": {k: round(v, 1) for k, v in turned.items()}}


# ---- left arm -----------------------------------------------------------------------------
# Everything below is measured from the 64 LEFT recordings the same way as the right numbers above.
# Camera: the TEACHER'S wrist calibration is used for the left hand too. Checked 25 Nov on the left
# recordings: predicting the grip from the picture 1 s before, his mount gives 5.0 mm median
# (9.7 mm 90th pct) on the left, as good as on the right (5.4 mm); a left mount solved from the
# recordings themselves gave 5.3 mm, so both hands carry the camera the same way.
LEFT_PROFILE = {
    "cam_R": WRIST_CAM_R_EE_TO_CAM.tolist(),
    "cam_T": WRIST_CAM_T_EE_TO_CAM_M.tolist(),
    "plane_z": WRIST_CAM_TABLE_OBJ_Z_M,
    "grasp_px": (321.0, 319.0),            # piece centre when the left demos start closing
    "short_end_px": (322.0, 322.0),        # 90 deg demos after the fingers closed (2x4 322,324; 1x2 322,320)
    "short_end_trim_mm": 0.0,              # right needed +2 mm on the robot; left not tuned yet (--trim-90-mm)
    "long_side_axis_deg": -89.0,           # long axis vertical in the left wrist image (0 deg demos)
    "short_end_axis_deg": 3.0,             # long axis ~horizontal (90 deg demos: 0 to 6 deg)
    "square_face_deg": 1.0,                # square faces (2x2 and plate demos)
    "grasp_z": 0.180,                      # left demo grasp height median (0.170-0.193)
    "cell_grasp_xy": {"L1": (0.359, -0.151), "L2": (0.362, -0.200), "L3": (0.369, -0.250),
                      "L4": (0.315, -0.154), "L5": (0.310, -0.201), "L6": (0.313, -0.250),
                      "L7": (0.263, -0.148), "L8": (0.267, -0.207), "L9": (0.267, -0.254),
                      # middle strip (27 Nov): median hand xy at the first closing frame, 20 left demos (task 14)
                      "M1": (0.365, -0.306), "M2": (0.318, -0.302), "M3": (0.264, -0.299)},
    "hover_rpy": (0.150, 1.429, -1.368),   # rotation average of the 0 deg / square left grasps
    "release_xy": (0.423, -0.277),         # left demos let go here over the pad (median)
    "release_z": 0.187,                    # demo median 0.183 + 4 mm, as on the right
    "release_rpy": (0.628, 1.218, -0.710),
}


# The right-arm numbers above, kept so set_arm("right") can switch back after the left arm.
RIGHT_PROFILE = {
    "cam_R": WRIST_CAM_R_EE_TO_CAM.tolist(), "cam_T": WRIST_CAM_T_EE_TO_CAM_M.tolist(),
    "plane_z": WRIST_CAM_TABLE_OBJ_Z_M, "grasp_px": (GRASP_U_PX, GRASP_V_PX),
    "short_end_px": (SHORT_END_GRASP_U_PX, SHORT_END_GRASP_V_PX), "short_end_trim_mm": SHORT_END_TRIM_MM,
    "long_side_axis_deg": LONG_SIDE_AXIS_DEG, "short_end_axis_deg": SHORT_END_AXIS_DEG,
    "square_face_deg": SQUARE_FACE_DEG, "grasp_z": DEMO_GRASP_Z_M, "cell_grasp_xy": dict(CELL_GRASP_XY),
    "hover_rpy": HOVER_RPY, "release_xy": RELEASE_XY, "release_z": RELEASE_Z_M, "release_rpy": RELEASE_RPY,
}


# 7 Dec (first right3 robot test: "the wrist is not centred"): the right numbers above are from when the demos STARTED
# closing, with the piece still off-centre. A squeezed piece is centred, so these are measured AFTER the fingers had
# closed, on the 90 right box takes (80 square / long-side ones): centre (322.5, 319-321), faces at 0 deg. The old
# target sat 4.5 px (~2.4 mm) to one side and 5 deg turned. The left numbers were already
# right (321, 319 against 322, 321). Along the fingers the old 314 stays: checked through solve_aim on the same takes,
# error across the fingers 2.5 -> 0.5 mm (left arm: 0.9), along them unchanged.
# Short-end (90 deg) grips: squeezed pieces sat at u 322.8 (10 takes, spread 1 px), but the 25 Nov trim of 2 mm aims at
# 318, and on the robot (7 Dec, yellow 2x4 R8 90) the piece sat at 317, against the left finger: no trim in box mode.
# Hover angle (7 Dec, "the hand goes down at an angle"): the cork-pad HOVER_RPY twists the fingers 6 deg off the grid
# and leans 8.7 deg. Rotation average of the 37 straight / 0 deg right box takes: 0.7 deg off the grid, lean 6.6 deg
# (left arm's setting: 8.1). Not fully upright on purpose: the model has only seen the hand leaning like this.
RIGHT_BOX_CENTRE = {"hover_rpy": (-0.248, 1.456, 1.314), "short_end_axis_deg": -1.4,
                    "grasp_px": (322.5, 314.0), "square_face_deg": 0.0, "long_side_axis_deg": -90.0,
                    "short_end_px": (322.8, 318.0), "short_end_trim_mm": 0.0}


def use_right_box_centre():
    """Right arm, box mode: aim at the measured centre. set_arm("right") puts the cork-pad numbers back."""
    global GRASP_U_PX, GRASP_V_PX, SQUARE_FACE_DEG, LONG_SIDE_AXIS_DEG
    global SHORT_END_GRASP_U_PX, SHORT_END_GRASP_V_PX, SHORT_END_TRIM_MM, SHORT_END_AXIS_DEG, HOVER_RPY
    HOVER_RPY = tuple(RIGHT_BOX_CENTRE["hover_rpy"])
    SHORT_END_AXIS_DEG = float(RIGHT_BOX_CENTRE["short_end_axis_deg"])
    SHORT_END_GRASP_U_PX, SHORT_END_GRASP_V_PX = RIGHT_BOX_CENTRE["short_end_px"]
    SHORT_END_TRIM_MM = float(RIGHT_BOX_CENTRE["short_end_trim_mm"])
    GRASP_U_PX, GRASP_V_PX = RIGHT_BOX_CENTRE["grasp_px"]
    SQUARE_FACE_DEG = float(RIGHT_BOX_CENTRE["square_face_deg"])
    LONG_SIDE_AXIS_DEG = float(RIGHT_BOX_CENTRE["long_side_axis_deg"])


def set_arm(arm):
    """Switch every arm-specific number (camera mount, targets, cells, release) to `arm`.
    Works in both directions, so one process (the dashboard bridge) can alternate arms."""
    global CAM_R_EE_TO_CAM, CAM_T_EE_TO_CAM_M, CAM_PLANE_Z_M, ACTIVE_ARM
    global GRASP_U_PX, GRASP_V_PX, SHORT_END_GRASP_U_PX, SHORT_END_GRASP_V_PX, SHORT_END_TRIM_MM
    global LONG_SIDE_AXIS_DEG, SHORT_END_AXIS_DEG, SQUARE_FACE_DEG, DEMO_GRASP_Z_M
    global CELL_GRASP_XY, HOVER_RPY, RELEASE_XY, RELEASE_Z_M, RELEASE_RPY
    if arm == "right":
        P = RIGHT_PROFILE
    elif arm == "left" and LEFT_PROFILE is not None:
        P = LEFT_PROFILE
    else:
        raise ValueError(f"no aiming profile for arm {arm!r}")
    CAM_R_EE_TO_CAM = np.asarray(P["cam_R"], dtype=float)
    CAM_T_EE_TO_CAM_M = np.asarray(P["cam_T"], dtype=float)
    CAM_PLANE_Z_M = float(P["plane_z"])
    GRASP_U_PX, GRASP_V_PX = P["grasp_px"]
    SHORT_END_GRASP_U_PX, SHORT_END_GRASP_V_PX = P["short_end_px"]
    SHORT_END_TRIM_MM = float(P["short_end_trim_mm"])
    LONG_SIDE_AXIS_DEG = float(P["long_side_axis_deg"])
    SHORT_END_AXIS_DEG = float(P["short_end_axis_deg"])
    SQUARE_FACE_DEG = float(P["square_face_deg"])
    DEMO_GRASP_Z_M = float(P["grasp_z"])
    CELL_GRASP_XY = dict(P["cell_grasp_xy"])
    HOVER_RPY = tuple(P["hover_rpy"])
    RELEASE_XY = tuple(P["release_xy"])
    RELEASE_Z_M = float(P["release_z"])
    RELEASE_RPY = tuple(P["release_rpy"])
    ACTIVE_ARM = arm
