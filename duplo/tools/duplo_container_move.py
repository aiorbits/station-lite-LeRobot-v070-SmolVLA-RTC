r"""Move the red 3-box container with BOTH arms (9 Dec 2026). Code, not a model: one container path, two hands on it.

    python src/duplo_container_move.py --to mark          (robot, from ~/smolvla; the dashboard must be stopped first)
    python src/duplo_container_move.py --to mark --check  (look + plan + check every point; no carry)
    python src/duplo_container_move.py --remember-mark    (container put exactly on the marking by hand: save it)
    --no-smooth   the first version (9 pieces from standstill); default since 9 Dec pm: 6 flowing pieces, slow landing
    every real run writes ~/smolvla/logs/box_move/box_move_<time>_to_<goal>.json (both hands every 50 ms)

Part 1 of the container move (see docs: "Container Move"): the TWO-HAND CARRY. Both hands grip the outer end walls
(left hand the left end, right hand the right end), lift ~4.5 cm, carry, set down, open, go straight up, go Home.
  --to mark     from wherever the head camera sees it now, back onto its mark (Container button)
  --to handoff  from the mark to the spot the left hand takes over (19 cm left, 11 cm closer, turned 24 deg), from
                where part 2 (left hand alone, NOT BUILT yet) turns it to the parking spot (Cork pad button)

How the numbers were found (7 recorded takes + 1 tryout, 9 Dec, task_container_to_mark_left):
  * where each hand grips, in the container's own frame: fitted from the head-camera outline at the moment both
    hands closed. Across the walls (the direction the fingers close) every take is within 12 mm of HALF_LEN_M;
    the open fingers (80 mm) leave ~30 mm a side around the wall.
  * head camera -> robot: the same fit (CAM_*); the arm bases are 0.635 m apart (the robot's URDF).
  * fingertip height and hand tilt: the takes' medians (TIP_Z_M, GRIP_PITCH).
The hands never move relative to each other while holding (tryout 110707: the hands squeezed 4-5 cm together and the
boxes bent), and they leave the walls straight UP before going anywhere (tryout 110611 dragged it 7 cm).

Every point of the whole move is checked with the teacher's check (check_right_targets: exact IK, joint limits,
joint steps) for BOTH arms BEFORE the first one is sent. Anything not possible = nothing moves.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import duplo_client as dc          # noqa: E402  (send_chunk / slerp / the teacher's check, as the brick picks use them)
import duplo_container             # noqa: E402

# ---- head camera -> world (world = midway between the two arm bases, x to the wall, y to the robot's left) --------
CAM_SCALE = 0.9785                 # fitted; MM_PER_PX (3.0) is a round number
CAM_PHI = math.radians(-2.92)      # camera turn against the arms
MARK_XY_M = (0.5087, 0.0009)       # container centre on its mark (camera dx = dy = 0)
BASE_Y_M = {"left": 0.3175, "right": -0.3175}  # each arm's base in the world (URDF left/right_arm_mount_joint)

# ---- the grip (in the container's frame: x along the short side towards the wall, y along the long side) -----------
HALF_LEN_M = 0.1881                # middle of the container -> where the fingertips close (on the outer end walls)
TIP_FROM_WRIST_M = 0.173           # wrist (the pose the arm reports) -> fingertips, along the hand
TIP_Z_M = {"left": 0.055, "right": 0.070}   # fingertip height when closed on the wall (takes' median, each arm's frame)
# 9 Dec robot run (video 12:13): pinched at the fingertips the container swung like a hinge, the side nearest the
# robot hanging a few cm low; it then met the table with that edge ~1.5 cm early (log: the left shoulder's load eased
# 1.5 cm above the set-down) and slapped flat = "lands hard". So the grip moves towards the robot (under the weight)
# and lower on the wall (more finger on it). --along-mm 0 --deeper-mm 0 = the first robot run.
GRIP_ALONG_M = 0.0                 # + = towards the wall, - = towards the robot (container frame x); 0 = middle of the end wall (9 Dec 13:45: -15 mm hung slanted; --along-mm -15 goes back)
GRIP_DEEPER_M = 0.010              # fingertips this much lower than the operator's
GRIP_PITCH = math.radians(60.0)    # hand tilt (takes: left 54-68, right 52-62)
GRIP_OPEN_M, GRIP_SHUT_M = 0.080, 0.0
# 9 Dec 14:40 (user: "it closes, touches the box and hits it"): the hand is never exactly over the wall (camera, ~1 cm),
# so the nearer finger meets the wall first and shoves the container until the other arrives. Two stages: quick to just
# outside the wall, then a slow squeeze (the shove becomes a gentle slide). --one-stage-close = before.
TWO_STAGE_CLOSE = True
GRIP_NEAR_M = 0.030                # fingers this far apart after the quick part (wall + fingers held ~8 mm)
NEAR_S, SQUEEZE_S = 0.6, 1.8
# tried in this order until both arms can do the WHOLE move: (hand turn vs the wall, pitch, along the wall)
GRIP_VARIANTS = [(dy, p, a) for a in (0.0, -0.02, 0.02) for p in (0.0, -6.0, 6.0) for dy in (0.0, 10.0, -10.0, 20.0, -20.0)]

ABOVE_M = 0.100                    # hands this far above the grip before going down / after letting go
LIFT_M = 0.045                     # carry height (takes: wrists rose 4-5 cm)
SET_DOWN_M = 0.003                 # let go this little above where it was gripped
CARRY_SPEED_MPS = 0.05             # container speed while carried
CARRY_TURN_DPS = 15.0
MAX_TRACK_ERR_M = 0.015
FIX_MM, FIX_DEG = 8.0, 2.5         # after a move: further off than this (head camera) = grip again and correct            # a hand further than this from where it was sent = stop

GOALS = {                          # (cm left of the mark, cm closer to the robot, turn deg anticlockwise from above)
    "mark": (0.0, 0.0, 0.0),
    "handoff": (19.0, 11.0, 24.0),  # take 113334 (away): where both hands let go and the left hand took over
}


def look_to_pose(look: dict) -> tuple[float, float, float]:
    """judge()'s dx/dy/turn -> container centre (world m) and heading (rad, 0 = straight along the wall)."""
    c = np.array([-look["dy_mm"], -look["dx_mm"]]) / 1000.0     # robot axes: +x to the wall, +y to the left
    return _cam_to_world(c, -math.radians(look["turn_deg"]))


# 9 Dec (user: "it's a bit off ... slanted to the marking", "memorise the exact position"): --remember-mark saves the
# head camera's view of the container put EXACTLY on the marking by hand; "--to mark" then aims there (u, v and turn)
# instead of duplo_container.HOME_*. No file = HOME_* as before. Delete the file = back to before.
MARK_FILE = Path.home() / "smolvla" / "container_mark.json"


def remembered_mark() -> dict | None:
    import json
    try:
        return json.loads(MARK_FILE.read_text())
    except (OSError, ValueError):
        return None


def mark_as_look(m: dict) -> dict:
    """The remembered view, in judge()'s terms (dx/dy/turn against HOME_*)."""
    return {"dx_mm": (m["u"] - duplo_container.HOME_U) * duplo_container.MM_PER_PX,
            "dy_mm": (m["v"] - duplo_container.HOME_V) * duplo_container.MM_PER_PX,
            "turn_deg": (m["turn"] - duplo_container.HOME_TURN_DEG + 90.0) % 180.0 - 90.0}


def goal_pose(name: str) -> tuple[float, float, float]:
    if name == "mark" and remembered_mark() is not None:
        return look_to_pose(mark_as_look(remembered_mark()))
    left_cm, closer_cm, turn = GOALS[name]
    return _cam_to_world(np.array([-closer_cm, left_cm]) / 100.0, math.radians(turn))


# 9 Dec 14:40 (logs: hands within 4 mm of where sent, yet the camera sees the box at the handoff ~2 cm / 3 deg from
# where they put it; the first placement is off by that): --calibrate lets the robot put the container at a few spots
# and the camera look each time (the robot is the ruler), then fits the camera -> world map again and saves it here.
# No file, or --no-cam-fit = CAM_SCALE / CAM_PHI / MARK_XY_M as before. Delete the file = back to before.
CAM_FIT_FILE = Path.home() / "smolvla" / "container_camera_fit.json"
USE_CAM_FIT = True
CAL_FRACTIONS = (0.0, 0.35, 0.7, 1.0)  # spots: this part of the way from the mark to the handoff (0 = the mark)
CAL_MAX_RMS_MM, CAL_MAX_DEG = 8.0, 2.5  # a fit worse than this is not saved (a slip or a bad look)
CAL_MAX_SPOT_MM = 12.0                  # ... nor if one spot is this far off the fit


def camera_fit() -> dict | None:
    import json
    if not USE_CAM_FIT:
        return None
    try:
        return json.loads(CAM_FIT_FILE.read_text())
    except (OSError, ValueError):
        return None


def fit_camera(pairs) -> dict:
    """pairs: [{"c": camera (2,), "t": camera turn rad, "world": (x, y, heading) where the robot put it}].
    Least squares: world xy = s R(phi) c + T, heading = phi + t + turn_off (turns modulo 180 deg)."""
    rows, rhs = [], []
    for p in pairs:
        cx, cy = p["c"]
        rows += [[cx, -cy, 1.0, 0.0], [cy, cx, 0.0, 1.0]]
        rhs += [p["world"][0], p["world"][1]]
    a, b, tx, ty = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    phi = math.atan2(b, a)
    wrap = lambda r: (r + math.pi / 2) % math.pi - math.pi / 2
    d = [wrap(p["world"][2] - phi - p["t"]) for p in pairs]
    turn_off = math.atan2(np.mean(np.sin(2 * np.array(d))), np.mean(np.cos(2 * np.array(d)))) / 2
    fit = {"A": [[float(a), float(-b)], [float(b), float(a)]], "T": [float(tx), float(ty)], "turn_off": float(turn_off)}
    err_mm = [1000 * float(np.linalg.norm(np.array(fit["A"]) @ np.asarray(p["c"]) + fit["T"] - np.asarray(p["world"][:2])))
              for p in pairs]
    err_deg = [math.degrees(abs(wrap(x - turn_off))) for x in d]
    fit.update(rms_mm=float(np.sqrt(np.mean(np.square(err_mm)))), max_deg=float(max(err_deg)),
               scale=float(math.hypot(a, b)), phi_deg=math.degrees(phi), err_mm=err_mm, err_deg=err_deg)
    return fit


def _cam_to_world(c, t):
    fit = camera_fit()
    if fit is not None:
        A = np.asarray(fit["A"], dtype=float)
        xy = A @ np.asarray(c, dtype=float) + np.asarray(fit["T"], dtype=float)
        return float(xy[0]), float(xy[1]), math.atan2(A[1, 0], A[0, 0]) + t + fit["turn_off"]
    rot = np.array([[math.cos(CAM_PHI), -math.sin(CAM_PHI)], [math.sin(CAM_PHI), math.cos(CAM_PHI)]])
    xy = CAM_SCALE * rot @ c + np.asarray(MARK_XY_M)
    return float(xy[0]), float(xy[1]), CAM_PHI + t


def hand_pose(arm: str, box, up_m: float, variant) -> np.ndarray:
    """Wrist pose (arm's own frame: x, y, z, roll, pitch, yaw) that puts this hand's fingertips on its end wall."""
    x, y, heading = box
    turn_deg, pitch_deg, along = variant
    side = 1.0 if arm == "left" else -1.0
    h = np.array([[math.cos(heading), -math.sin(heading)], [math.sin(heading), math.cos(heading)]])
    tip = np.r_[np.array([x, y]) + h @ np.array([along + GRIP_ALONG_M, side * HALF_LEN_M]),
                TIP_Z_M[arm] - GRIP_DEEPER_M + up_m]
    rpy = np.array([0.0, GRIP_PITCH + math.radians(pitch_deg), heading + side * math.radians(turn_deg)])
    wrist = tip - dc._rot(rpy) @ np.array([TIP_FROM_WRIST_M, 0.0, 0.0])
    return np.r_[wrist - np.array([0.0, BASE_Y_M[arm], 0.0]), rpy]


# ---- the move: a list of steps; each step = both hands' poses over time ---------------------------------------------
def _cos(n):
    return 0.5 - 0.5 * np.cos(np.pi * np.linspace(1.0 / n, 1.0, n))


def _straight(p0, p1, g0, g1, n):
    w = _cos(n)
    out = np.empty((n, 7))
    out[:, :3] = p0[:3] + w[:, None] * (p1[:3] - p0[:3])
    out[:, 3:6] = dc.slerp_euler(p0[3:6], p1[3:6], w)
    out[:, 6] = g0 + w * (g1 - g0)
    return out


def plan_steps(start, goal, ready: dict, variant, slow: float = 1.0) -> list:
    """[(label, duration_s, {arm: (n, 7) poses+gripper})]. ready = each hand's pose before and after (start of the
    move, after the unfold from Home)."""
    steps = []

    def add(label, secs, per_arm):
        steps.append((label, secs, per_arm))

    def n_of(secs):
        return max(8, int(round(secs * dc.RATE_HZ)))

    def hands(box, up):
        return {a: hand_pose(a, box, up, variant) for a in ("left", "right")}

    over = hands(start, ABOVE_M)
    far = max(float(np.linalg.norm(over[a][:3] - ready[a][:3])) for a in over)
    secs = max(2.5, far / 0.10) * slow
    add("over the end walls", secs, {a: _straight(ready[a], over[a], GRIP_OPEN_M, GRIP_OPEN_M, n_of(secs)) for a in over})
    low = hands(start, 0.0)
    secs = 2.0 * slow
    add("down beside the walls", secs, {a: _straight(over[a], low[a], GRIP_OPEN_M, GRIP_OPEN_M, n_of(secs)) for a in low})
    secs = 1.2 * slow
    add("close", secs, {a: _straight(low[a], low[a], GRIP_OPEN_M, GRIP_SHUT_M, n_of(secs)) for a in low})
    up = hands(start, LIFT_M)
    secs = 1.5 * slow
    add("lift", secs, {a: _straight(low[a], up[a], GRIP_SHUT_M, GRIP_SHUT_M, n_of(secs)) for a in up})
    # carry: the CONTAINER goes in a straight smooth line; both hands follow it (fixed gap between them)
    dist = math.hypot(goal[0] - start[0], goal[1] - start[1])
    turn = math.degrees(abs(goal[2] - start[2]))
    secs = max(3.0, dist / CARRY_SPEED_MPS, turn / CARRY_TURN_DPS) * slow
    n = n_of(secs)
    carry = {a: np.empty((n, 7)) for a in ("left", "right")}
    prev = {a: up[a][3:6] for a in carry}
    for i, w in enumerate(_cos(n)):
        box = tuple(s + w * (g - s) for s, g in zip(start, goal))
        for a in carry:
            p = hand_pose(a, box, LIFT_M, variant)
            p[3:6] = dc._rpy(dc._rot(p[3:6]), prev[a])          # no 2*pi jumps
            prev[a] = p[3:6]
            carry[a][i] = np.r_[p, GRIP_SHUT_M]
    add("carry", secs, carry)
    there = {a: carry[a][-1, :6] for a in carry}
    down = hands(goal, SET_DOWN_M)
    secs = 1.5 * slow
    add("set down", secs, {a: _straight(there[a], down[a], GRIP_SHUT_M, GRIP_SHUT_M, n_of(secs)) for a in down})
    secs = 1.0 * slow
    add("open", secs, {a: _straight(down[a], down[a], GRIP_SHUT_M, GRIP_OPEN_M, n_of(secs)) for a in down})
    clear = hands(goal, ABOVE_M)
    secs = 1.5 * slow
    add("straight up", secs, {a: _straight(down[a], clear[a], GRIP_OPEN_M, GRIP_OPEN_M, n_of(secs)) for a in clear})
    far = max(float(np.linalg.norm(clear[a][:3] - ready[a][:3])) for a in clear)
    secs = max(2.5, far / 0.10) * slow
    add("back to the start pose", secs,
        {a: _straight(clear[a], ready[a], GRIP_OPEN_M, GRIP_OPEN_M, n_of(secs)) for a in clear})
    return steps


# ---- 9 Dec (user: "make it smoother", "it lands hard"): SMOOTH plan, the default; --no-smooth = plan_steps above -----
# Before: 9 pieces, each starting and ending at standstill, + 0.3 s wait = stop-start. And the set-down came down the
# whole 4.2 cm in one piece, so a container that slid a little in the fingers met the table while still moving.
# Now 6 pieces: corners are rounded so the hands flow from one leg into the next (only where the hands do something:
# close / open, they stop); the container lands from LAND_FROM_M at a slow, steady pace.
ROUND_M = 0.025                    # corners of the path are rounded off over about this distance
TURN_AS_M = 0.15                   # 1 rad of container turn counts as this much travel (for timing)
LAND_FROM_M = 0.020                # the glide ends this far above the set-down height; the last bit is slow
LAND_S = 2.0                       # ... and takes this long (peak ~1.6 cm/s at 1x)
SETTLE_S = 0.2                     # after each piece, before the hands are checked (was 0.3)


def _glide(knots, n, round_m=ROUND_M):
    """knots: (k, d) points (path through them, straight legs). -> (n, d) points along it, corners rounded, smooth
    start and stop (no stop at the corners), plus the leg progress u (0..k-1) of each point."""
    knots = np.asarray(knots, dtype=float)
    seg = np.linalg.norm(np.diff(knots, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    total = max(float(cum[-1]), 1e-9)
    s = np.linspace(0.0, total, 2001)
    u = np.interp(s, cum, np.arange(len(knots), dtype=float))
    dense = np.array([np.interp(u, np.arange(len(knots)), knots[:, j]) for j in range(knots.shape[1])]).T
    half = int(round(round_m / total * 2000))
    if half > 0:                                       # moving average = rounded corners; ends padded, so they stay put
        pad = np.vstack([np.repeat(dense[:1], half, 0), dense, np.repeat(dense[-1:], half, 0)])
        ker = np.ones(2 * half + 1) / (2 * half + 1)
        dense = np.array([np.convolve(pad[:, j], ker, mode="valid") for j in range(dense.shape[1])]).T
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    w = _cos(n) * arc[-1]
    out = np.array([np.interp(w, arc, dense[:, j]) for j in range(dense.shape[1])]).T
    return out, np.interp(w, arc, u)


def _hand_glide(poses, grip, n):
    """One hand through 6D poses (wrists), positions rounded at the corners, the hand turning leg by leg."""
    xyz, u = _glide([p[:3] for p in poses], n)
    out = np.empty((n, 7))
    out[:, :3] = xyz
    prev = np.asarray(poses[0][3:6], dtype=float)
    for i, ui in enumerate(u):
        k = min(int(ui), len(poses) - 2)
        r = dc.slerp_euler(poses[k][3:6], poses[k + 1][3:6], [ui - k])[0]
        prev = dc._rpy(dc._rot(r), prev)
        out[i, 3:6] = prev
    out[:, 6] = grip
    return out


def _box_glide(boxes, n, variant):
    """The container through (x, y, height, heading) points; both hands follow it (their gap never changes)."""
    pts = np.asarray(boxes, dtype=float).copy()
    pts[:, 3] *= TURN_AS_M
    path, _ = _glide(pts, n)
    path[:, 3] /= TURN_AS_M
    out = {a: np.empty((n, 7)) for a in ("left", "right")}
    prev = {a: None for a in out}
    for i, (x, y, z, h) in enumerate(path):
        for a in out:
            p = hand_pose(a, (x, y, h), z, variant)
            if prev[a] is not None:
                p[3:6] = dc._rpy(dc._rot(p[3:6]), prev[a])
            prev[a] = p[3:6]
            out[a][i] = np.r_[p, GRIP_SHUT_M]
    return out


def _path_len(pts):
    return float(np.sum(np.linalg.norm(np.diff(np.asarray(pts, dtype=float), axis=0), axis=1)))


def plan_steps_smooth(start, goal, ready: dict, variant, slow: float = 1.0) -> list:
    """Same move as plan_steps, as 6 pieces: approach (over the walls and down, one flow), close, lift + carry + most
    of the way down (one flow), slow landing, open, straight up and back (one flow)."""
    def n_of(secs):
        return max(8, int(round(secs * dc.RATE_HZ)))

    def hands(box, up):
        return {a: hand_pose(a, box, up, variant) for a in ("left", "right")}

    steps = []
    over, low = hands(start, ABOVE_M), hands(start, 0.0)
    secs = max(3.0, max(_path_len([ready[a][:3], over[a][:3], low[a][:3]]) for a in over) / 0.08) * slow
    steps.append(("over the end walls and down", secs,
                  {a: _hand_glide([ready[a], over[a], low[a]], GRIP_OPEN_M, n_of(secs)) for a in over}))
    if TWO_STAGE_CLOSE:
        secs = NEAR_S * slow
        steps.append(("close", secs, {a: _straight(low[a], low[a], GRIP_OPEN_M, GRIP_NEAR_M, n_of(secs)) for a in low}))
        secs = SQUEEZE_S * slow
        steps.append(("squeeze (slow)", secs, {a: _straight(low[a], low[a], GRIP_NEAR_M, GRIP_SHUT_M, n_of(secs))
                                               for a in low}))
    else:
        secs = 1.2 * slow
        steps.append(("close", secs, {a: _straight(low[a], low[a], GRIP_OPEN_M, GRIP_SHUT_M, n_of(secs)) for a in low}))
    boxes = [(start[0], start[1], 0.0, start[2]), (start[0], start[1], LIFT_M, start[2]),
             (goal[0], goal[1], LIFT_M, goal[2]), (goal[0], goal[1], SET_DOWN_M + LAND_FROM_M, goal[2])]
    pts = np.asarray(boxes)
    pts[:, 3] *= TURN_AS_M
    secs = max(3.5, _path_len(pts) / CARRY_SPEED_MPS) * slow
    carry = _box_glide(boxes, n_of(secs), variant)
    steps.append(("lift, carry, most of the way down", secs, carry))
    above, down = {a: carry[a][-1, :6] for a in carry}, hands(goal, SET_DOWN_M)
    secs = LAND_S * slow
    steps.append(("land (slow)", secs, {a: _straight(above[a], down[a], GRIP_SHUT_M, GRIP_SHUT_M, n_of(secs))
                                        for a in down}))
    secs = 1.0 * slow
    steps.append(("open", secs, {a: _straight(down[a], down[a], GRIP_SHUT_M, GRIP_OPEN_M, n_of(secs)) for a in down}))
    clear = hands(goal, ABOVE_M)
    secs = max(3.0, max(_path_len([down[a][:3], clear[a][:3], ready[a][:3]]) for a in clear) / 0.10) * slow
    steps.append(("straight up and back", secs,
                  {a: _hand_glide([down[a], clear[a], ready[a]], GRIP_OPEN_M, n_of(secs)) for a in clear}))
    return steps


class _Seeded:
    """Stands in for an arm during the preflight: the teacher's check starts from these joints, not the arm's now."""

    def __init__(self, arm, q):
        self.arm, self.q = arm, list(q)

    def get_joint_positions(self):
        return self.q

    def solve_ik_euler(self, pos, euler, seed):
        return self.arm.solve_ik_euler(pos, euler, seed)

    def get_ee_pose_euler(self):
        return self.arm.get_ee_pose_euler()


def preflight(robot, steps, margin=0.02, soft_clip=0.02) -> list:
    """Joint waypoints for every step and both arms, or ValueError. Nothing is sent here."""
    import io
    import contextlib
    seeds = {a: getattr(robot, f"{a}_arm").get_joint_positions() for a in ("left", "right")}
    out = []
    for label, secs, per_arm in steps:
        sent = {}
        for a, acts in per_arm.items():
            log = io.StringIO()
            try:
                with contextlib.redirect_stdout(log):
                    wps, grips = dc.check_right_targets(_Seeded(getattr(robot, f"{a}_arm"), seeds[a]), acts, margin,
                                                        dc.solve_with_retreat, dc.JOINT_LOW, dc.JOINT_UP,
                                                        dc.GRIPPER_MAX_M, max_soft_clip_rad=soft_clip)
            except ValueError as exc:
                raise ValueError(f"{label}, {a} arm: {exc}") from None
            sent[a] = (wps, grips)
            seeds[a] = wps[-1]
        out.append((label, secs, per_arm, sent))
    return out


def find_plan(robot, start, goal, slow=1.0, smooth=True):
    """Ready poses -> the first grip variant the whole move passes with. (plan, variant) or (None, why)."""
    ready = {a: dc._pose_now(getattr(robot, f"{a}_arm")) for a in ("left", "right")}
    why = "no grip variant"
    for v in GRIP_VARIANTS:
        steps = (plan_steps_smooth if smooth else plan_steps)(start, goal, ready, v, slow)
        try:
            return preflight(robot, steps), v
        except ValueError as exc:
            if why == "no grip variant":
                why = str(exc)
    return None, why


def _sample(robot, label, rec):
    """One row of the log: both hands' measured pose, gripper width and joint torques (if the SDK gives them)."""
    row = {"t": round(time.monotonic(), 3), "step": label}
    for a in ("left", "right"):
        arm = getattr(robot, f"{a}_arm")
        row[a] = {"pose": [round(float(v), 5) for v in dc._pose_now(arm)],
                  "grip": round(float(arm.get_gripper_distance()), 5)}
        if hasattr(arm, "get_joint_torques"):
            try:
                row[a]["torque"] = [round(float(v), 3) for v in np.asarray(arm.get_joint_torques()).reshape(-1)]
            except Exception:
                pass
    rec.append(row)


def _wait_logging(robot, secs, label, rec, every=0.05):
    end = time.monotonic() + secs
    while True:
        if rec is not None:
            _sample(robot, label, rec)
        left = end - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(every, left))


EASE_IN = True                     # 9 Dec: ease from where the joints ARE onto each piece's first point (was: a jump)
EASE_MIN_RAD = 0.004               # smaller gaps are left alone
EASE_RAD_S = 0.25                  # ease pace (joint rad/s); at least EASE_MIN_S
EASE_MIN_S = 0.6


def ease_in(robot, sent, log=print) -> float:
    """Both arms: smooth joint move from the measured joints to the first waypoint of the next piece, if they differ.
    Without it the controller closes that gap in one tick (the 'jerk' on go: ~1 cm at 0.1 m/s). Returns secs moved."""
    gaps, qs = {}, {}
    for a in ("left", "right"):
        q = np.asarray(getattr(robot, f"{a}_arm").get_joint_positions(), dtype=float).reshape(-1)
        qs[a] = q
        gaps[a] = float(np.max(np.abs(np.asarray(sent[a][0][0], dtype=float) - q)))
    if max(gaps.values()) < EASE_MIN_RAD:
        return 0.0
    secs = max(EASE_MIN_S, max(gaps.values()) / EASE_RAD_S)
    n = max(10, int(secs * dc.RATE_HZ))
    log(f"[BOX MOVE] ease in ({secs:.1f} s, gap L {gaps['left']:.3f} R {gaps['right']:.3f} rad)")
    for a in ("left", "right"):
        wps, grips = sent[a]
        q1 = np.asarray(wps[0], dtype=float)
        ramp = [(qs[a] + w * (q1 - qs[a])).tolist() for w in _cos(n)]
        getattr(robot, f"{a}_arm").update_joint_waypoint_chunk_with_gripper(ramp, [grips[0]] * n, time_sec=secs,
                                                                           switch_delay_sec=0.05)
    time.sleep(secs + 0.1)
    return secs


def wait_still(robot, max_s=3.0, tol_rad=0.002, every=0.1) -> float:
    """Wait until both arms' joints stop moving (the unfold lags behind its command). Returns secs waited."""
    t0 = time.monotonic()
    prev = None
    while time.monotonic() - t0 < max_s:
        q = np.r_[[np.asarray(getattr(robot, f"{a}_arm").get_joint_positions(), dtype=float).reshape(-1)
                   for a in ("left", "right")]].ravel()
        if prev is not None and np.max(np.abs(q - prev)) < tol_rad:
            break
        prev = q
        time.sleep(every)
    return time.monotonic() - t0


def run(robot, plan, log=print, rec=None) -> None:
    """Send the checked plan, step by step, both arms together. Raises RuntimeError if a hand is not where it was sent
    (the caller leaves the arms where they are and asks a person). rec: list -> measured rows every 50 ms (the log)."""
    for label, secs, per_arm, sent in plan:
        log(f"[BOX MOVE] {label} ({secs:.1f} s)")
        if dc.PAUSE_WAIT is not None:
            dc.PAUSE_WAIT()
        if EASE_IN:
            eased = ease_in(robot, sent, log)
            if rec is not None and eased:
                rec.append({"t": round(time.monotonic(), 3), "step": label, "eased_s": round(eased, 2)})
        for a in ("left", "right"):                       # the SDK call returns at once: both arms move together
            wps, grips = sent[a]
            getattr(robot, f"{a}_arm").update_joint_waypoint_chunk_with_gripper(wps, grips, time_sec=secs,
                                                                               switch_delay_sec=0.05)
        if rec is not None:
            rec.append({"t": round(time.monotonic(), 3), "step": label, "sent": {
                a: {"secs": secs, "end_pose": [round(float(v), 5) for v in per_arm[a][-1]]} for a in per_arm}})
        _wait_logging(robot, secs + SETTLE_S, label, rec)
        for a in ("left", "right"):
            err = float(np.linalg.norm(dc._pose_now(getattr(robot, f"{a}_arm"))[:3] - per_arm[a][-1, :3]))
            if err > MAX_TRACK_ERR_M:
                raise RuntimeError(f"after '{label}' the {a} hand is {1000 * err:.0f} mm from where it was sent")


def unfold_both(robot, secs=2.0):
    """Home -> each arm's READY_Q (plain joint move, as before every brick pick), both together."""
    for a in ("left", "right"):
        dc.apply_arm_config(a)
        q0 = np.asarray(getattr(robot, f"{a}_arm").get_joint_positions(), dtype=float).reshape(6)
        if np.max(np.abs(q0)) > 0.05:
            raise RuntimeError(f"the {a} arm is not at Home")
        n = max(10, int(secs * dc.RATE_HZ))
        wps = [(q0 + w * (dc.READY_Q - q0)).tolist() for w in _cos(n)]
        getattr(robot, f"{a}_arm").update_joint_waypoint_chunk_with_gripper(wps, [GRIP_OPEN_M / dc.GRIPPER_MAX_M] * n,
                                                                           time_sec=secs, switch_delay_sec=0.05)
    time.sleep(secs + 0.3)


def _save_log(args, look, start, goal, variant, plan, rec):
    import json
    folder = Path(args.log_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / time.strftime(f"box_move_%Y%m%d_%H%M%S_to_{args.to}.json")
    path.write_text(json.dumps({"look": look, "start": start, "goal": goal, "variant": variant, "slow": args.slow,
                                "smooth": not args.no_smooth, "along_mm": args.along_mm, "deeper_mm": args.deeper_mm, "steps": [(p[0], p[1]) for p in plan], "rows": rec}))
    print(f"[BOX LOG] {path}", flush=True)


def main(argv=None, images=None):
    """images: an already open ImageClient to use (10 Dec pm: the two-arm client hands over its own - the camera
    library cannot open a second one in the same program after the first was closed); it is then NOT closed here.
    None = open one here and close it at the end, as before."""
    global GRIP_ALONG_M, GRIP_DEEPER_M, EASE_IN, TWO_STAGE_CLOSE, USE_CAM_FIT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--to", choices=sorted(GOALS), default="mark")
    ap.add_argument("--check", action="store_true", help="look, unfold, plan and check; the arms go back Home, no carry")
    ap.add_argument("--slow", type=float, default=2.0, help="every step takes this many times longer (first tests: 2)")
    ap.add_argument("--along-mm", type=float, default=1000 * GRIP_ALONG_M,
                    help="grip this far towards the wall (+) / robot (-) from the middle; 0 = first robot run")
    ap.add_argument("--deeper-mm", type=float, default=1000 * GRIP_DEEPER_M,
                    help="fingertips this much lower on the wall than in the takes; 0 = first robot run")
    ap.add_argument("--remember-mark", action="store_true",
                    help="arms at Home, container put EXACTLY on the marking by hand: save where the camera sees it")
    ap.add_argument("--fixes", type=int, default=None,
                    help="corrections after the move if the camera sees it off; default 1 to the mark, 0 to the "
                         "handoff (9 Dec 14:30; before: 1 for both)")
    ap.add_argument("--calibrate", action="store_true",
                    help="container on the marking, arms at Home: the robot puts it at a few spots, the camera looks, "
                         "the camera map is fitted again and saved (~7 moves)")
    ap.add_argument("--no-cam-fit", action="store_true", help="ignore the saved camera fit (= before 9 Dec 14:40)")
    ap.add_argument("--one-stage-close", action="store_true", help="close in one go (= before 9 Dec 14:40)")
    ap.add_argument("--no-ease-in", action="store_true",
                    help="old start (before 9 Dec 14:30): no settle wait, no ease onto each piece (it jerks on go)")
    ap.add_argument("--no-smooth", action="store_true", help="the first version (9 Dec): 9 pieces, each from standstill")
    ap.add_argument("--log-dir", default=str(Path.home() / "smolvla" / "logs" / "box_move"),
                    help="one JSON per run: the look, the plan, both hands every 50 ms")
    ap.add_argument("--img-host", default="127.0.0.1")
    args = ap.parse_args(argv)
    GRIP_ALONG_M, GRIP_DEEPER_M = args.along_mm / 1000.0, args.deeper_mm / 1000.0
    EASE_IN = not args.no_ease_in
    TWO_STAGE_CLOSE = not args.one_stage_close
    USE_CAM_FIT = not args.no_cam_fit
    fit = camera_fit()
    print("[BOX CAMERA] " + (f"saved fit ({fit.get('time', '?')}, {fit['rms_mm']:.1f} mm rms over {len(fit['pairs'])} "
                             f"spots)" if fit else "first fit (recordings)"), flush=True)
    if args.fixes is None:
        args.fixes = 1 if args.to == "mark" else 0
    print(f"[BOX GRIP] {args.along_mm:+.0f} mm along (+ = to the wall), {args.deeper_mm:.0f} mm deeper", flush=True)

    own_images = images is None
    if own_images:
        from teleimager.image_client import ImageClient
        images = ImageClient(host=args.img_host, auto_subscribe=False)
        images.start_subscriptions()
    try:
        if args.remember_mark:
            return _remember(images)
        if args.calibrate:
            return _calibrate(args, images)
        return _move(args, images)
    finally:
        if hasattr(images, "close"):
            images.close() if own_images else None


def _outlines(images, n=5):
    import cv2
    out = []
    for _ in range(n):
        frame = dc.wait_frame(images.get_head_frame)
        if isinstance(frame, (bytes, bytearray, memoryview)):
            frame = cv2.imdecode(np.frombuffer(bytes(frame), dtype=np.uint8), cv2.IMREAD_COLOR)
        out.append(duplo_container.outline(frame))
        time.sleep(0.12)
    return out


def _remember(images) -> int:
    """Arms at Home, container put exactly on the marking by hand: save what the head camera sees."""
    import json
    seen = [o for o in _outlines(images, 15) if o is not None and o["long"] >= duplo_container.MIN_LONG_PX]
    if len(seen) < 10:
        print("[BOX MARK] The camera does not see the whole container clearly (arms at Home? nothing on it?). "
              "Nothing saved.", flush=True)
        return 1
    d_turns = [(o["turn"] - duplo_container.HOME_TURN_DEG + 90.0) % 180.0 - 90.0 for o in seen]
    m = {"u": float(np.median([o["u"] for o in seen])), "v": float(np.median([o["v"] for o in seen])),
         "turn": duplo_container.HOME_TURN_DEG + float(np.median(d_turns)),
         "long": float(np.median([o["long"] for o in seen])), "looks": len(seen), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
         "spread_px": round(float(np.ptp([o["u"] for o in seen]) + np.ptp([o["v"] for o in seen])), 2)}
    old = remembered_mark()
    MARK_FILE.parent.mkdir(parents=True, exist_ok=True)
    MARK_FILE.write_text(json.dumps(m, indent=1))
    look = mark_as_look(m)
    print(f"[BOX MARK] saved {MARK_FILE}: u={m['u']:.1f} v={m['v']:.1f} turn={m['turn']:.1f} deg "
          f"({look['dx_mm']:+.0f} mm, {look['dy_mm']:+.0f} mm, {look['turn_deg']:+.1f} deg from the recordings' mark)"
          + (f"; before: u={old['u']:.1f} v={old['v']:.1f} turn={old['turn']:.1f}" if old else ""), flush=True)
    return 0


def _off_by(look: dict, goal_look: dict) -> tuple[float, float]:
    """How far the container is from where it should be, as the head camera sees it: (mm, deg)."""
    turn = (look["turn_deg"] - goal_look["turn_deg"] + 90.0) % 180.0 - 90.0
    return math.hypot(look["dx_mm"] - goal_look["dx_mm"], look["dy_mm"] - goal_look["dy_mm"]), turn


def _goal_look(name: str) -> dict:
    if name == "mark" and remembered_mark() is not None:
        return mark_as_look(remembered_mark())
    left_cm, closer_cm, turn = GOALS[name]
    return {"dx_mm": -10.0 * left_cm, "dy_mm": 10.0 * closer_cm, "turn_deg": -turn}


def _move(args, images) -> int:
    from xr_teleoperate2.robot_control.robot_dual_touch import DualTouchRobot
    goal, goal_look = goal_pose(args.to), _goal_look(args.to)
    where = "the remembered marking" if args.to == "mark" and remembered_mark() is not None else args.to
    look = duplo_container.judge(_outlines(images))
    print(f"[BOX LOOK] {look}", flush=True)
    if look["state"] in ("missing", "blocked"):
        print(look["text"], flush=True)
        return 1
    mm, deg = _off_by(look, goal_look)
    print(f"[BOX LOOK] {mm:.0f} mm and {deg:+.1f} deg from {where}", flush=True)
    if mm <= FIX_MM and abs(deg) <= FIX_DEG:
        print("Already there; nothing to move.", flush=True)
        return 0
    robot = DualTouchRobot()
    time.sleep(2.0)
    done = False
    try:
        for attempt in range(1 + (0 if args.check else args.fixes)):
            start = look_to_pose(look)
            print(f"[BOX PLAN] {'move' if attempt == 0 else f'correction {attempt}'}: from x={start[0]:.3f} "
                  f"y={start[1]:.3f} turn={math.degrees(start[2]):.1f} to x={goal[0]:.3f} y={goal[1]:.3f} "
                  f"turn={math.degrees(goal[2]):.1f} ({where})", flush=True)
            unfold_both(robot)
            if EASE_IN:
                wait_still(robot)                 # plan from where the arms really stopped
            plan, variant = find_plan(robot, start, goal, args.slow, smooth=not args.no_smooth)
            if plan is None:
                print(f"[BOX PLAN] NOT POSSIBLE: {variant}. Nothing moved; both arms go Home.", flush=True)
                done = True
                return 1
            total = sum(s[1] for s in plan)
            print(f"[BOX PLAN] OK, grip variant (turn, pitch, along) = {variant}, {len(plan)} steps, {total:.0f} s",
                  flush=True)
            if args.check:
                done = True
                return 0
            if attempt == 0 and input("Container empty, nobody near the arms? Type go: ").strip().lower() != "go":
                done = True
                return 1
            rec = []
            try:
                run(robot, plan, log=lambda s: print(s, flush=True), rec=rec)
            finally:
                _save_log(args, look, start, goal, variant, plan, rec)
            robot.go_home()                       # the camera looks with both arms out of the way
            time.sleep(4.0)
            look = duplo_container.judge(_outlines(images))
            mm, deg = _off_by(look, goal_look)
            print(f"[BOX CHECK] {mm:.0f} mm and {deg:+.1f} deg from {where} ({look.get('text', '')})", flush=True)
            if look["state"] in ("missing", "blocked"):
                break
            if mm <= FIX_MM and abs(deg) <= FIX_DEG:
                print("[BOX CHECK] in place", flush=True)
                done = True
                return 0
        print(f"[BOX CHECK] still off after {args.fixes} correction(s): a person should put it right", flush=True)
        done = True
        return 2
    finally:
        if done:
            robot.go_home()
            time.sleep(4.0)
        else:
            print("[BOX MOVE] STOPPED. The hands may hold the container. Support it, open the grippers from the "
                  "teleop tool or type 'home' only when the hands are clear and above the walls.", flush=True)
            if dc.ask("Type 'home' (both arms go Home) or 'off': ", {"home", "off"}) == "home":
                robot.go_home()
                time.sleep(4.0)
        for fn in (getattr(robot, "disconnect", None), getattr(robot, "cleanup", None)):
            if callable(fn):
                fn()
                break


class _NoGo(Exception):
    pass


def _cal_spot(f: float) -> tuple[float, float, float]:
    """Calibration spot: f of the way from the mark to the handoff (world, through the map in use now)."""
    if f == 0.0:
        return goal_pose("mark")
    left_cm, closer_cm, turn = GOALS["handoff"]
    return _cam_to_world(np.array([-closer_cm * f, left_cm * f]) / 100.0, math.radians(turn * f))


def _carry(robot, args, look, goal, ask_go, tag) -> bool:
    """One carry from where the camera sees it to goal, then both arms Home. False = no plan (nothing moved)."""
    import argparse as _ap
    start = look_to_pose(look)
    unfold_both(robot)
    if EASE_IN:
        wait_still(robot)
    plan, variant = find_plan(robot, start, goal, args.slow, smooth=not args.no_smooth)
    if plan is None:
        print(f"[BOX CAL] {tag}: not possible ({variant}); skipped", flush=True)
        robot.go_home()
        time.sleep(4.0)
        return False
    if ask_go and input("Container empty, nobody near the arms? Type go: ").strip().lower() != "go":
        raise _NoGo
    rec = []
    try:
        run(robot, plan, log=lambda s: print(s, flush=True), rec=rec)
    finally:
        _save_log(_ap.Namespace(**{**vars(args), "to": tag}), look, start, goal, variant, plan, rec)
    robot.go_home()
    time.sleep(4.0)
    return True


def _calibrate(args, images) -> int:
    """Container on the marking, arms at Home. For each spot: carry it there from the mark, look (the robot put it
    there: the hands track within a few mm), carry it back. Then fit the camera map; save it only if it fits well."""
    import json
    from xr_teleoperate2.robot_control.robot_dual_touch import DualTouchRobot
    look = duplo_container.judge(_outlines(images))
    if look["state"] in ("missing", "blocked"):
        print(look["text"], flush=True)
        return 1
    mm, deg = _off_by(look, _goal_look("mark"))
    if mm > 30 or abs(deg) > 8:
        print(f"[BOX CAL] put the container on the marking first ({mm:.0f} mm, {deg:+.1f} deg off)", flush=True)
        return 1
    robot = DualTouchRobot()
    time.sleep(2.0)
    pairs, done, first = [], False, True
    try:
        for i, f in enumerate(CAL_FRACTIONS):
            spot = _cal_spot(f)
            print(f"[BOX CAL] spot {i + 1}/{len(CAL_FRACTIONS)}: {f:.0%} of the way to the handoff "
                  f"(x={spot[0]:.3f} y={spot[1]:.3f} turn={math.degrees(spot[2]):.1f})", flush=True)
            if not _carry(robot, args, look, spot, first, f"cal{i + 1}_out"):
                continue
            first = False
            seen = duplo_container.judge(_outlines(images, 9))
            if seen["state"] in ("missing", "blocked"):
                print(f"[BOX CAL] spot {i + 1}: the camera cannot see it ({seen['text']}); stopping", flush=True)
                break
            c = np.array([-seen["dy_mm"], -seen["dx_mm"]]) / 1000.0
            t = -math.radians(seen["turn_deg"])
            now = _cam_to_world(c, t)
            print(f"[BOX CAL] spot {i + 1}: the map in use puts it "
                  f"{1000 * math.hypot(now[0] - spot[0], now[1] - spot[1]):.0f} mm and "
                  f"{math.degrees((now[2] - spot[2] + math.pi / 2) % math.pi - math.pi / 2):+.1f} deg from where the "
                  f"hands put it", flush=True)
            pairs.append({"c": c.tolist(), "t": t, "world": list(spot), "look": seen, "fraction": f})
            look = seen
            if f == 0.0:
                continue
            if not _carry(robot, args, look, goal_pose("mark"), False, f"cal{i + 1}_back"):
                break
            look = duplo_container.judge(_outlines(images))
            if look["state"] in ("missing", "blocked"):
                print(f"[BOX CAL] back at the mark the camera cannot see it ({look['text']}); stopping", flush=True)
                break
        done = True
    except _NoGo:
        done = True
        return 1
    finally:
        if done:
            robot.go_home()
            time.sleep(4.0)
        else:
            print("[BOX MOVE] STOPPED. The hands may hold the container. Support it, open the grippers from the "
                  "teleop tool or type 'home' only when the hands are clear and above the walls.", flush=True)
            if dc.ask("Type 'home' (both arms go Home) or 'off': ", {"home", "off"}) == "home":
                robot.go_home()
                time.sleep(4.0)
        for fn in (getattr(robot, "disconnect", None), getattr(robot, "cleanup", None)):
            if callable(fn):
                fn()
                break
    if len(pairs) < 3:
        print(f"[BOX CAL] only {len(pairs)} spot(s) seen; need 3. Nothing saved.", flush=True)
        return 1
    fit = fit_camera(pairs)
    print(f"[BOX CAL] fit: scale {fit['scale']:.4f}, camera turn {fit['phi_deg']:+.2f} deg, turn offset "
          f"{math.degrees(fit['turn_off']):+.2f} deg | left over per spot: "
          + ", ".join(f"{e:.0f} mm {d:.1f} deg" for e, d in zip(fit["err_mm"], fit["err_deg"])), flush=True)
    if fit["rms_mm"] > CAL_MAX_RMS_MM or fit["max_deg"] > CAL_MAX_DEG or max(fit["err_mm"]) > CAL_MAX_SPOT_MM:
        print(f"[BOX CAL] fit too loose ({fit['rms_mm']:.1f} mm rms, worst {max(fit['err_mm']):.0f} mm, "
              f"{fit['max_deg']:.1f} deg): the container may "
              f"have slipped. Nothing saved; run it again.", flush=True)
        return 2
    fit.update(pairs=pairs, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    CAM_FIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    CAM_FIT_FILE.write_text(json.dumps(fit, indent=1))
    print(f"[BOX CAL] saved {CAM_FIT_FILE}. Now run --to mark to put it right (the last carry back used the old map).",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
