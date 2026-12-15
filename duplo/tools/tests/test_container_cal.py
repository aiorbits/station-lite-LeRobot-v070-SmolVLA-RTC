r"""Laptop test (9 Dec 14:40): --calibrate (robot as the ruler, camera map fitted again) and the two-stage close.
No robot, no camera: a fake camera whose map is off from ours by a known turn and scale, a fake robot that carries the
container rigidly (it lands where the hands go, shifted by how wrong the camera saw it before the grip).

    python tests/test_container_cal.py      (run from tools)
"""
import math, sys, tempfile, types
from pathlib import Path
import numpy as np
sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, r"C:\intern\Lego Sorting\tools")
import duplo_container as dcon
import duplo_container_move as mv

mv.time.sleep = lambda s: None
tmp = Path(tempfile.mkdtemp())
mv.MARK_FILE = tmp / "container_mark.json"
mv.CAM_FIT_FILE = tmp / "container_camera_fit.json"
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


# ---- the real camera (unknown to the code): our map turned 2.5 deg more and 3 % bigger, about the mark ------------
TRUE_S, TRUE_PHI = mv.CAM_SCALE * 1.03, mv.CAM_PHI + math.radians(2.5)
R = lambda a: np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def true_cam_to_world(c, t):
    xy = TRUE_S * R(TRUE_PHI) @ c + np.asarray(mv.MARK_XY_M)
    return np.r_[xy, TRUE_PHI + t]


def outline_of(box):
    c = np.linalg.solve(TRUE_S * R(TRUE_PHI), np.asarray(box[:2]) - np.asarray(mv.MARK_XY_M))
    t = box[2] - TRUE_PHI
    dx_mm, dy_mm, turn_deg = -1000 * c[1], -1000 * c[0], -math.degrees(t)
    return {"u": dcon.HOME_U + dx_mm / dcon.MM_PER_PX, "v": dcon.HOME_V + dy_mm / dcon.MM_PER_PX, "long": 125.0,
            "short": 54.0, "turn": dcon.HOME_TURN_DEG + turn_deg, "area": 6800.0}


BOX = list(true_cam_to_world(np.zeros(2), 0.0))       # on the marking
MOVES = []
mv._outlines = lambda images, n=5: [outline_of(BOX)] * n
mv.find_plan = lambda robot, s, g, slow, smooth=True: ([("fake", 1.0, (s, g), None)], (0, 0, 0))


def fake_run(robot, plan, log=print, rec=None):
    s, g = plan[0][2]
    # rigid carry: the hands grip where the camera said (s); the box is where it really is (BOX)
    off = R(g[2] - s[2]) @ (np.asarray(BOX[:2]) - np.asarray(s[:2]))
    BOX[:] = [g[0] + off[0], g[1] + off[1], BOX[2] + (g[2] - s[2])]
    MOVES.append((s, g))


mv.run = fake_run
mv.dc.ask = lambda prompt, allowed: (_ for _ in ()).throw(RuntimeError("asked a person: " + prompt))
mv._save_log = lambda *a: None
mv.unfold_both = lambda robot: None
mv.wait_still = lambda robot: 0.0


class Robot:
    def go_home(self): pass


sys.modules["xr_teleoperate2"] = types.ModuleType("x")
sys.modules["xr_teleoperate2.robot_control"] = types.ModuleType("x")
m = types.ModuleType("x"); m.DualTouchRobot = Robot; sys.modules["xr_teleoperate2.robot_control.robot_dual_touch"] = m
import builtins; builtins.input = lambda prompt: "go"
args = types.SimpleNamespace(to="mark", check=False, slow=1.0, no_smooth=False, fixes=0, log_dir="")

# 1. the fit itself: known map + 2 mm noise -> found again
rng = np.random.default_rng(0)
pairs = []
for f in (0.0, 0.35, 0.7, 1.0):
    c = np.array([-0.11 * f, 0.19 * f]) + rng.normal(0, 0.01, 2)
    w = true_cam_to_world(c, math.radians(-24 * f))
    pairs.append({"c": c.tolist(), "t": math.radians(-24 * f), "world": (w + np.r_[rng.normal(0, 0.002, 2), 0]).tolist()})
fit = mv.fit_camera(pairs)
A, T = np.array(fit["A"]), np.array(fit["T"])
far = np.array([-0.11, 0.19])
miss = 1000 * np.linalg.norm(A @ far + T - true_cam_to_world(far, 0.0)[:2])
check(f"fit with 2 mm noise: the handoff {miss:.1f} mm from the truth (scale {fit['scale']:.4f} vs {TRUE_S:.4f})",
      miss < 4 and abs(fit["scale"] - TRUE_S) < 0.03)

# 2. old map at the handoff: off by about what the robot showed
hand_c = np.array([-0.11, 0.19])
old = mv._cam_to_world(hand_c, 0.0)
true = true_cam_to_world(hand_c, 0.0)
old_err = 1000 * math.hypot(old[0] - true[0], old[1] - true[1])
check(f"no file -> first map; at the handoff it is {old_err:.0f} mm off the fake camera", old_err > 8)

# 3. a move to the handoff with the old map, then back: the first placement at the mark is off
BOX[:] = list(true_cam_to_world(np.zeros(2), 0.0))
args.to = "handoff"; mv._move(args, None)
args.to = "mark"; mv._move(args, None)
mm_before, deg_before = mv._off_by(dcon.judge([outline_of(BOX)]), mv._goal_look("mark"))
print(f"     old map: back at the mark first try {mm_before:.0f} mm {deg_before:+.1f} deg")

# 4. calibrate: put it on the marking, run it, a fit is saved
BOX[:] = list(true_cam_to_world(np.zeros(2), 0.0))
MOVES.clear()
r = mv._calibrate(args, None)
check(f"calibrate -> 0, saved, {len(MOVES)} carries (4 spots: 1 + 3 out-and-back = 7)",
      r == 0 and mv.CAM_FIT_FILE.exists() and len(MOVES) == 7)
new = mv._cam_to_world(hand_c, 0.0)
new_err = 1000 * math.hypot(new[0] - true[0], new[1] - true[1])
check(f"saved map at the handoff: {new_err:.1f} mm off (was {old_err:.0f})", new_err < 3)

# 5. with the saved map: handoff and back, the first try lands in place
BOX[:] = list(true_cam_to_world(np.zeros(2), 0.0))
args.to = "handoff"; mv._move(args, None)
MOVES.clear()
args.to = "mark"; args.fixes = 1
r = mv._move(args, None)
mm_after, deg_after = mv._off_by(dcon.judge([outline_of(BOX)]), mv._goal_look("mark"))
check(f"new map: back at the mark first try {mm_after:.1f} mm {deg_after:+.2f} deg (was {mm_before:.0f} mm "
      f"{deg_before:+.1f}), no correction needed", r == 0 and len(MOVES) == 1 and mm_after < 3)

# 6. --no-cam-fit = the first map again
mv.USE_CAM_FIT = False
check("--no-cam-fit -> first map", np.allclose(mv._cam_to_world(hand_c, 0.0), old))
mv.USE_CAM_FIT = True

# 7. a slip during calibration (one spot 2 cm out) -> not saved
mv.CAM_FIT_FILE.unlink()
BOX[:] = list(true_cam_to_world(np.zeros(2), 0.0))
calls = {"n": 0}
def slipping_run(robot, plan, log=print, rec=None):
    fake_run(robot, plan, log, rec)
    calls["n"] += 1
    if calls["n"] == 4:                                # spot 3 lands 2 cm off what the hands did
        BOX[0] += 0.02
mv.run = slipping_run
r = mv._calibrate(args, None)
check("a slip -> fit too loose, nothing saved (2)", r == 2 and not mv.CAM_FIT_FILE.exists())
mv.run = fake_run

# 8. two-stage close: quick to 30 mm, slow squeeze; --one-stage-close = the old single close
start, goal = mv.goal_pose("handoff"), mv.goal_pose("mark")
ready = {a: mv.hand_pose(a, start, 0.15, (0, 0, 0)) for a in ("left", "right")}
steps = mv.plan_steps_smooth(start, goal, ready, (0, 0, 0))
names = [s[0] for s in steps]
close, squeeze = steps[1], steps[2]
check(f"two-stage: {names[:4]}", names[1:3] == ["close", "squeeze (slow)"]
      and abs(close[2]["left"][-1, 6] - mv.GRIP_NEAR_M) < 1e-9 and squeeze[2]["left"][-1, 6] == mv.GRIP_SHUT_M
      and squeeze[1] > close[1])
mv.TWO_STAGE_CLOSE = False
names_old = [s[0] for s in mv.plan_steps_smooth(start, goal, ready, (0, 0, 0))]
check(f"--one-stage-close: {names_old[:3]}", names_old[1] == "close" and "squeeze (slow)" not in names_old)
mv.TWO_STAGE_CLOSE = True
print("CONTAINER CAL OK" if ok else "CONTAINER CAL FAILED")
sys.exit(0 if ok else 1)
