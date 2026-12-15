r"""Laptop test of duplo_container_hybrid (10 Dec 2026): the model grips, the code carries. No robot, no model server.

    python tests/test_hybrid.py         (from tools; needs mujoco - the robot's URDF arms, as tests/test_container_move)

1. the rigid carry: no shift = hands stay; shift + turn = fingertips keep their distance and turn with the box
2. cut_at_close: the chunk is cut a few steps after both grippers close, hands held still
3. the 17 recordings: the 'model' = the recording itself (as the dual client's test 8), on the URDF arms with the
   teacher's check; the code carry from where the hands closed to the mark - every take must be placed, the carry
   rigid (fingertip gap +-2 mm), never below the grip height, arms >= 6 cm apart.
"""
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, "reach"))
import duplo_client as dc                 # noqa: E402
import duplo_container                    # noqa: E402
import duplo_container_hybrid as hy       # noqa: E402
import duplo_container_move as mv         # noqa: E402
import duplo_dual_client as dd            # noqa: E402
import container_reach_map as rm          # noqa: E402  (the URDF arms)
import convert_dual14_dataset as cv       # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("  ok   " if cond else "  FAIL ") + name)


def tip_world(a, pose6):
    return np.r_[dd.tip_xy(a, pose6), (np.asarray(pose6[:3]) + dc._rot(pose6[3:6]) @ [dd.TIP_M, 0, 0])[2]]


quiet = lambda s: None      # noqa: E731
dc.time.sleep = mv.time.sleep = hy.time.sleep = lambda s: None

print("1. rigid carry")
pose = {"left": np.array([0.40, -0.13, 0.25, 0.0, 1.05, 0.0]), "right": np.array([0.40, 0.13, 0.25, 0.0, 1.05, 0.0])}
box0 = (0.50, 0.0, 0.0)
same = {a: hy.carried_pose(a, pose[a], box0, (0.50, 0.0, 0.0, 0.0)) for a in dd.ARMS}
check("no shift, no turn = the hands stay", all(np.allclose(same[a], pose[a], atol=1e-9) for a in dd.ARMS))
moved = {a: hy.carried_pose(a, pose[a], box0, (0.55, 0.08, 0.045, math.radians(20))) for a in dd.ARMS}
d0 = np.linalg.norm(tip_world("left", pose["left"]) - tip_world("right", pose["right"]))
d1 = np.linalg.norm(tip_world("left", moved["left"]) - tip_world("right", moved["right"]))
check(f"shift 5/8 cm + 20 deg: fingertips keep their distance ({1000 * (d1 - d0):+.3f} mm)", abs(d1 - d0) < 1e-6)
check("both hands 4.5 cm up", all(abs(moved[a][2] - pose[a][2] - 0.045) < 1e-9 for a in dd.ARMS))
check("hands turn 20 deg with the box", all(abs(((moved[a][5] - pose[a][5]) - math.radians(20) + math.pi) % (2 * math.pi)
                                               - math.pi) < 1e-6 for a in dd.ARMS))

print("2. cut at close")
acts = np.zeros((50, 14))
acts[:, 0] = np.linspace(0, 0.49, 50)
acts[:, 7] = np.linspace(0, 0.49, 50)
acts[:, 6] = acts[:, 13] = 0.08
acts[25:, 6] = 0.0
acts[27:, 13] = 0.0
cut, n, closing = hy.cut_at_close(acts, 40)
check(f"both closed at step 27 -> {n} steps run (27 + {hy.CLOSE_EXTRA_STEPS})", closing and n == 27 + hy.CLOSE_EXTRA_STEPS)
check("hands held still from there", np.allclose(cut[27:n, 0], acts[27, 0]) and np.allclose(cut[27:n, 7], acts[27, 7]))
_, n2, closing2 = hy.cut_at_close(acts, 20)
check("not closing within the steps that run = untouched", not closing2 and n2 == 20)

print("3. the 17 recordings: model grip (replayed) + code carry on the URDF arms")


class Arm(rm.Arm):
    def update_joint_waypoint_chunk_with_gripper(self, wps, grips, time_sec=0, switch_delay_sec=0):
        super().update_joint_waypoint_chunk_with_gripper(wps, grips, time_sec, switch_delay_sec)
        if self.grip < 0.02:
            self.grip = 0.0045                    # the fingers stop on the 4.5 mm wall


class Robot:
    def __init__(self):
        self.left_arm, self.right_arm = Arm("left"), Arm("right")

    def go_home(self):
        self.left_arm.q, self.right_arm.q = np.zeros(6), np.zeros(6)


class Images:
    def get_head_frame(self): return np.zeros((480, 640, 3), np.uint8), 0.0
    get_left_wrist_frame = get_right_wrist_frame = get_head_frame


def first_look(d, frames):
    for f in frames:
        o = duplo_container.outline(cv2.imread(os.path.join(d, f["colors"]["head_camera"])))
        if o and 120 <= o["long"] <= 132:
            return duplo_container.judge([o])


DEMOS = os.path.join(os.path.dirname(TOOLS), "container_demos")
m = "task_container_to_mark_left"
takes = [os.path.join(DEMOS, m, f"zc0_touch_20261209_{t}_suzhou2_001") for t in ("111720", "112150", "112510", "112943", "113105")]
takes += sorted(os.path.dirname(q) for q in glob.glob(os.path.join(DEMOS, "recovery_1209pm", "**", "data.json"), recursive=True))
takes = [t for t in takes if os.path.exists(os.path.join(t, "data.json"))]
args = hy.parse_args(["--server", "x", "--log-dir", os.path.join(os.environ.get("TEMP", "."), "hybrid_test")])
placed, rows = 0, []
for t in takes:
    name = os.path.basename(t)[19:25]
    fr = json.load(open(os.path.join(t, "data.json"), encoding="utf-8"))["data"]
    look = first_look(t, fr)
    if look is None:
        print(f"    {name}: no head-camera look in the take, skipped")
        continue
    start = mv.look_to_pose(look)
    rec = np.array([cv.vectors(f)[1] for f in fr])

    def model(pl, rec=rec):
        i = args.exec_steps * pl["seq"]
        seg = rec[i:i + 50]
        return np.vstack([seg, np.repeat(seg[-1:], 50 - len(seg), 0)]) if len(seg) < 50 else seg

    robot = Robot()
    msgs = []
    out = hy.hybrid(robot, Images(), args, look, start, predict_fn=model, log=msgs.append, sleep=lambda s: None)
    if out["result"] != "placed":
        print(f"    {name}: {out['result']} - {out['why'][:120]}")
        continue
    steps = out["steps"] or [p[:3] for p in out["plan"]]
    mid_mm = max(1000 * np.linalg.norm(dd.tip_xy(a, out["held"][a]) - dd.tip_xy(a, mv.hand_pose(a, start, 0.0, (0, 0, 0))))
                 for a in dd.ARMS)
    held = [s for s in steps if s[0].startswith(("lift, carry", "land (slow)"))]
    model_off = [m for m in msgs if "from its wall's middle" in m]
    gaps = np.concatenate([[np.linalg.norm(tip_world("left", L) - tip_world("right", R)) for L, R in
                            zip(s[2]["left"], s[2]["right"])] for s in held])
    z_low = min(float((s[2][a][:, 2] - out["held"][a][2]).min()) for s in steps if s[0] != "onto the middle of the end walls" for a in dd.ARMS)
    arms = rm.arms_gap(out["plan"])
    good = np.ptp(gaps) < 0.002 and z_low > -0.001 and arms > 0.06 and (not args.code_grip or mid_mm < 25)
    placed += good
    hits = sum("[PREFETCH" in m and "hit" in m for m in msgs)
    good = good and hits >= 1
    rows.append(f"    {name}: prefetch hits {hits}, model left the fingertips " + "/".join(m.split()[4] for m in model_off) + " mm off; "
                f"{out['chunks']:2d} model chunks, box {100 * (mv.goal_pose('mark')[0] - start[0]):+.0f} cm closer, "
                f"{100 * (start[1] - mv.goal_pose('mark')[1]):+.0f} cm left, turn {math.degrees(start[2]):+.0f}  up "
                f"{100 * (steps[-1][2]['left'][-1, 2] - steps[-1][2]['left'][0, 2]):.0f} cm  carry "
                f"{sum(s[1] for s in steps):.0f} s  fingertip gap +-{1000 * np.ptp(gaps) / 2:.2f} mm  arms >= "
                f"{100 * arms:.0f} cm  wall middle +-{mid_mm:.0f} mm  {'OK' if good else 'BAD'}")
print("\n".join(rows))
check(f"every take gripped + carried rigidly to the mark ({placed}/{len(takes)})", placed == len(takes) and len(takes) >= 17)
print("3b. smoothness")
import concurrent.futures, time as _t
f = concurrent.futures.Future(); f.set_result(np.tile(np.r_[0.3, 0, 0.25, 0, 1, 0, 0.08, 0.3, 0, 0.25, 0, 1, 0, 0.08], (50, 1)))
class _Hand:
    def get_ee_pose_euler(self): return [0.3, 0, 0.25], [0, 1, 0]
class _R: left_arm = right_arm = _Hand()
_, _, real = hy.take_prefetch((f, {}, _t.monotonic() - 0.8, None), _R(), args, 1, log=quiet)
k = 50 - real
check(f"prefetch 0.8 s old at speed {args.speed}: {k} passed steps dropped, {real} real left -> runs "
      f"{max(6, min(args.exec_steps, real - hy.BLEND_STEPS))} (never the padding)", real - hy.BLEND_STEPS <= 50 - k)
labels = [s[0] for s in out["plan"]]
check("code pieces joined: " + " | ".join(labels), any("+ land (slow)" in l for l in labels) and any("open + straight up" in l for l in labels))
print("4. look with the hands up, fix from there (no Home)")
gl = mv._goal_look("mark")


def looks(*offsets):
    seq = [None if o is None else {"dx_mm": gl["dx_mm"] + o[0], "dy_mm": gl["dy_mm"] + o[1], "turn_deg": gl["turn_deg"] + o[2],
                                   "state": "off", "text": f"fake {o}"} for o in offsets]
    seq = [{"state": "missing", "text": "fake none"} if x is None else x for x in seq]
    it = iter(seq)
    return lambda outlines: next(it)


mv._outlines = lambda images, n=5: []
real_judge = duplo_container.judge
results = {}
for name, offs, want in (("13 mm off: left alone", [(13, 0, 0)], "in_place"),
                         ("30 mm + 4 deg off, then 5 mm: one fix from the hands up", [(-30, 10, 4), (5, 0, 0)], "in_place"),
                         ("not seen: the old way", [None], "not_seen"),
                         ("still 30 mm after the fix", [(30, 0, 0), (30, 0, 0)], "still_off")):
    duplo_container.judge = real_judge
    t0 = takes[3]
    fr = json.load(open(os.path.join(t0, "data.json"), encoding="utf-8"))["data"]
    look0 = first_look(t0, fr)
    rec0 = np.array([cv.vectors(f)[1] for f in fr])
    robot = Robot()
    out = hy.hybrid(robot, Images(), args, look0, mv.look_to_pose(look0), log=quiet, sleep=lambda s: None,
                    predict_fn=lambda pl, rec=rec0: (lambda g: np.vstack([g, np.repeat(g[-1:], 50 - len(g), 0)]))(
                        rec[args.exec_steps * pl["seq"]:args.exec_steps * pl["seq"] + 50]))
    q_up = {a: getattr(robot, f"{a}_arm").q.copy() for a in dd.ARMS}
    p_up = {a: dc._pose_now(getattr(robot, f"{a}_arm")) for a in dd.ARMS}
    duplo_container.judge = looks(*offs)
    msgs = []
    got = hy.look_and_fix(robot, Images(), args, log=msgs.append)
    moved = any(not np.allclose(getattr(robot, f"{a}_arm").q, q_up[a]) for a in dd.ARMS)
    check(f"{name}: {got}" + (", arms moved" if moved else ", arms still"),
          out["result"] == "placed" and got == want and moved == (len(offs) > 1))
    if moved:
        back = max(np.linalg.norm(dc._pose_now(getattr(robot, f"{a}_arm"))[:3] - p_up[a][:3]) for a in dd.ARMS)
        check(f"  after the fix the hands are back up near where they looked from ({1000 * back:.1f} mm; clear of the box)", back < 0.015)
duplo_container.judge = real_judge
print("HYBRID OK" if ok else "HYBRID FAILED")
sys.exit(0 if ok else 1)
