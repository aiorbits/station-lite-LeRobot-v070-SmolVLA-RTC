"""7 Dec: container mode --rise-after-drop and --skip-home. Offline, no robot (the hand goes exactly where it is told).
  1. off = the old command, Home after every brick;  2. who stays up, who goes Home
  3. brick not seen: aside, then Home;  4. the way from every box to every cell: high over the container, inside the limits

    python tests/test_skip_home.py        (run from tools)
"""
import sys
import types
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, "C:/intern/station-lite/src")
sys.path.insert(0, str(TOOLS))
import duplo_aim  # noqa: E402
import duplo_bridge  # noqa: E402
import duplo_client as dc  # noqa: E402
import duplo_panel  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("  ok   " if cond else "  FAIL ") + name)


duplo_bridge.time.sleep = lambda s: None
ARMS = {"left": ("http://x:8012", "ck"), "right": ("http://x:8011", "ck")}
HOME, BOX = [0.127, 0.0, 0.178], [0.44, 0.33, 0.29]


def brick(colour, cell):
    return {"colour": colour, "shape": "2x2", "cell": cell, "grid": {"R": "right", "L": "left", "M": "middle"}[cell[0]],
            "cx": 100.0 * ord(cell[0]) + 30 * int(cell[1]), "cy": 1.0, "angle_deg": 0, "confidence": "high"}


class Run:
    def __init__(self, **kw):
        self.b = b = duplo_bridge.DuploBridge(motion=False, arms=ARMS, sort_boxes=True, sort_arms=("left", "right"), **kw)
        self.pos = {"left": list(HOME), "right": list(HOME)}
        self.homes, self.seen, self.clean = 0, [], True
        self.robot = types.SimpleNamespace(go_home=self.home, **{f"{n}_arm": types.SimpleNamespace(
            get_ee_pose_euler=(lambda n=n: (self.pos[n], [0, 0, 0])), get_gripper_distance=lambda: 0.069) for n in self.pos})
        b.motion, b._robot, b._health, b._images = True, self.robot, {"left": {}, "right": {}}, lambda: None
        b.EMPTY_WAIT_S = 0           # 14 Dec: the empty-table wait has its own test (test_drop_look.py)
        dc.run_motion = self.run_motion

    def home(self):
        self.homes += 1
        self.pos.update(left=list(HOME), right=list(HOME))

    def run_motion(self, args, server, health, *, robot, stay_up, from_home, **kw):
        self.seen.append((args.arm, from_home))
        stay = (self.clean and stay_up()) if callable(stay_up) else stay_up
        self.pos[args.arm] = list(BOX)
        if not stay:
            robot.go_home()
        return 0 if self.clean else dc.PICK_MOVED

    def pick(self, p, table, queue=()):
        self.b._table_all, self.b._queue = list(table), list(queue)
        obj = types.SimpleNamespace(object_id=duplo_bridge.piece_id(p), grid_cell=p["cell"], color=p["colour"])
        self.b._last_pieces = {obj.object_id: p}
        self.b._pick = k = self.b._start_pick(obj)
        k["thread"].join(5)
        if k["error"]:
            raise RuntimeError(k["error"])


r5, r2, l5 = brick("red", "R5"), brick("yellow", "R2"), brick("teal", "L5")
pid = duplo_bridge.piece_id

print("1. switches")
for flag, word in (("--skip-home", "skip_home"), ("--rise-after-drop", "rise_after_drop")):
    check(f"{flag} off by default, on when given", not getattr(duplo_panel.parse_args(["--mode", "mock"]), word)
          and getattr(duplo_panel.parse_args(["--mode", "mock", flag]), word))
off, on = Run(), Run(rise_after_drop=True)
check("rise reaches the pick command, both arms", all(on.b._pick_args(a, "red").rise_after_drop and not off.b._pick_args(a, "red").rise_after_drop
                                                      for a in ("left", "right")))
on.b.sort_boxes = False
check("cork-pad command has neither", not on.b._pick_args("right", "red").rise_after_drop)

print("2. who stays up")
t = Run()
t.pick(r5, [r5, r2]); t.pick(r2, [r2])
check("off: Home after each, both start at Home", t.homes == 2 and [s[1] for s in t.seen] == [True, True])
t = Run(skip_home=True)
t.pick(r5, [r5, r2])
check("same arm next: stays up", t.homes == 0 and t.b._arm_up == "right")
t.pick(r2, [r2])
check("second starts from the container; last brick goes Home", t.seen[1] == ("right", False) and t.homes == 1 and t.b._arm_up is None)
t = Run(skip_home=True)
t.pick(r5, [r5, l5])
check("only the other arm's brick left: Home", t.homes == 1 and t.b._arm_up is None)
t = Run(skip_home=True)
t.pick(r5, [r5, r2, l5], queue=[pid(r5), pid(l5), pid(r2)])
check("queue says the other arm is next: Home", t.homes == 1 and t.b._arm_up is None)
t = Run(skip_home=True)
t.pick(r5, [r5, r2, l5]); t.pick(l5, [l5, r2])
check("other arm chosen after all: Home before it starts", t.seen[1] == ("left", True) and t.homes >= 1)
t = Run(skip_home=True)
t.clean = False
t.pick(r5, [r5, r2])
check("not a clean drop: Home", t.homes == 1 and t.b._arm_up is None)
t = Run(skip_home=True)
t.pick(r5, [r5, r2])
t.pos["left"] = [0.4, -0.2, 0.25]
try:
    t.pick(r2, [r2]); check("other arm out: refused", False)
except ValueError as exc:
    check(f"other arm out: refused ({exc})", len(t.seen) == 1)

print("3. brick not seen while the hand is over the container")
real_aside = dc.wait_beside
for name, looks, homes, aside_ok in (("seen at once", [[r2]], 0, True), ("seen after moving aside", [[], [r2]], 0, True),
                                     ("seen only from Home", [[], [], [r2]], 1, True), ("cannot move aside", [[], [r2]], 1, False)):
    t = Run(skip_home=True)
    t.pick(r5, [r5, r2])
    t.b._prev_ids, t.b._just_picked = duplo_bridge.spots([r5, r2]), "red_R5"
    left = list(looks)
    t.b._head_pieces = lambda: left.pop(0) if len(left) > 1 else left[0]
    moves = []

    def aside(arm, args):
        moves.append(args.arm)
        if not aside_ok:
            raise RuntimeError("no path")
    dc.wait_beside = aside
    _, objs = t.b.observe_scene("s", 0.0)
    check(f"{name}: brick offered, {homes} x Home", len(objs) == 1 and objs[0].grid_cell == "R2" and t.homes == homes
          and len(moves) == (0 if len(looks) == 1 else 1) and (t.b._arm_up is None) == bool(homes))
dc.wait_beside = real_aside

print("4. the way over the container")


class Arm:
    def __init__(self, pose): self.pose, self.path = np.asarray(pose, float), []
    def get_ee_pose_euler(self): return self.pose[:3].tolist(), self.pose[3:].tolist()
    def get_gripper_distance(self): return 0.069


dc.time.sleep = lambda s: None
dc.check_right_targets = lambda arm, acts, *a, **k: (np.asarray(acts)[:, :6], np.asarray(acts)[:, 6])


def send(arm, wps, grips, **k):
    arm.path.append(np.asarray(wps)); arm.pose = np.asarray(wps)[-1]


dc.send_chunk = send
DROPS = {"right": [(0.426, 0.24, 0.25, -0.25, 0.814, 0.653), (0.422, 0.12, 0.245, -0.256, 0.778, 0.542), (0.44, 0.331, 0.236, -0.024, 0.713, 0.946)],
         "left": [(0.422, -0.359, 0.267, 0.335, 0.841, -0.937), (0.422, -0.186, 0.257, 0.664, 0.939, -0.173)]}
b = duplo_bridge.DuploBridge(motion=False, arms=ARMS, sort_boxes=True, sort_arms=("left", "right"))
for arm_name, drops in DROPS.items():
    dc.apply_arm_config(arm_name); dc.apply_model_drop_box(arm_name, colours=True)
    args, n, bad = b._pick_args(arm_name, "red"), 0, []
    for d in drops:
        for cell in list(duplo_aim.CELL_GRASP_XY):
            a = Arm(d); a.pose[2] += dc.MODEL_DROP_RISE_M
            try:
                dc.fly_from_box(a, args, cell)
            except (RuntimeError, ValueError) as exc:
                bad.append(f"{cell}: {exc}"); continue
            n += 1
            p = np.vstack(a.path)
            moving = np.linalg.norm(p[:, :2] - np.asarray(d[:2]), axis=1) > 0.002
            away = np.linalg.norm(p[:, :2] - np.asarray(duplo_aim.CELL_GRASP_XY[cell]), axis=1) > 0.002
            if p[moving & away, 2].min() < dc.OVER_BOX_CLEAR_Z_M - 0.004 or abs(p[-1, 2] - dc.AIM_HOVER_Z_M) > 1e-6:
                bad.append(f"{cell}: too low on the way")
        a = Arm(d); dc.wait_beside(a, args)
    check(f"{arm_name}: {n} ways from {len(drops)} boxes, all high and inside the limits {bad[:2]}", n and not bad)
print("SKIP HOME OK" if ok else "SKIP HOME FAILED")
sys.exit(0 if ok else 1)
