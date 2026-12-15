"""14 Dec: container mode with skip-Home. Offline, no robot.
  1. C - a brick put down DURING the pick counts (fresh head look at the drop): the arm stays up; switch off = Home
  2. D - table empty at the drop: the hand waits over the container; a brick for this arm (2 looks) = stays up;
     a one-look ghost / the other arm's brick / nothing / Pause = Home; bricks still on the table = no waiting

    python tests/test_drop_look.py        (run from tools)
"""
import sys
import types
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, "C:/intern/station-lite/src")
sys.path.insert(0, str(TOOLS))
import duplo_bridge  # noqa: E402
import duplo_client as dc  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("  ok   " if cond else "  FAIL ") + name)


clock = [0.0]
real_time = duplo_bridge.time
duplo_bridge.time = types.SimpleNamespace(**{k: getattr(real_time, k) for k in dir(real_time) if not k.startswith("_")})
duplo_bridge.time.sleep = lambda s: clock.__setitem__(0, clock[0] + s)
duplo_bridge.time.monotonic = lambda: clock[0]

ARMS = {"left": ("http://x:8012", "ck"), "right": ("http://x:8011", "ck")}
HOME, BOX = [0.127, 0.0, 0.178], [0.44, 0.33, 0.29]


def brick(colour, cell, cx=None):
    return {"colour": colour, "shape": "2x2", "cell": cell, "grid": {"R": "right", "L": "left", "M": "middle"}[cell[0]],
            "cx": cx if cx is not None else 100.0 * ord(cell[0]) + 30 * int(cell[1]), "cy": 1.0, "angle_deg": 0,
            "confidence": "high"}


class Run:
    def __init__(self, looks=(), **attrs):
        self.b = b = duplo_bridge.DuploBridge(motion=False, arms=ARMS, sort_boxes=True, sort_arms=("left", "right"),
                                              skip_home=True)
        for k, v in attrs.items():
            setattr(b, k, v)
        self.pos = {"left": list(HOME), "right": list(HOME)}
        self.homes, self.looks, self.n_looks = 0, list(looks), 0
        self.robot = types.SimpleNamespace(go_home=self.home, **{f"{n}_arm": types.SimpleNamespace(
            get_ee_pose_euler=(lambda n=n: (self.pos[n], [0, 0, 0])), get_gripper_distance=lambda: 0.069) for n in self.pos})
        b.motion, b._robot, b._health, b._images = True, self.robot, {"left": {}, "right": {}}, lambda: None
        b._head_pieces = self.head
        dc.run_motion = self.run_motion

    def head(self):
        self.n_looks += 1
        return list(self.looks.pop(0) if len(self.looks) > 1 else (self.looks[0] if self.looks else []))

    def home(self):
        self.homes += 1
        self.pos.update(left=list(HOME), right=list(HOME))

    def run_motion(self, args, server, health, *, robot, stay_up, from_home, **kw):
        dc.RUN_RESULT["drop_done"] = True
        stay = stay_up() if callable(stay_up) else stay_up
        self.pos[args.arm] = list(BOX)
        if not stay:
            robot.go_home()
        return 0

    def pick(self, p, table_before):
        self.b._table_all, self.b._queue = list(table_before), []
        obj = types.SimpleNamespace(object_id=duplo_bridge.piece_id(p), grid_cell=p["cell"], color=p["colour"])
        self.b._last_pieces = {obj.object_id: p}
        self.b._pick = k = self.b._start_pick(obj)
        k["thread"].join(5)
        if k["error"]:
            raise RuntimeError(k["error"])
        return self


last = brick("red", "L5")
new_l, new_r = brick("teal", "L2"), brick("yellow", "R3")

print("1. C: fresh look at the drop")
r = Run(looks=[[new_l]]).pick(last, [last])
check("brick put down during the pick (old look: table empty) -> stays up, 0 x Home", r.homes == 0)
r = Run(looks=[[new_l]], DROP_FRESH_LOOK=False, EMPTY_WAIT_S=0).pick(last, [last])
check("switch off (and no wait) -> Home, as before", r.homes == 1)
r = Run(looks=[[new_r]]).pick(last, [last])
check("fresh look shows only the other arm's brick -> Home, no waiting", r.homes == 1 and r.n_looks == 1)

print("2. D: table empty at the drop")
clock[0] = 0.0
r = Run(looks=[[], [], [new_l], [new_l]]).pick(last, [last])
check("brick for this arm appears, 2 looks -> stays up, 0 x Home", r.homes == 0)
check("... found within the wait", clock[0] <= duplo_bridge.DuploBridge.EMPTY_WAIT_S + 1e-6)
r = Run(looks=[[], [new_l], [], []]).pick(last, [last])
check("one-look ghost -> Home", r.homes == 1)
r = Run(looks=[[], [new_r], [new_r]]).pick(last, [last])
check("brick for the other arm -> Home", r.homes == 1)
clock[0] = 0.0
r = Run(looks=[[]]).pick(last, [last])
check("nothing comes -> Home after the wait", r.homes == 1 and abs(clock[0] - duplo_bridge.DuploBridge.EMPTY_WAIT_S) < 0.6)
r = Run(looks=[[]], EMPTY_WAIT_S=0).pick(last, [last])
check("EMPTY_WAIT_S 0 -> Home at once", r.homes == 1 and r.n_looks == 1)
r = Run(looks=[[]])
r.b._paused.set()
r.pick(last, [last])
check("paused while waiting -> Home", r.homes == 1)
r = Run(looks=[[brick("red", "L7")]]).pick(last, [last])
check("bricks still on the table (same arm) -> stays up, no waiting", r.homes == 0 and r.n_looks == 1)

print("DROP LOOK OK" if ok else "DROP LOOK FAILED")
sys.exit(0 if ok else 1)
