"""ONE dashboard, Cork pad | Container (7 Dec). Offline: his real session, our bridge, a fake robot and camera.
    python tests/test_switch_mode.py        (run from tools)"""
import copy
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import cv2

TOOLS = Path(__file__).resolve().parents[1]
ROOT = TOOLS.parent
sys.path.insert(0, "C:/intern/station-lite/src")
sys.path.insert(0, str(TOOLS))
import duplo_aim  # noqa: E402
import duplo_bridge  # noqa: E402
import duplo_client as dc  # noqa: E402
import duplo_panel  # noqa: E402
from v070_demo.contracts import CommandType, SafetyBudgets  # noqa: E402
from v070_demo.event_logger import DemoRunLogger  # noqa: E402
from v070_demo.session_service import SessionService  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("  ok   " if cond else "  FAIL ") + name)


PAD = cv2.imread(str(ROOT / "recog_scenes/scene_28_head.jpg"))
AWAY = cv2.imread(str(ROOT / "recog_scenes/scene_51_head.jpg"))
BOX = cv2.imread(str(sorted((ROOT / "right_colour_demos/20261204").glob("*/zc0*/colors/000000_head_camera.jpg"))[0]))
view = {"img": PAD}
CLEAR = "Clear the table: continuously pick up any wooden blocks (red, yellow, or blue) from the white grid and place them on the brown target area until the white grid is empty."


class Cam:
    def __init__(self, **kw): pass
    def start_subscriptions(self): pass
    def get_head_frame(self): return view["img"].copy(), 0
    def get_right_wrist_frame(self): return None, 0
    def get_left_wrist_frame(self): return None, 0
    def close(self): pass


HOME = [0.127, 0.0, 0.178]
pos = {"left": list(HOME), "right": list(HOME)}
robot = types.SimpleNamespace(go_home=lambda: None, **{f"{n}_arm": types.SimpleNamespace(
    get_ee_pose_euler=(lambda n=n: (pos[n], [0, 0, 0])), get_gripper_distance=lambda: 0.069) for n in pos})
down, slow = set(), threading.Event()


def health(server, ckpt):
    if server in down:
        raise OSError("refused")
    return {"checkpoint": ckpt}


def numbers():
    """Every plain number a pick uses (both modules): must come back exactly when the mode comes back."""
    out = {}
    for mod in (dc, duplo_aim):
        for k, v in vars(mod).items():
            if k.isupper() and k not in ("RUN_RESULT", "PAUSE_WAIT"):
                out[f"{mod.__name__}.{k}"] = copy.deepcopy(v) if not callable(v) else None
    return repr(out)


PADS = {"right": ("http://v:8011", "pr"), "left": ("http://v:8012", "pl")}
BOXES = {"right": ("http://v:8013", "br"), "left": ("http://v:8014", "bl")}
b = duplo_bridge.DuploBridge(motion=True, arms=PADS, box_arms=BOXES, speed=0.25, box_speed=0.3, confirm_startup_home=True,
                             confirm_exit_home=True, image_client_cls=Cam, robot_cls=lambda: robot, health_fn=health)
b.admit()
b._robot = robot
run = Path(tempfile.mkdtemp())
svc = SessionService(bridge=b, budgets=SafetyBudgets(lease_ttl_s=600.0), logger=DemoRunLogger(run))
svc.start_session("me")
me = {"client_id": "me", "lease_epoch": svc._lease_epoch}


def settle(t=15.0):
    end = time.monotonic() + t
    while svc._returning_home and time.monotonic() < end:
        time.sleep(0.02)
    return b._switch["stage"]


seen = []
dc.run_motion = lambda args, server, h, **kw: seen.append((args.arm, server, h["checkpoint"], args.speed, args.model_drop, kw["stay_up"], numbers())) or 0


def pick(cell):
    p = {"colour": "red", "shape": "2x2", "cell": cell, "grid": "right" if cell[0] == "R" else "left", "cx": 1.0, "cy": 1.0}
    obj = types.SimpleNamespace(object_id=duplo_bridge.piece_id(p), grid_cell=cell, color="red")
    b._last_pieces = {obj.object_id: p}
    k = b._start_pick(obj)
    k["thread"].join(5)
    b._pick, b._arm_up = k, None
    return seen[-1]


first = {c: pick(c) for c in ("R5", "L5")}
check("starts in cork-pad mode with the cork-pad models", first["R5"][1:5] == ("http://v:8011", "pr", 0.25, False) and first["L5"][1:5] == ("http://v:8012", "pl", 0.25, False))
check("another browser may not switch", duplo_panel.start_switch(svc, b, {"client_id": "x", "to": "container"}))
check("same mode again: refused", duplo_panel.start_switch(svc, b, {**me, "to": "pad"}))

view["img"] = BOX
check("switch accepted", duplo_panel.start_switch(svc, b, {**me, "to": "container"}) is None)
check("a second switch meanwhile: refused", duplo_panel.start_switch(svc, b, {**me, "to": "container"}))
rec = svc.submit_command(client_id="me", command_id="s1", command_type=CommandType.START_BATCH, raw_text=CLEAR, lease_epoch=me["lease_epoch"])
check(f"Start while switching: refused ({rec.reason})", rec.status.value == "REJECTED" and "progress" in rec.reason)
check(f"container in place -> {settle()}: {b._switch['title']}", b._switch["stage"] == "done" and b._switch["title"] == "Container already in place!" and b.sort_boxes)
k = {c: pick(c) for c in ("R5", "L5")}
check("container models, speed and command", k["R5"][1:6] == ("http://v:8013", "br", 0.3, True, False) and k["L5"][1:6] == ("http://v:8014", "bl", 0.3, True, False))

duplo_panel.start_switch(svc, b, {**me, "to": "pad"})
time.sleep(1.5)
check(f"back to cork pad, container still there: waits ({b._switch['text']})", b._switch["stage"] == "person" and b.sort_boxes)
view["img"] = PAD
check(f"container taken away, pad there -> {settle()}", b._switch["stage"] == "done" and not b.sort_boxes)
again = {c: pick(c) for c in ("R5", "L5")}
check("cork-pad picks after the round trip: every number as at the start", all(again[c] == first[c] for c in first))

view["img"] = AWAY
duplo_panel.start_switch(svc, b, {**me, "to": "container"})
time.sleep(1.5)
check(f"container off its mark: asks for hands, mode unchanged ({b._switch['text']})", b._switch["stage"] == "person" and not b.sort_boxes)
duplo_panel.start_switch(svc, b, {**me, "cancel": True})
check(f"Cancel -> {settle()}, still cork pad", b._switch["stage"] == "cancelled" and not b.sort_boxes and b.arms["right"][1] == "pr")
view["img"] = BOX
duplo_panel.start_switch(svc, b, {**me, "to": "container"})
duplo_panel.start_switch(svc, b, {**me, "cancel": True})
check(f"Cancel during the checks, container in place -> {settle()}, still cork pad", b._switch["stage"] == "cancelled" and not b.sort_boxes)
down.add("http://v:8014")
duplo_panel.start_switch(svc, b, {**me, "to": "container"})
check(f"a model missing -> {settle()}: {b._switch['text']}", b._switch["stage"] == "failed" and not b.sort_boxes)
down.clear()
pos["left"] = [0.4, 0.1, 0.25]
duplo_panel.start_switch(svc, b, {**me, "to": "container"})
check(f"an arm out -> {settle()}: {b._switch['text']}", b._switch["stage"] == "failed" and not b.sort_boxes)
pos["left"] = list(HOME)
svc.session_state = type(svc.session_state).RUNNING
check("during a batch: refused", duplo_panel.start_switch(svc, b, {**me, "to": "container"}))
svc.session_state = type(svc.session_state).READY
one = duplo_bridge.DuploBridge(motion=False, arms=PADS)
check("old one-mode dashboard: no button", one._mode_setup is None and duplo_panel.start_switch(svc, one, {**me, "to": "container"}))
b._map_stop.set()
print("SWITCH OK" if ok else "SWITCH FAILED")
sys.stdout.flush()
import os  # noqa: E402
os._exit(0 if ok else 1)
