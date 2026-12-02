r"""MOVED-LOOP test (2 Dec, run 141155: one red plate, 10x "moved 69 mm", never picked). The brick sits
69 mm from its cell centre and stays there; the head camera keeps saying the same cell.
  mode "same":   the wrist sees it at the same spot each time -> 2 readings -> the next try goes where the WRIST
                 saw it -> picked and placed.
  mode "jitter": every reading is somewhere else (the cameras never agree) -> after 3 "moved" rounds the brick
                 is skipped (no endless loop).

    python tests	est_moved_loop.py 4 same|jitter        (run from tools\)
"""
import csv
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, str(TOOLS))
ROOT = Path(r"C:\intern\Lumos Stationlite\duplo_demos")
rows = list(csv.DictReader(open(ROOT / "duplo_manifest.csv", encoding="utf-8-sig")))
row = rows[int(sys.argv[1]) if len(sys.argv) > 1 else 4]
ep = ROOT / row["relative_path"]
frames = json.load(open(ep / "data.json"))["data"]
P = np.array([f["actions"]["right_arm"]["pose"] for f in frames], float)
G = int(np.where(P[:, 6] < 0.04)[0][0])
HEAD_FIRST = cv2.imread(str(ep / frames[0]["colors"]["head_camera"]))
HEAD_LAST = cv2.imread(str(ep / frames[-1]["colors"]["head_camera"]))
STATE = {"placed": False}
SENDS = []
CUR = [int(np.where(np.abs(P[:, :3] - P[0, :3]).max(1) > 0.01)[0][0])]


def nearest(pose, after_grasp):
    lo = max(CUR[0], G) if after_grasp else CUR[0]
    hi = len(P) if after_grasp else G
    rng = range(lo, min(hi, lo + 120))
    i = min(rng, key=lambda i: np.linalg.norm(P[i, :3] - pose[:3])) if len(rng) else lo
    CUR[0] = i
    return i


class Arm:
    def __init__(self):
        self.pose = P[0, :6].copy(); self.grip = 0.0688; self.q = np.zeros(6)
    def get_joint_positions(self): return self.q.tolist()
    def get_gripper_distance(self): return self.grip
    def get_ee_pose_euler(self): return self.pose[:3].tolist(), self.pose[3:6].tolist()
    def update_joint_waypoint_chunk_with_gripper(self, wps, grips, time_sec, switch_delay_sec):
        SENDS.append(time.monotonic())
        last = np.asarray(wps[-1], float)
        self.pose = last.copy() if (last.shape == (6,) and abs(last[2]) > 0.05) else P[5, :6].copy()
        self.q = np.full(6, 0.3)
        was_closed = self.grip < 0.04
        self.grip = float(grips[-1]) * 0.085
        if self.grip < 0.01:
            self.grip = 0.030
        if was_closed and self.grip > 0.06:          # released: the next pick replays the demo again
            STATE["placed"] = True
            CUR[0] = int(np.where(np.abs(P[:, :3] - P[0, :3]).max(1) > 0.01)[0][0])


arm = Arm()


class Robot:
    def __init__(self):
        self.right_arm = arm; self.left_arm = Arm()
    def go_home(self):
        print("  (fake) go_home", flush=True)
        arm.q = np.zeros(6); arm.pose = P[0, :6].copy()
        STATE["placed"] = arm.grip > 0.05
    def disconnect(self): pass


class Images:
    def __init__(self, **kw): pass
    def start_subscriptions(self): pass
    def get_head_frame(self):
        if STATE["placed"] and STATE.get("looks_after", 0) >= 1:   # one look sees the pad, then a new piece
            STATE["placed"] = False; STATE["looks_after"] = 0
            return HEAD_LAST.copy(), 0
        if STATE["placed"]:
            STATE["looks_after"] = STATE.get("looks_after", 0) + 1
            return HEAD_LAST.copy(), 0
        return HEAD_FIRST.copy(), 0
    def get_right_wrist_frame(self):
        i = nearest(arm.pose, arm.grip < 0.04)
        return cv2.imread(str(ep / frames[i]["colors"]["right_wrist_camera"])), 0
    def get_left_wrist_frame(self): return None, 0
    def close(self): pass


import builtins
import types
for name, attrs in {"teleimager": {}, "teleimager.image_client": {"ImageClient": Images},
                    "xr_teleoperate2": {}, "xr_teleoperate2.robot_control": {},
                    "xr_teleoperate2.robot_control.robot_dual_touch": {"DualTouchRobot": Robot}}.items():
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m
_real_sleep = time.sleep
import duplo_client as dc  # noqa: E402
dc.time.sleep = lambda s: None          # the client's waits; the test loop below keeps real sleeps
dc.time = types.SimpleNamespace(**{k: getattr(time, k) for k in dir(time) if not k.startswith("_")})
dc.time.sleep = lambda s: None
dc.unfold_from_home = lambda a, s: a.update_joint_waypoint_chunk_with_gripper([[0] * 6], [0.94], s, 0)
dc.check_right_targets = lambda a, acts, *x, **k: ([list(r[:6]) for r in np.asarray(acts)],
                                                    [float(r[6]) / 0.085 for r in np.asarray(acts)])


def fake_predict(server, payload, health, seed_mode="fixed"):
    _real_sleep(0.35)                      # like the real server: picks take seconds, so a switch can arrive
    i = nearest(arm.pose, arm.grip < 0.04)
    out = P[np.clip(np.arange(i, i + 50), 0, len(P) - 1)].copy()
    out[0, :3] = arm.pose[:3]
    return out


dc.predict = fake_predict
dc.smooth_joint_waypoints = lambda w, **k: w            # fake waypoints are poses, not joints
dc.validate_post_smoothing_waypoints = lambda *a, **k: None
dc.evaluate_exit_home_safety = lambda **k: {"home_permitted": True, "suppress_reasons": []}
builtins.input = lambda prompt: (print(prompt + "home"), "home")[1]
import duplo_aim  # noqa: E402
MODE = sys.argv[2] if len(sys.argv) > 2 else "same"
_calls = {"n": 0}
OFFSET = np.array([0.069, 0.0])                       # brick really sits here, relative to its cell centre
_real_solve = duplo_aim.solve_aim
def _fake_solve(pose6, *a, **k):
    r = _real_solve(pose6, *a, **k)
    cell_xy = np.asarray(duplo_aim.CELL_GRASP_XY_TAUGHT[row["cell"]])
    true = cell_xy + OFFSET
    if MODE == "jitter":
        true = true + np.array([0.0, 0.035 * (_calls["n"] % 3)])   # a different spot at every look
    d = true - np.asarray(pose6[:2])
    return dict(r, dx=float(d[0]), dy=float(d[1]))
_real_tas = dc.teacher_approach_segment
def _fake_tas(*a, **k):
    try:
        return _real_tas(*a, **k)
    except dc._Moved:
        _calls["n"] += 1
        raise
dc.teacher_approach_segment = _fake_tas
if MODE != "wrist":
    dc.wrist_same_colour_bricks = lambda frame, colour: (2, False)    # a same-colour neighbour is in view
duplo_aim.solve_aim = _fake_solve
duplo_aim.CELL_GRASP_XY_TAUGHT = dict(duplo_aim.CELL_GRASP_XY)
import duplo_bridge  # noqa: E402
duplo_bridge.time.sleep = lambda s: None
import duplo_panel  # noqa: E402

PORT = 8193
health = lambda s, c: {"checkpoint": c, "gpu": "fake", "task": dc.TASK, "seed_base": 42}
t = threading.Thread(target=duplo_panel.main, kwargs={
    "argv": ["--mode", "live", "--port", str(PORT), "--right-server", "http://x:8011", "--right-checkpoint", "ck",
             "--confirm-startup-home", "--confirm-exit-home", "--speed", "0.25", "--max-attempts", "5", "--run-dir",
             str(Path.home() / "AppData/Local/Temp/duplo_panel_live_test")],
    "image_client_cls": Images, "robot_cls": Robot, "health_fn": health}, daemon=True)
t.start()
_real_sleep(1.5)


def api(path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


print("demo:", row["piece"], row["cell"], row["direction_deg"])
cid = "test_client"
api("/api/session/start", {"client_id": cid, "scene_id": "scene_clear_table"})
epoch = api(f"/api/snapshot?client_id={cid}").get("lease_epoch")
rec = api("/api/command", {"client_id": cid, "command_type": "START_BATCH", "scene_id": "scene_clear_table",
                           "lease_epoch": epoch, "raw_text": "Clear the table: continuously pick up any wooden blocks "
                           "(red, yellow, or blue) from the white grid and place them on the brown target area until the white grid is empty."})
print("START_BATCH:", rec.get("status"), rec.get("reason"))


seen = []
for k in range(500):
    api("/api/heartbeat", {"client_id": cid, "lease_epoch": epoch})
    snap = api(f"/api/snapshot?client_id={cid}")
    for o in snap.get("objects") or []:
        key = (o["object_id"], o["status"])
        if key not in seen:
            seen.append(key); print(f"  >> {o['object_id']}: {o['status']} {o.get('rejection_reason') or ''}", flush=True)
    for e in snap.get("events") or []:
        if e.get("kind") in ("EMPTY_GRASP_RECOVERED_FOR_RETRY", "PLACED_CONFIRMED") and ("ev", e.get("seq")) not in seen:
            seen.append(("ev", e.get("seq"))); print("  >> EVENT", e["kind"], e.get("object_id"), flush=True)
    if any(isinstance(s, str) and s.startswith("PLACED") for _, s in seen):
        break
    if snap.get("session_state") != "RUNNING" and k > 3:
        break
    if _calls["n"] > 6:                                  # the old endless loop
        print("  >> LOOP: more than 6 moved readings", flush=True)
        break
    _real_sleep(0.3)
placed = any(isinstance(s, str) and s.startswith("PLACED") for _, s in seen)
print("END:", snap.get("session_state"), "| moved readings:", _calls["n"], "| placed:", placed)
api("/api/command", {"client_id": cid, "command_type": "CLOSE_SESSION", "lease_epoch": epoch})
_real_sleep(1.0)
