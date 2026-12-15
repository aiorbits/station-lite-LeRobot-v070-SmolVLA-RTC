r"""right3 offline test (7 Dec 2026): test_model_drop.py for the RIGHT arm, the full combined command, replaying one of
the 90 right colour takes. Pass = the run ends by itself and the brick is let go high, within 3 cm of the take's own drop.

    python tests/test_model_drop_right.py <take 1-90: 1-30 yellow, 31-60 teal, 61-90 red>     (run from tools)
"""
import builtins, csv, json, sys, types
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, r"C:\intern\Lego Sorting\tools")
ROOT = Path("C:/intern/Lego Sorting/right_colour_demos")
rows = list(csv.DictReader(open(ROOT / "right_colour_manifest.csv", encoding="utf-8-sig")))
row = rows[int(sys.argv[1]) - 1]
ep = ROOT / row["relative_path"]
frames = json.load(open(ep / "data.json"))["data"]
P = np.array([f["actions"]["right_arm"]["pose"] for f in frames], float)
G = int(np.where(P[:, 6] < 0.04)[0][0])
color = {"yellow": "yellow", "teal": "blue", "red": "red"}[row["piece"].split("_")[0]]


class Arm:
    def __init__(self):
        self.pose = P[0, :6].copy(); self.grip = 0.0688; self.q = np.zeros(6)
    def get_joint_positions(self): return self.q.tolist()
    def get_gripper_distance(self): return self.grip
    def get_ee_pose_euler(self): return self.pose[:3].tolist(), self.pose[3:6].tolist()
    def update_joint_waypoint_chunk_with_gripper(self, wps, grips, time_sec, switch_delay_sec):
        last = np.asarray(wps[-1], float)
        if last.shape == (6,) and abs(last[2]) > 0.05:   # fake waypoints carry the pose itself
            self.pose = last.copy()
        else:                                            # unfold (joint move): jump to demo start
            self.pose = P[5, :6].copy()
        self.q = np.zeros(6)
        self.grip = float(grips[-1]) * 0.085
        if self.grip < (WIDE or 0.01):
            self.grip = WIDE or 0.030                    # a piece stops the fingers
        if self.grip < (0.06 if WIDE else 0.04):
            GRASPED[0] = True                            # the replay never goes back before the grasp


GRASPED = [False]
WIDE = 0.052 if "--wide" in sys.argv else None    # 8 Dec: a 2x4 held by its short ends; 'lifted' must be sent
CUR = [int(np.where(np.abs(P[:, :3] - P[0, :3]).max(1) > 0.01)[0][0])]
def nearest(pose, after_grasp):
    lo = max(CUR[0], G) if after_grasp else CUR[0]
    hi = len(P) if after_grasp else G
    rng = range(lo, min(hi, lo + 120))
    i = min(rng, key=lambda i: np.linalg.norm(P[i, :3] - pose[:3])) if len(rng) else lo
    CUR[0] = i
    return i


class Robot:
    def __init__(self): self.right_arm = arm; self.left_arm = Arm()
    def go_home(self): print("  (fake) go_home")
    def disconnect(self): print("  (fake) disconnect")


class Images:
    def __init__(self, **kw): pass
    def start_subscriptions(self): pass
    def get_head_frame(self): return cv2.imread(str(ep / "colors" / "000000_head_camera.jpg")), 0
    def get_right_wrist_frame(self):
        i = nearest(arm.pose, GRASPED[0])
        return cv2.imread(str(ep / frames[i]["colors"]["right_wrist_camera"])), 0
    def close(self): pass


arm = Arm()
for name, attrs in {"teleimager": {}, "teleimager.image_client": {"ImageClient": Images},
                    "xr_teleoperate2": {}, "xr_teleoperate2.robot_control": {},
                    "xr_teleoperate2.robot_control.robot_dual_touch": {"DualTouchRobot": Robot}}.items():
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m
import time; time.sleep = lambda s: None
import build_grasp_replay_cases as g
_d = g.detect_high_cam_grid_target
g.detect_high_cam_grid_target = lambda img, **kw: _d(img, min_area=30.0, max_area=450.0, **kw)
import duplo_client as dc
dc.validate_right7_health = lambda s, c: {"checkpoint": c, "gpu": "fake", "task": dc.TASK, "seed_base": 42}
dc.unfold_from_home = lambda a, s: a.update_joint_waypoint_chunk_with_gripper([[0] * 6], [0.94], s, 0)


def fake_check(arm_, acts, *a, **k):
    acts = np.asarray(acts)
    return [list(x[:6]) for x in acts], [float(x[6]) / 0.085 for x in acts]
dc.check_right_targets = fake_check


def fake_predict(server, payload, health, seed_mode="fixed"):
    i = nearest(arm.pose, GRASPED[0])
    out = P[np.clip(np.arange(i, i + 50), 0, len(P) - 1)].copy()
    out[0, :3] = arm.pose[:3]
    return out
dc.predict = fake_predict
builtins.input = lambda prompt: (print(prompt + "home"), "home")[1]
if "--from-box" in sys.argv:                 # 7 Dec, skip Home: start over the red box after a drop, stay up at the end
    sys.argv.remove("--from-box")
    arm.pose = np.array([0.44, 0.331, 0.286, -0.024, 0.713, 0.946])
    CUR[0] = max(CUR[0], G - 60)
    _run = dc.run_motion
    dc.run_motion = lambda *a, **k: _run(*a, **{**k, "from_home": False, "stay_up": lambda: True})
if "--blocked" in sys.argv:                  # 8 Dec: a neighbour in the fingers' way: up and Home, never over the container
    sys.argv.remove("--blocked")
    import duplo_aim
    duplo_aim.finger_path_blocked = lambda *a, **k: {"blocked": True, "sides": {"-": 99.0, "+": 0.0}, "colours": ["red"],
                                                     "turned_free": False, "turned_sides": {}}
    seen, _upd, homes, _home = [], arm.update_joint_waypoint_chunk_with_gripper, [], Robot.go_home
    def _log(wps, grips, time_sec, switch_delay_sec):
        seen.extend(np.asarray(w, float)[:3] for w in wps if abs(np.asarray(w, float)[2]) > 0.05)
        _upd(wps, grips, time_sec, switch_delay_sec)
    arm.update_joint_waypoint_chunk_with_gripper = _log
    Robot.go_home = lambda self: (homes.append(1), _home(self))
    dc.main(["--server", "http://x:8011", "--expected-checkpoint", "ck", "--target-color", color, "--confirm-clear",
             "--confirm-exit-home", "--speed", "0.3", "--vla-led", "--smooth-passes", "0", "--arm", "right", "--model-drop",
             "--colour-sentence", "--model-close", "--no-code-takeoff", "--max-approach-chunks", "14", "--blend-overlap", "12",
             "--exec-steps", "25", "--no-lift-first", "--rise-after-drop", "--hold-still"])
    far = max(p[0] for p in seen)
    ok = dc.RUN_RESULT.get("finger_check", {}).get("blocked") and homes and arm.pose[2] >= 0.297 and not GRASPED[0] and far < 0.385
    print(f"furthest forward {far:.3f} m, ended at z={arm.pose[2]:.3f}, gripped: {GRASPED[0]}, Home: {bool(homes)}")
    print("BLOCKED OK" if ok else "BLOCKED FAILED"); sys.exit(0 if ok else 1)
EVENTS = []
if WIDE:
    sys.argv.remove("--wide")
    _run2 = dc.run_motion
    dc.run_motion = lambda *a, **k: _run2(*a, **{**k, "hook": lambda ev, **i: (EVENTS.append(ev) if ev not in EVENTS else None, False)[1]})
print("take", row["checklist_row"], row["piece"], row["cell"], row["direction_deg"])
rc = dc.main(["--server", "http://x:8011", "--expected-checkpoint", "ck", "--target-color", color,
              "--confirm-clear", "--speed", "0.25", "--vla-led", "--smooth-passes", "0",
              "--arm", "right", "--model-drop", "--colour-sentence", "--model-close",
              "--no-code-takeoff", "--max-approach-chunks", "14", "--blend-overlap", "12", "--exec-steps", "25"] + sys.argv[2:])
print("exit code", rc)
if WIDE:
    print("grip mode", (dc.RUN_RESULT.get("vla_grasp") or {}).get("grip_mode"), "| messages to the dashboard:", EVENTS)
    print("WIDE OK" if rc == 0 and "lifted" in EVENTS and "grasped" in EVENTS else "WIDE FAILED"); sys.exit(0)
print("model drop at", dc.RUN_RESULT.get("model_drop_xyz"))
want = P[G + int(np.where(P[G:, 6] > 0.06)[0][0]), :3]
got = dc.RUN_RESULT.get("model_drop_xyz")
print("demo drop at", np.round(want, 3).tolist(), "off by mm (x, y):",
      None if got is None else np.round(1000 * (np.array(got) - want)[:2]).tolist())
ok = rc == 0 and got is not None and np.linalg.norm(np.array(got)[:2] - want[:2]) < 0.03 and dc.RUN_RESULT.get("model_drop_xyz") is not None and dc.RUN_RESULT["model_drop_xyz"][2] > 0.22
print("MODEL DROP OK" if ok else "MODEL DROP FAILED")
sys.exit(0 if ok else 1)
