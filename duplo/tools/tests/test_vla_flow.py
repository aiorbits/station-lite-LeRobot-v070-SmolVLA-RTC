"""Offline run of duplo_client --aim: fake arm follows commanded poses, wrist images and model
actions come from the nearest frame of a real demo."""
import builtins, csv, json, sys, types
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, r"C:\intern\Lego Sorting\tools")
ROOT = Path(r"C:\intern\Lumos Stationlite\duplo_demos")
rows = list(csv.DictReader(open(ROOT / "duplo_manifest.csv", encoding="utf-8-sig")))
row = rows[int(sys.argv[1])]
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
        if self.grip < 0.01:
            self.grip = 0.030                            # a piece stops the fingers


CUR = [int(np.where(np.abs(P[:, :3] - P[0, :3]).max(1) > 0.01)[0][0])]
def nearest(pose, after_grasp):
    lo = max(CUR[0], G) if after_grasp else CUR[0]
    hi = len(P) if after_grasp else G
    rng = range(lo, min(hi, lo + 120))
    i = min(rng, key=lambda i: np.linalg.norm(P[i, :3] - pose[:3])) if len(rng) else lo
    CUR[0] = i
    return i


class Robot:
    def __init__(self): self.right_arm = arm
    def go_home(self): print("  (fake) go_home")
    def disconnect(self): print("  (fake) disconnect")


class Images:
    def __init__(self, **kw): pass
    def start_subscriptions(self): pass
    def get_head_frame(self): return cv2.imread(str(ep / "colors" / "000000_head_camera.jpg")), 0
    def get_right_wrist_frame(self):
        i = nearest(arm.pose, arm.grip < 0.04)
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
    i = nearest(arm.pose, arm.grip < 0.04)
    out = P[np.clip(np.arange(i, i + 50), 0, len(P) - 1)].copy()
    out[0, :3] = arm.pose[:3]
    return out
dc.predict = fake_predict
builtins.input = lambda prompt: (print(prompt + "home"), "home")[1]
print(row["checklist_row"], row["piece"], row["cell"], row["direction_deg"])
rc = dc.main(["--server", "http://x:8011", "--expected-checkpoint", "ck", "--target-color", color,
              "--confirm-clear", "--speed", "0.25", "--vla-led", "--smooth-passes", "0"] + sys.argv[2:])
print("exit code", rc)
