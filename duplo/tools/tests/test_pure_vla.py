r"""PURE-VLA runner test (2 Dec 2026), offline: a fake arm + a fake model that replays one of the 30 left
yellow-slice demos chunk by chunk. Checks: the demo runs start to finish with NO guard stop (the slice box
fits the demos), close and release are seen, the run finishes after the release, and a chunk pushed out of
the box stops the arm instead of being corrected.

    python tests\test_pure_vla.py            (run from tools\; replays takes 1, 14, 29 + the stop case)
"""
import builtins
import json
import sys
import types
import time
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, str(TOOLS))
ROOT = TOOLS.parent / "yellow_slice_left_demos"
TAKES = sorted((ROOT / "20261201" / "task_duplo_yellow_middle_left").iterdir())

import duplo_client as dc  # noqa: E402
import pure_vla_client as pv  # noqa: E402

dc.time = types.SimpleNamespace(**{k: getattr(time, k) for k in dir(time) if not k.startswith("_")})
dc.time.sleep = lambda s: None
def fake_check(a, acts, *x, **k):
    acts = np.asarray(acts)
    if (acts[:, 6] < 0).any():                       # like the teacher's check: gripper_ok=False
        raise ValueError("Rejected right-arm chunk: gripper below 0")
    return [list(r[:6]) for r in acts], [float(r[6]) / 0.085 for r in acts]


dc.check_right_targets = fake_check
dc.wait_frame = lambda get: get()
dc._save_wrist_photo = lambda args, name, frame: SAVED.append(name)
SAVED = []
dc.evaluate_exit_home_safety = lambda **k: {"home_permitted": True, "suppress_reasons": []}
builtins.input = lambda prompt: (print(prompt + "home"), "home")[1]


def run_take(take_no, push_out_at=None):
    frames = json.loads((TAKES[take_no - 1] / "data.json").read_text(encoding="utf-8"))["data"]
    P = np.array([f["actions"]["left_arm"]["pose"] for f in frames], float)
    start = int(np.where(np.abs(P[:, :3] - P[0, :3]).max(1) > 0.01)[0][0])
    cur = {"i": start, "calls": 0}

    class Arm:
        def __init__(self):
            self.pose = P[start, :6].copy(); self.grip = float(P[start, 6])
        def get_joint_positions(self): return [0.0] * 6
        def get_gripper_distance(self): return self.grip
        def get_ee_pose_euler(self): return self.pose[:3].tolist(), self.pose[3:6].tolist()
        def update_joint_waypoint_chunk_with_gripper(self, wps, grips, time_sec, switch_delay_sec):
            self.pose = np.asarray(wps[-1], float); self.grip = float(grips[-1]) * 0.085
            cur["i"] = min(cur["i"] + len(wps), len(P) - 1)

    arm = Arm()

    class Robot:
        left_arm = arm
        right_arm = Arm()
        def go_home(self): print("  (fake) go_home")
        def disconnect(self): pass

    dc.unfold_from_home = lambda a, s: None
    dc.observe = lambda a, ic, session, seq, args: {"state": [0.0] * 7, "seq": seq}

    def fake_predict(server, payload, health, seed_mode="fixed"):
        cur["calls"] += 1
        i = cur["i"]
        chunk = P[i:i + 50]
        chunk = np.vstack([chunk, np.repeat(chunk[-1:], 50 - len(chunk), axis=0)]).copy()
        chunk[chunk[:, 6] < 0.01, 6] = -0.0003          # the real model's close command (2 Dec logs)
        if push_out_at is not None and cur["calls"] == push_out_at:
            chunk = chunk.copy(); chunk[:, 2] += 0.2            # 20 cm too high: must stop, not be fixed
        return chunk

    dc.predict = fake_predict
    args = pv.parse_args(["--server", "x", "--expected-checkpoint", "ck", "--confirm-clear"])
    dc.apply_arm_config("left")
    pv.use_slice_box(args.box)
    args.log_dir = str(Path(__file__).resolve().parent / "_tmp_pure")
    ic = types.SimpleNamespace(get_head_frame=lambda: b"jpg")
    SAVED.clear()
    rc = pv.run(args, "x", {"checkpoint": "ck"}, robot=Robot(), image_client=ic)
    print(f"  head photos: {SAVED}")
    assert SAVED == ["head_start.jpg", "head_end.jpg"], SAVED
    return rc


ok = True
for take in (1, 14, 29):
    print(f"\n=== take {take} (replayed as the model) ===")
    rc = run_take(take)
    print(f"--> exit {rc}")
    ok &= rc == 0
print("\n=== take 1, chunk 3 pushed 20 cm up (guard must STOP) ===")
rc = run_take(1, push_out_at=3)
print(f"--> exit {rc}")
ok &= rc == 1
print("\nALL OK" if ok else "\nFAILED")
sys.exit(0 if ok else 1)
