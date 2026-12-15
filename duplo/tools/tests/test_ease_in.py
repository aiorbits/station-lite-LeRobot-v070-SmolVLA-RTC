"""Fake arms: ease_in moves smoothly from the measured joints to the plan's first point; run() eases before each piece."""
import sys, types
from pathlib import Path
import numpy as np
sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, r"C:\intern\Lego Sorting\tools")
import duplo_container_move as mv

class Arm:
    def __init__(self, q): self.q = np.array(q, float); self.sent = []
    def get_joint_positions(self): return self.q.tolist()
    def update_joint_waypoint_chunk_with_gripper(self, wps, grips, time_sec, switch_delay_sec):
        self.sent.append((np.array(wps), time_sec)); self.q = np.array(wps[-1])
    def get_ee_pose_euler(self): return None

mv.time.sleep = lambda s: None
ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name)

r = types.SimpleNamespace(left_arm=Arm([0.0]*6), right_arm=Arm([0.0]*6))
first = [0.02, -0.01, 0, 0, 0, 0]
sent = {"left": ([first, first], [0.5, 0.5]), "right": ([[0]*6, [0]*6], [0.5, 0.5])}
secs = mv.ease_in(r, sent, log=lambda s: None)
ramp, t = r.left_arm.sent[0]
step = np.max(np.abs(np.diff(ramp, axis=0)))
check(f"eases a 0.02 rad gap over {secs:.1f} s, biggest tick {step:.4f} rad (was 0.02 in one tick)", secs >= mv.EASE_MIN_S and step < 0.002)
check("ramp starts at the measured joints and ends on the plan's first point",
      np.max(np.abs(ramp[0])) < 0.001 and np.allclose(ramp[-1], first))
check("both arms moved together", len(r.right_arm.sent) == 1)
check("no gap -> no ease", mv.ease_in(r, sent, log=lambda s: None) == 0.0)
print("EASE IN OK" if ok else "EASE IN FAILED")
