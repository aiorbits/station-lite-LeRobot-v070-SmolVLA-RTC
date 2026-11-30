"""Real-time check of take_prefetch: arm moves along a straight commanded path at --speed 0.25;
observation 0.6 s before the end, server takes 0.4 s; the model plans the same straight path on."""
import sys, time, types, concurrent.futures as cf
import numpy as np
sys.path.insert(0, r"C:\intern\station-lite\src"); sys.path.insert(0, r"C:\intern\Lego Sorting\tools")
import duplo_client as dc
args = types.SimpleNamespace(speed=0.25, prefetch_lead_s=0.6, blend_overlap=8)
step_s = 1 / (dc.RATE_HZ * args.speed)
v = np.array([0.002, 0.001, -0.0005])          # 2.3 mm per model step
t0 = time.monotonic()
class Arm:
    def get_ee_pose_euler(self):
        n = (time.monotonic() - t0) / step_s
        return (np.array([0.3, 0.2, 0.22]) + n * v).tolist(), [0, 0, 0]
arm = Arm(); seg_time = 20 * step_s
time.sleep(seg_time - args.prefetch_lead_s)
t_obs = time.monotonic(); p0 = np.array(arm.get_ee_pose_euler()[0])
def server():
    time.sleep(0.4)
    a = np.zeros((50, 7)); a[:, :3] = p0 + np.arange(50)[:, None] * v; return a
ex = cf.ThreadPoolExecutor(1); fut = ex.submit(server)
time.sleep(max(0, seg_time - (time.monotonic() - t0) - dc.PREFETCH_SEND_EARLY_S))
acts, _ = dc.take_prefetch((fut, {"state": []}, t_obs, None), arm, args, 1)
print("expected skip about", round((args.prefetch_lead_s - dc.PREFETCH_SEND_EARLY_S) / step_s, 1), "steps")
