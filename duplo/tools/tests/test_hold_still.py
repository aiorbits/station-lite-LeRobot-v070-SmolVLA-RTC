r"""8 Dec: --hold-still on the model's REAL closing plans from the robot (7 + 8 Dec runs): the hand must not move until the
fingers are shut, and must not jump afterwards.    python tests/test_hold_still.py     (run from tools)"""
import glob, sys
import numpy as np
sys.path.insert(0, r"C:\intern\station-lite\src"); sys.path.insert(0, r"C:\intern\Lego Sorting\tools")
import duplo_client as dc

LOGS = "C:/intern/Lego Sorting/logs/"
bad = tested = 0
for f in sorted(glob.glob(LOGS + "right3_*1207*/chunk_*.npz") + glob.glob(LOGS + "duplo_panel_094413/pick_*/chunk_*.npz")
                + glob.glob(LOGS + "duplo_panel_10*/pick_*/chunk_*.npz")):
    z = np.load(f, allow_pickle=True)
    a = z["actions"].astype(float)
    c = np.flatnonzero(a[:, 6] < dc.GRIP_CLOSED_M)
    if len(z["sent"]) == 0 or z["state"][-1] < 0.065 or not len(c):      # fingers open, the plan closes them
        continue
    # held spot = what run_motion gives: the centred pose; for 094413 pick 1 the one in the log, else the plan's start
    hold = np.r_[0.324, 0.146, 0.181, a[0, 3:6]] if "094413" in f and "pick_01" in f else np.r_[a[0, :2], 0.181, a[0, 3:6]]
    for speed in (0.3, 0.4):
        seg, tail, n = dc.hold_while_closing(a, hold, 25, speed)
        full = np.vstack([seg, tail])
        side = 1000 * np.linalg.norm(full[:n, :2] - hold[:2], axis=1).max()
        turn = np.degrees(np.abs(full[:n, 3:6] - hold[3:6])).max()
        up = 1000 * (full[:n, 2].max() - hold[2])
        step = 1000 * np.linalg.norm(np.diff(full[:, :3], axis=0), axis=1).max()
        own = 1000 * np.linalg.norm(np.diff(a[:, :3], axis=0), axis=1).max()
        start = int(np.flatnonzero(full[:, 6] < dc.GRIP_CLOSED_M)[0])
        shut_s = (n - 1 - start) / dc.RATE_HZ / speed
        stays = bool(np.all(full[start:, 6] < dc.GRIP_CLOSED_M)); wait_s = start / dc.RATE_HZ / speed; was_s = c[0] / dc.RATE_HZ / speed
        ok = (side < 0.01 and turn < 0.01 and up < 0.01 and step <= max(own, 3.0) + 0.5 and shut_s >= 0.5
              and full[n - 1, 6] < 0.02 and len(full) == 50 and stays and wait_s <= 0.5 and len(seg) > n and full[:, 2].min() >= hold[2] - 0.0031)
        bad += not ok; tested += 1
        print("ok  " if ok else "FAIL", f[len(LOGS):].replace("\\", "/")[:48], f"speed {speed}: closes after {wait_s:.1f} s (plan: {was_s:.1f}), held {shut_s:.1f} s more, "
              f" biggest step {step:.1f} mm (model's own {own:.1f}), sent {len(seg)}")
off = dc.parse_args(["--server", "x", "--expected-checkpoint", "c", "--confirm-clear"])
assert off.hold_still is False
print("HOLD STILL OK" if tested and not bad else f"HOLD STILL FAILED ({bad}/{tested})")
sys.exit(0 if tested and not bad else 1)
