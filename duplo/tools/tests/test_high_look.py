r"""14 Dec: HIGH LOOK (duplo_container_hybrid). The code takes over once both fingertips are within 15 cm of the wall
middles, takes the hands 10 cm over the first look's wall middles, looks again from there and grips on THAT look's
middles. Replayed recordings on the URDF arms (as tests/test_hybrid.py); the second look is faked.

    python tests/test_high_look.py        (from tools)
"""
import json
import math
import os
import sys

import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_hybrid.py"), encoding="utf-8").read()
exec(compile(src[:src.index('print("1. rigid carry")')], "test_hybrid_head", "exec"))
exec(compile(src[src.index("class Arm(rm.Arm)"):src.index("placed, rows = 0, []")], "test_hybrid_setup", "exec"))

ok = True
t = takes[3]
fr = json.load(open(os.path.join(t, "data.json"), encoding="utf-8"))["data"]
look = first_look(t, fr)
start = mv.look_to_pose(look)
rec = np.array([cv.vectors(f)[1] for f in fr])
model = lambda pl: (lambda g: np.vstack([g, np.repeat(g[-1:], 50 - len(g), 0)]))(rec[args.exec_steps * pl["seq"]:args.exec_steps * pl["seq"] + 50])

for name, shift, high in (("second look sees the box 12 mm further from the robot", (0.012, 0.0, 0.0), True),
                          ("second look not seen: grip on the first look", None, True),
                          ("--no-high-look: as before", (0.012, 0.0, 0.0), False)):
    seen = {}

    def fake_look(images, first, log=print, shift=shift):
        seen["hands"] = {a: dc._pose_now(getattr(robot, f"{a}_arm")) for a in dd.ARMS}
        return first if shift is None else (first[0] + shift[0], first[1] + shift[1], first[2] + shift[2])

    hy.look_again = fake_look
    a2 = hy.argparse.Namespace(**{**vars(args), "high_look": high})
    robot = Robot()
    msgs = []
    out = hy.hybrid(robot, Images(), a2, look, start, predict_fn=model, log=msgs.append, sleep=lambda s: None)
    box = start if shift is None else (start[0] + shift[0], start[1] + shift[1], start[2] + shift[2])
    mid = max(1000 * np.linalg.norm(dd.tip_xy(a, out["held"][a]) - dd.tip_xy(a, mv.hand_pose(a, box, 0.0, (0, 0, 0))))
              for a in dd.ARMS) if out.get("held") else 1e9
    up = [m for m in msgs if m.startswith("[TAKEOVER HIGH]") or "up over the walls" in m]
    print(f"{name}: {out['result']}, grip {mid:.1f} mm from the middles of the look used")
    for m in up[:2]:
        print("    " + m[:120])
    if high:
        h = seen.get("hands", {})
        tip_up = min(float((np.asarray(h[a][:3]) + dc._rot(h[a][3:6]) @ [dd.TIP_M, 0, 0])[2]) for a in dd.ARMS) if h else 0
        cond = out["result"] == "placed" and mid < 1.0 and len(up) >= 2 and tip_up > mv.TIP_Z_M["right"] + 0.05
        print(f"    fingertips {100 * tip_up:.0f} cm up when the camera looked")
    else:
        cond = out["result"] == "placed" and not up
    ok &= cond
    print("  ok" if cond else "  FAIL")
print("HIGH LOOK OK" if ok else "HIGH LOOK FAILED")
sys.exit(0 if ok else 1)
