r"""Laptop test (9 Dec): --remember-mark and the look-again-and-correct loop of duplo_container_move. No robot, no camera.

    python tests/test_container_fix.py      (run from tools)
"""
import math, sys, tempfile, types
from pathlib import Path
import numpy as np
sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, r"C:\intern\Lego Sorting\tools")
import duplo_container as dcon
import duplo_container_move as mv

mv.time.sleep = lambda s: None
mv.MARK_FILE = Path(tempfile.mkdtemp()) / "container_mark.json"
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


def o(du=0.0, dv=0.0, turn=0.0):                      # one outline, offsets from HOME in px / deg
    return {"u": dcon.HOME_U + du, "v": dcon.HOME_V + dv, "long": 125.0, "short": 54.0,
            "turn": dcon.HOME_TURN_DEG + turn, "area": 6800.0}


SEEN = []                                             # each _outlines call takes the next scene
mv._outlines = lambda images, n=5: [SEEN[0]] * n if len(SEEN) == 1 else [SEEN.pop(0)] * n
MOVES = []
mv.find_plan = lambda robot, s, g, slow, smooth=True: ([("fake", 1.0, (s, g), None)], (0, 0, 0))
mv.run = lambda robot, plan, log=print, rec=None: MOVES.append(plan[0][2])
mv.dc.ask = lambda prompt, allowed: (_ for _ in ()).throw(RuntimeError("asked a person: " + prompt))
mv._save_log = lambda *a: None
mv.unfold_both = lambda robot: None
mv.wait_still = lambda robot: 0.0


class Robot:
    homes = 0
    def go_home(self): Robot.homes += 1


sys.modules["xr_teleoperate2"] = types.ModuleType("x")
sys.modules["xr_teleoperate2.robot_control"] = types.ModuleType("x")
m = types.ModuleType("x"); m.DualTouchRobot = Robot; sys.modules["xr_teleoperate2.robot_control.robot_dual_touch"] = m
mv.input = lambda prompt: "go"
import builtins; builtins.input = lambda prompt: "go"
args = types.SimpleNamespace(to="mark", check=False, slow=2.0, no_smooth=False, fixes=1, log_dir="")

# 1. no file: the goal is the recordings' mark
check("no file -> goal = recordings' mark", np.allclose(mv.goal_pose("mark"), mv._cam_to_world(np.zeros(2), 0.0)))
# 2. remember: marking 4 px right, 2 px closer, slanted 1.5 deg
SEEN[:] = [o(4, 2, 1.5)]
check("remember returns 0", mv._remember(None) == 0)
g = mv.goal_pose("mark")
want = mv.look_to_pose({"dx_mm": 12.0, "dy_mm": 6.0, "turn_deg": 1.5})
check(f"remembered goal used (x {g[0]:.4f} y {g[1]:.4f} turn {math.degrees(g[2]):.2f})", np.allclose(g, want, atol=1e-6))
# 3. already on the remembered marking: nothing moves
SEEN[:] = [o(5, 2, 1.0)]
MOVES.clear()
check("on the remembered marking -> 0, nothing moved", mv._move(args, None) == 0 and not MOVES)
# 4. off by 15 cm, lands slanted 4 deg, the correction brings it in
SEEN[:] = [o(-50, 0, 0), o(4, 2, 5.5), o(4, 3, 1.8)]
MOVES.clear()
r = mv._move(args, None)
check(f"move + 1 correction -> 0 (moves {len(MOVES)})", r == 0 and len(MOVES) == 2)
check("the correction starts from where it landed", np.allclose(MOVES[1][0], mv.look_to_pose(
    {"dx_mm": 12.0, "dy_mm": 6.0, "turn_deg": 5.5}), atol=1e-6))
# 5. still slanted after the correction: asks a person (2)
SEEN[:] = [o(-50, 0, 0), o(4, 2, 5.5), o(4, 2, 5.0)]
MOVES.clear()
check("still off after 1 correction -> 2 (a person)", mv._move(args, None) == 2 and len(MOVES) == 2)
# 6. --fixes 0
SEEN[:] = [o(-50, 0, 0), o(4, 2, 5.5)]
MOVES.clear()
args.fixes = 0
check("--fixes 0 -> one move only", mv._move(args, None) == 2 and len(MOVES) == 1)
# 7. camera misses the container while remembering -> nothing saved
before = mv.MARK_FILE.read_text()
SEEN[:] = [None]
check("blocked view -> nothing saved", mv._remember(None) == 1 and mv.MARK_FILE.read_text() == before)
print("CONTAINER FIX OK" if ok else "CONTAINER FIX FAILED")
sys.exit(0 if ok else 1)
