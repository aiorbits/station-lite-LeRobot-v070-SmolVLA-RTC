"""14 Dec: the brick is shifted while the hand centres over it. The wrist SEES it 6-15 cm away: the hand moves over
it once and lines up (before: "too large to trust" -> up, Home, look again). Offline: fake wrist camera, the brick
at a known table spot, the hand goes exactly where it is told.

    python tests/test_aim_follow.py        (run from tools)
"""
import sys
import types
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, "C:/intern/station-lite/src")
sys.path.insert(0, str(TOOLS))
import duplo_aim  # noqa: E402
import duplo_client as dc  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("  ok   " if cond else "  FAIL ") + name)


class Reached(Exception):
    pass


def run(jumps, follow=True, seen=lambda k: True, wide=lambda k: False, grid=True):
    """jumps: {look number: new brick xy}. Returns (outcome, moves, looks)."""
    brick = {"xy": np.array([0.32, 0.20])}       # 2 cm off: the first look needs one centring step
    hand = {"pose": np.r_[0.30, 0.20, dc.AIM_HOVER_Z_M, 0.0, 0.0, 0.0]}
    looks, moves = [0], []

    arm = types.SimpleNamespace(get_ee_pose_euler=lambda: (hand["pose"][:3].tolist(), hand["pose"][3:6].tolist()))

    def detect(frame, colour):
        k = looks[0]
        looks[0] += 1
        if k in jumps:
            brick["xy"] = np.array(jumps[k])
        return {"area": 1000.0} if seen(k) else None

    def solve(pose, obb, force_square=None, short_end_trim_mm=0):
        d = brick["xy"] - np.asarray(pose[:2])
        return {"dx": float(d[0]), "dy": float(d[1]), "turn_deg": 0.0, "square": True, "mode": "long_sides",
                "long_axis_img_deg": 0.0, "aspect": 1.0}

    def move(arm_, args, goal, grip, secs, label):
        moves.append(label)
        if label == "down to last look":
            raise Reached()
        hand["pose"] = np.asarray(goal, float).copy()

    duplo_aim.detect_piece, duplo_aim.solve_aim = detect, solve
    duplo_aim.detect_pieces_wide = lambda f, c: [{"area": 1000.0}] if wide(looks[0] - 1) else []
    duplo_aim.on_grid = lambda xy: grid
    dc.move_cartesian, dc.wait_frame, dc.wrist_getter = move, (lambda g: None), (lambda ic: None)
    dc._save_wrist_photo = lambda *a, **k: None
    args = dc.parse_args(["--server", "http://x", "--expected-checkpoint", "ck", "--check"] + ([] if follow else ["--no-aim-follow"]))
    args.target_color = "blue"
    try:
        dc.aim_and_grasp(arm, None, args)
        return "finished", moves, looks[0]
    except Reached:
        return "lined up", moves, looks[0]
    except RuntimeError as exc:
        return str(exc), moves, looks[0]


print("1. no shift (as before)")
out, moves, _ = run({})
check("lined up, no follow", out == "lined up" and "follow the brick" not in moves)

print("2. shifted ~9 cm (one tile+) during the centring: the wrist sees it")
out, moves, n = run({1: (0.30, 0.29)})
check("follows it once and lines up (no Home)", out == "lined up" and moves.count("follow the brick") == 1)
out_old, _, _ = run({1: (0.30, 0.29)}, follow=False)
check("switch off (--no-aim-follow): 'too large to trust' as before", "too large to trust" in out_old)

print("3. shifted on the very first look")
out, moves, _ = run({0: (0.38, 0.20)})
check("follows and lines up", out == "lined up" and moves.count("follow the brick") == 1)

print("4. limits")
out, moves, _ = run({1: (0.30, 0.37)})          # 17 cm
check("more than 15 cm: up/Home as before", "too large to trust" in out and "follow the brick" not in moves)
out, moves, _ = run({1: (0.30, 0.29), 2: (0.30, 0.38)})      # shifted AGAIN right after the follow
check("shifted a second time: only one follow, then up/Home as before",
      "too large to trust" in out and moves.count("follow the brick") == 1)
out, moves, _ = run({1: (0.30, 0.29)}, seen=lambda k: k < 2)  # brick seen, followed, then not seen any more
check("not seen after the follow: 'sees no ... piece' -> up/Home as before", "sees no" in out)
out, moves, _ = run({}, seen=lambda k: False)
check("not seen at all: as before", "sees no" in out and "follow the brick" not in moves)

print("5. brick at the edge of the wrist picture (outside the small search circle)")
out, moves, _ = run({1: (0.30, 0.30)}, seen=lambda k: k != 1, wide=lambda k: k == 1)
check("found by the wide look, followed once, lined up", out == "lined up" and moves.count("follow the brick") == 1)
out, moves, _ = run({1: (0.30, 0.30)}, seen=lambda k: k != 1, wide=lambda k: k == 1, grid=False)
check("off the grid (logo / container): up/Home as before", "sees no" in out and "follow the brick" not in moves)
out, moves, _ = run({1: (0.30, 0.30)}, seen=lambda k: k != 1, wide=lambda k: k == 1, follow=False)
check("switch off: as before", "sees no" in out and "follow the brick" not in moves)

print("6. switch")
check("--no-aim-follow parses; default on", dc.parse_args(["--server", "x", "--expected-checkpoint", "c", "--check", "--no-aim-follow"]).aim_follow is False
      and dc.parse_args(["--server", "x", "--expected-checkpoint", "c", "--check"]).aim_follow is True)

print("AIM FOLLOW OK" if ok else "AIM FOLLOW FAILED")
sys.exit(0 if ok else 1)
