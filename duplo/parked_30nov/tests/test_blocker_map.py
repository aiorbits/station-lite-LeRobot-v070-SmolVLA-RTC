"""BLOCKER + LIVE MAP test (30 Nov), no robot: the real head-camera brick positions of run duplo_panel_094532
(map_debug/001_094626.json). 1) yellow 2x4 R1 blocked by a teal brick -> its blocker is the teal 1x2 in R4
(not the teal 2x2 in M1), the teal R4 goes first, the yellow keeps waiting after an unrelated place, and may be
tried again once the teal R4 is gone (not while an arm hides R4). 2) the map: while the right hand is over R1,
cells near it stay as they are and a brick moved on the left grid shows on the map.

    python tests\\test_blocker_map.py        (run from tools\\)
"""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, str(TOOLS))
import duplo_client as dc  # noqa: E402
import duplo_bridge  # noqa: E402
from duplo_bridge import DuploBridge, clearances, piece_id, ROOM_NONE_M  # noqa: E402

LOOK = [  # run 094532, 09:46:26 (colour, shape, cell, angle, cx, cy)
    ("yellow", "2x2", "L3", 45, 305.7, 224.8), ("teal", "2x2", "M1", 0, 316.6, 217.5),
    ("red", "plate", "M2", 0, 328.6, 215.6), ("red", "plate", "M3", 0, 324.2, 248.7),
    ("yellow", "2x4", "R1", 90, 339.4, 226.3), ("teal", "1x2", "R4", 45, 335.2, 243.5)]
GRID = {"L": "left", "M": "middle", "R": "right"}


def look(rows):
    return [{"colour": c, "shape": s, "cell": cell, "angle_deg": a, "cx": x, "cy": y, "grid": GRID[cell[0]],
             "px": 150, "confidence": "high"} for c, s, cell, a, x, y in rows]


class Arm:
    def __init__(self, xyz): self.xyz = list(xyz)
    def get_ee_pose_euler(self): return self.xyz, [0.0, 0.0, 0.0]


class Robot:
    def __init__(self, right, left): self.right_arm, self.left_arm = Arm(right), Arm(left)


ok = True
def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("OK   " if cond else "FAIL ") + name, flush=True)


b = DuploBridge(motion=False, arms={"right": ("http://x", "ck"), "left": ("http://y", "ck")})
table = look(LOOK)
b._table_all = list(table)
yellow = next(p for p in table if p["cell"] == "R1")

# 1) the yellow 2x4 R1 pick: finger check saw teal
dc.RUN_RESULT.clear(); dc.RUN_RESULT["finger_check"] = {"colours": ["teal"], "action": "skip"}
blocker = b._blocker_of(yellow)
check(f"blocker of yellow R1 is the teal in R4 (got {blocker and blocker['cell']})", blocker and blocker["cell"] == "R4")
b._crowded.append({"colour": "yellow", "cell": "R1", "cx": yellow["cx"], "cy": yellow["cy"], "blocker": blocker})

room = clearances(table)
b._update_blockers(table, room)
check("teal R4 goes first (most room)", room["teal_1x2_R4"] == ROOM_NONE_M and max(room, key=room.get) == "teal_1x2_R4")
check("yellow R1 still waiting", b._is_crowded(yellow))

# an unrelated brick (yellow 2x2 L3) is placed: the yellow R1 keeps waiting (before: everything was retried)
t2 = look([r for r in LOOK if r[2] != "L3"])
b._update_blockers(t2, clearances(t2))
check("after an unrelated place the yellow R1 still waits", b._is_crowded(yellow) and len(b._crowded) == 1)

# teal R4 not seen because the right hand hovers over R4: not 'gone'
b.motion = True
r4 = duplo_bridge.duplo_aim.RIGHT_PROFILE["cell_grasp_xy"]["R4"]
far_left = duplo_bridge.duplo_aim.LEFT_PROFILE["cell_grasp_xy"]["L9"]
b._robot = Robot([r4[0], r4[1], 0.23], [far_left[0] + 0.3, far_left[1], 0.4])
t3 = look([r for r in LOOK if r[2] not in ("L3", "R4")])
b._update_blockers(t3, clearances(t3))
check("teal R4 hidden under the arm: the yellow R1 still waits", len(b._crowded) == 1)

# teal R4 picked (arm away): the yellow may be tried again
b._robot = Robot([5.0, 5.0, 0.5], [5.0, 5.0, 0.5])
b._update_blockers(t3, clearances(t3))
check("teal R4 gone: the yellow R1 may be tried again", len(b._crowded) == 0)

# 2) live map: right hand over R1; the left yellow 2x2 is moved from L3 to L6 meanwhile
b2 = DuploBridge(motion=True, arms={"right": ("http://x", "ck"), "left": ("http://y", "ck")})
b2._update_map(look(LOOK)); b2._update_map(look(LOOK))
r1 = duplo_bridge.duplo_aim.RIGHT_PROFILE["cell_grasp_xy"]["R1"]
b2._robot = Robot([r1[0], r1[1], 0.23], [5.0, 5.0, 0.5])
hidden = b2._hidden_cells()
print("     hidden around the right hand:", sorted(hidden))
moved = [r for r in LOOK if r[2] not in ("L3", "R1", "R4")] + [("yellow", "2x2", "L6", 45, 300.0, 240.0)]
for _ in range(10):                               # 5 s of looks; R1/R4 not seen (under the arm)
    b2._update_map(look(moved), hidden=b2._hidden_cells())
spots = set(b2._display)
check("the moved yellow shows in L6", "yellow_L6" in spots)
check("the old yellow L3 is gone from the map", "yellow_L3" not in spots)
check("yellow R1 under the hand stays on the map", "yellow_R1" in spots)
check("hidden cells include R1", "R1" in hidden)

# no robot reading -> None -> the map stays frozen (the 27 Nov rule)
b2._robot = None
check("arm position unknown -> map frozen (None)", b2._hidden_cells() is None)
print("ALL OK" if ok else "SOME FAILED")
