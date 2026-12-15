"""10 Dec: dashboard fixes. Offline, no robot.
  1. a brick put back during a pick, far from the arm, shows on the map after 3 looks; near the hand it does not;
     nothing is removed while frozen; switch off (MAP_ADD_WHILE_BUSY False) = frozen as before
  2. the result notes say what happened and what comes next
  3. a brick of the same colour + shape back on the table comes off the container list (container mode only)

    python tests/test_map_sync.py        (run from tools)
"""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, "C:/intern/station-lite/src")
sys.path.insert(0, str(TOOLS))
import duplo_aim  # noqa: E402
import duplo_bridge  # noqa: E402
import duplo_client as dc  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("  ok   " if cond else "  FAIL ") + name)


class Arm:
    def __init__(self, xy): self.xy = xy
    def get_ee_pose_euler(self): return ([self.xy[0], self.xy[1], 0.2], [0, 0, 0])


cells = dict(duplo_aim.LEFT_PROFILE["cell_grasp_xy"])
names = list(cells)
far_cell = max(names, key=lambda c: cells[c][0] ** 2 + cells[c][1] ** 2)
near_cell = min(names, key=lambda c: cells[c][0] ** 2 + cells[c][1] ** 2)


def bridge(hand_cell, sort=False):
    b = duplo_bridge.DuploBridge.__new__(duplo_bridge.DuploBridge)
    b.motion, b.arms, b.sort_boxes = True, {"left": ("x", "y")}, sort
    b._robot = type("R", (), {"left_arm": Arm(cells[hand_cell])})()
    b._display, b._busy_add, b._boxes = {}, {}, []
    return b


def piece(colour, shape, cell, cx):
    return {"colour": colour, "shape": shape, "cell": cell, "grid": "left", "cx": cx, "cy": 10.0, "angle_deg": 0}


print("1. a brick put back during a pick")
b = bridge(near_cell)
old = piece("red", "2x2", near_cell, 500.0)
b._display[f"red_{near_cell}"] = {"piece": old, "missed": 0, "hist": []}
new_far = piece("teal", "1x2", far_cell, 100.0)
new_near = piece("yellow", "2x2", near_cell, 300.0)     # by the hand: may be the arm itself
for k in range(2):
    b._add_unhidden([new_far, new_near])
check("not after 2 looks", f"teal_{far_cell}" not in b._display)
b._add_unhidden([new_far, new_near])
check(f"far brick ({far_cell}) on the map after 3 looks", f"teal_{far_cell}" in b._display)
check(f"brick near the hand ({near_cell}) not added", not any(k.startswith("yellow") for k in b._display))
check("the old brick (not seen these looks) is kept while frozen", f"red_{near_cell}" in b._display)
b2 = bridge(near_cell)
b2._add_unhidden([new_far]); b2._add_unhidden([]); b2._add_unhidden([new_far]); b2._add_unhidden([new_far])
check("looks must be in a row (a missed look starts again)", f"teal_{far_cell}" not in b2._display)
b3 = bridge(near_cell)
b3._display[f"teal_{far_cell}"] = {"piece": dict(new_far, cx=95.0), "missed": 0, "hist": []}
for k in range(4):
    b3._add_unhidden([dict(new_far, cx=105.0)])
check("a brick already on the map is not doubled", len(b3._display) == 1)
b4 = bridge(near_cell); b4._robot = None
for k in range(4):
    b4._add_unhidden([new_far])
check("no robot (mock): nothing added", not b4._display)
check("switch is there and on", duplo_bridge.DuploBridge.MAP_ADD_WHILE_BUSY is True)

print("2. result notes")
dc.RUN_RESULT.clear(); dc.RUN_RESULT["moved"] = {"shift_mm": 32.4, "cell": "L5", "seen_xy": [0, 0]}
n = duplo_bridge.DuploBridge._miss_note("brick moved", {"cell": "L5"})
print("   ", n)
check("moved: says how far, from which cell, what next", "32 mm" in n and "L5" in n and "new spot" in n)
dc.RUN_RESULT.clear(); dc.RUN_RESULT["moved"] = {"aim_lost": "no brick in view"}
n = duplo_bridge.DuploBridge._miss_note("brick moved", {"cell": "L5"})
print("   ", n)
check("aim lost: says why", "no brick in view" in n and "tries again" in n)
dc.RUN_RESULT.clear(); dc.RUN_RESULT["empty_grip"] = "VLA grasp: gripper closed on nothing"
n = duplo_bridge.DuploBridge._miss_note("closed on nothing", {"cell": "L5"})
print("   ", n)
check("closed on nothing: says what next", "closed on nothing" in n and "tries again" in n)
dc.RUN_RESULT.clear()

print("3. the container list")
b = bridge(near_cell, sort=True)
b._boxes = [{"colour": "teal", "shape": "1x2"}, {"colour": "red", "shape": "2x2"}]
b._took_out_of_box({"colour": "teal", "shape": "1x2"})
check("teal 1x2 back on the table: off the list", b._boxes == [{"colour": "red", "shape": "2x2"}])
b._took_out_of_box({"colour": "yellow", "shape": "2x4"})
check("a brick that was never in it: list unchanged", len(b._boxes) == 1)
b = bridge(near_cell, sort=False)
b._boxes = [{"colour": "teal", "shape": "1x2"}]
b._took_out_of_box({"colour": "teal", "shape": "1x2"})
check("cork-pad mode: list unchanged", len(b._boxes) == 1)
b = bridge(near_cell, sort=True); b._boxes = [{"colour": "teal", "shape": "1x2"}]
for k in range(3):
    b._add_unhidden([piece("teal", "1x2", far_cell, 100.0)])
check("added during a pick in container mode: also off the list", b._boxes == [])

print("MAP SYNC OK" if ok else "MAP SYNC FAILED")
sys.exit(0 if ok else 1)
