"""14 Dec: a brick shifted one cell (L9 -> L8): the old spot leaves the map the moment the new one is added.
Offline, no robot.

    python tests/test_map_shift.py        (run from tools)
"""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, "C:/intern/station-lite/src")
sys.path.insert(0, str(TOOLS))
import duplo_bridge  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("  ok   " if cond else "  FAIL ") + name)


def brick(colour, cell, cx, shape="2x2"):
    return {"colour": colour, "shape": shape, "cell": cell, "grid": "left", "cx": cx, "cy": 200.0, "angle_deg": 0}


def bridge(**attrs):
    b = duplo_bridge.DuploBridge.__new__(duplo_bridge.DuploBridge)
    b._display, b._map_pending, b._display_seen_once = {}, set(), False
    b.sort_boxes, b._boxes = False, []
    b._save_map_debug = lambda lost, look: None
    for k, v in attrs.items():
        setattr(b, k, v)
    return b


L9, L8 = brick("red", "L9", 300.0), brick("red", "L8", 318.0)        # one cell apart (~18 px)
far = brick("red", "L2", 380.0)                                      # another red, 80 px away
teal = brick("teal", "L7", 305.0)                                    # next to it, another colour


def run(looks, **attrs):
    b = bridge(**attrs)
    for look in looks:
        b._update_map(look)
    return set(b._display)


start = [[L9, far, teal]] * 3
check("table as it is: L9, L2, teal L7", run(start) == {"red_L9", "red_L2", "teal_L7"})
check("shift L9 -> L8: after 1 look nothing changes yet (new brick needs 2 looks)",
      run(start + [[L8, far, teal]]) == {"red_L9", "red_L2", "teal_L7"})
check("shift L9 -> L8: after 2 looks L8 shows and L9 is gone at once",
      run(start + [[L8, far, teal]] * 2) == {"red_L8", "red_L2", "teal_L7"})
check("a SECOND red put at L8 (L9 still there): both stay",
      run(start + [[L9, L8, far, teal]] * 2) == {"red_L9", "red_L8", "red_L2", "teal_L7"})
check("a red put far away while L9 is hidden: L9 not touched (too far)",
      run(start + [[brick("red", "L1", 400.0), teal]] * 2) >= {"red_L9", "red_L1"})
check("a teal put next to a hidden red L9: L9 not touched (other colour)",
      run(start + [[brick("teal", "L8", 330.0), far, teal]] * 2) >= {"red_L9", "teal_L8"})
check("switch off: L9 stays until 8 missed looks, as before",
      run(start + [[L8, far, teal]] * 2, MAP_SHIFT_REPLACE=False) == {"red_L9", "red_L8", "red_L2", "teal_L7"})
check("switch off: ... and goes after 8 missed looks",
      run(start + [[L8, far, teal]] * 8, MAP_SHIFT_REPLACE=False) == {"red_L8", "red_L2", "teal_L7"})

print("MAP SHIFT OK" if ok else "MAP SHIFT FAILED")
sys.exit(0 if ok else 1)
