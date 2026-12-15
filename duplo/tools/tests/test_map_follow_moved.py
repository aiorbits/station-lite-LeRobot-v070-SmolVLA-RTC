"""14 Dec: brick shifted (L9 -> L8) during a pick. The arm goes up ("brick moved") and the head camera looks again;
the map takes the new spot from that look and drops the old one at once. Offline, no robot.

    python tests/test_map_follow_moved.py        (run from tools)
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


L9, L8, far = brick("red", "L9", 300.0), brick("red", "L8", 318.0), brick("red", "L2", 380.0)
teal = brick("teal", "L7", 305.0)


def bridge(**attrs):
    b = duplo_bridge.DuploBridge.__new__(duplo_bridge.DuploBridge)
    b._display = {f"{q['colour']}_{q['cell']}": {"piece": dict(q), "missed": 0, "hist": []} for q in (L9, far, teal)}
    b._moved_retry = {"colour": "red", "shape": "2x2", "cx": 300.0, "cy": 200.0}     # the pick went for L9
    b._pickable = lambda p: (True, "")
    b._lock = duplo_bridge.threading.RLock()
    for k, v in attrs.items():
        setattr(b, k, v)
    return b


b = bridge()
b._map_follow_moved([L8, far, teal])
check("look after the arm went up sees red at L8: L8 in, L9 out at once", set(b._display) == {"red_L8", "red_L2", "teal_L7"})
check("L8 shows the brick from that look", b._display["red_L8"]["piece"]["cx"] == 318.0)

b = bridge()
b._map_follow_moved([far, teal])     # the moved brick not seen in this look (only the far red is)
check("brick shifted many tiles (to L2, 80 px): L2 shown (no tile limit)", "red_L2" in b._display)

b = bridge()
b._map_follow_moved([teal])
check("no red seen at all: nothing changes", set(b._display) == {"red_L9", "red_L2", "teal_L7"})

b = bridge()
b._map_follow_moved([L8, far, teal])
b._display["red_L9"] = {"piece": dict(L9), "missed": 0, "hist": []}      # pretend L9 came back
b._map_follow_moved([L8, far, teal])
check("once per moved brick (a second look does not touch the map again)", "red_L9" in b._display)

b = bridge()
b._map_follow_moved([dict(L9, cx=305.0), far, teal])
check("brick nudged inside its own cell: stays L9, no second entry", set(b._display) == {"red_L9", "red_L2", "teal_L7"})

b = bridge(MAP_FOLLOW_MOVED=False)
check("switch exists, default on", duplo_bridge.DuploBridge.MAP_FOLLOW_MOVED is True)

print("arm checked, nothing there (brick moved): that brick leaves the map at once")
b = bridge()
b._map_drop_checked(dict(L9))
check("L9 dropped, the rest stays", set(b._display) == {"red_L2", "teal_L7"})
b = bridge()
b._map_drop_checked(dict(L9, cx=302.0, cell="L8"))      # pick's look put it on a line: matched by position
check("matched by position when the cell name differs", set(b._display) == {"red_L2", "teal_L7"})
b = bridge()
b._map_drop_checked(brick("yellow", "L9", 300.0))
check("other colour: nothing dropped", set(b._display) == {"red_L9", "red_L2", "teal_L7"})
b = bridge()
b._map_drop_checked(dict(L9))
b._map_follow_moved([brick("red", "M3", 343.0), far, teal])
check("then the next look shows the new spot (M3): L9 gone, M3 in", set(b._display) == {"red_M3", "red_L2", "teal_L7"})
b = bridge()
b._map_drop_checked(dict(L9))
b._map_follow_moved([brick("red", "M3", 343.0), far, teal])
b._moved_retry = {"colour": "red", "shape": "2x2", "cx": 343.0, "cy": 200.0}      # shifted AGAIN during the retry
b._map_drop_checked(brick("red", "M3", 343.0))
b._map_follow_moved([brick("red", "M5", 360.0, ), far, teal])
check("second shift: still ONE red for it (M5), never 3", set(b._display) == {"red_M5", "red_L2", "teal_L7"})
check("switch exists, default on", duplo_bridge.DuploBridge.MAP_DROP_CHECKED is True)

print("MAP FOLLOW MOVED OK" if ok else "MAP FOLLOW MOVED FAILED")
sys.exit(0 if ok else 1)
