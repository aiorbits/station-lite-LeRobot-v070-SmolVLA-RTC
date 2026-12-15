"""14 Dec (user video 13:48): red L1 shifted to M3 while the left hand was over it; the hand followed (AIM FOLLOW) and
placed it. The map must drop L1 at once, show the brick (green) in M3, and drop M3 when it is placed. Offline.

    python tests/test_map_aim_follow.py        (run from tools)
"""
import sys
import threading
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, "C:/intern/station-lite/src")
sys.path.insert(0, str(TOOLS))
import duplo_aim  # noqa: E402
import duplo_bridge  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("  ok   " if cond else "  FAIL ") + name)


duplo_aim.set_arm("left")
L1 = {"colour": "red", "shape": "2x2", "cell": "L1", "grid": "left", "cx": 200.0, "cy": 150.0, "angle_deg": 0}
teal = {"colour": "teal", "shape": "2x4", "cell": "R5", "grid": "right", "cx": 420.0, "cy": 200.0, "angle_deg": 0}


def bridge(m3_on_map=False):
    b = duplo_bridge.DuploBridge.__new__(duplo_bridge.DuploBridge)
    b._display = {"red_L1": {"piece": dict(L1), "missed": 0, "hist": []}, "teal_R5": {"piece": dict(teal), "missed": 0, "hist": []}}
    if m3_on_map:     # the head camera already added it during the pick
        b._display["red_M3"] = {"piece": dict(L1, cell="M3", grid="middle", cx=260.0), "missed": 0, "hist": []}
    b._lock = threading.RLock()
    b._pick = {"arm": "left", "piece": dict(L1), "rc": None}
    return b


m3 = duplo_aim.CELL_GRASP_XY["M3"]
for already in (False, True):
    print(f"M3 already on the map: {already}")
    b = bridge(already)
    check("before: green border on L1", b._picking_spot() == "red_L1")
    b._map_aim_follow(xy=(m3[0] + 0.01, m3[1] - 0.01))
    check("L1 off the map at once", "red_L1" not in b._display)
    check("brick shown in M3 with the green border", "red_M3" in b._display and b._picking_spot() == "red_M3")
    check("one red brick on the map, teal untouched", sorted(b._display) == ["red_M3", "teal_R5"])
    duplo_bridge.dc.RUN_RESULT.clear()
    b._picks_done, b._pick_rows, b.run_dir = 1, [], None
    b._log_pick(type("O", (), {"object_id": "red_2x2_L1"})(), b._pick, placed=True)
    check("placed: M3 gone at once, table shows only teal", sorted(b._display) == ["teal_R5"])

print("run 140624: head camera added M1 during the pick, the hand's spot says M2")
b = bridge()
b._display["red_M1"] = {"piece": dict(L1, cell="M1", grid="middle", cx=250.0), "missed": 0, "hist": []}
b._pick["map_added"] = ["red_M1"]
m2 = duplo_aim.CELL_GRASP_XY["M2"]
b._map_aim_follow(xy=m2)
check("no second red: the map uses M1 (green), L1 gone", sorted(b._display) == ["red_M1", "teal_R5"] and b._picking_spot() == "red_M1")
print("then the hand goes up empty (aim lost / gripped nothing)")
b._map_drop_pick(b._pick, "the hand went up empty")
check("every red spot of this pick off the map, teal stays", sorted(b._display) == ["teal_R5"])
b = bridge(m3_on_map=True)
b._pick["map_added"] = ["red_M3"]
b._map_drop_pick(b._pick, "closed on nothing")
check("gripped nothing (no follow): L1 and the red added during the pick go", sorted(b._display) == ["teal_R5"])
b = bridge()
b._display["teal_M1"] = {"piece": dict(teal, cell="M1", grid="middle"), "missed": 0, "hist": []}
b._pick["map_added"] = ["teal_M1"]
b._map_drop_pick(b._pick, "closed on nothing")
check("a brick of another colour added during the pick stays", sorted(b._display) == ["teal_M1", "teal_R5"])

print("the arm's side: the client calls the map when it follows")
import duplo_client as dc  # noqa: E402
check("client has the ON_AIM_FOLLOW hook, empty by default", hasattr(dc, "ON_AIM_FOLLOW"))

print("MAP AIM FOLLOW OK" if ok else "MAP AIM FOLLOW FAILED")
sys.exit(0 if ok else 1)
