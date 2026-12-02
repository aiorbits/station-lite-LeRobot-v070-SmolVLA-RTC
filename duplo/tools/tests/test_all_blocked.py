r"""ALL-BLOCKED test (2 Dec, run 145418): yellow 2x2 L6 (queued first on the page) and red plate L5 touch; each
one's finger-path check sees the other, so both wait for a neighbour that never gets placed and the arm went
L6, L5, L6, L5 ... Now: when every brick on the table is waiting, the next pick (the queued brick) goes down with
the finger check off for that one pick. Offline, no robot.

    python tests\test_all_blocked.py        (run from tools\)
"""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, str(TOOLS))
import duplo_bridge  # noqa: E402

TABLE = [
    {"colour": "yellow", "shape": "2x2", "cell": "L6", "grid": "left", "angle_deg": 0, "cx": 300.0, "cy": 260.0,
     "confidence": "high"},
    {"colour": "red", "shape": "plate", "cell": "L5", "grid": "left", "angle_deg": 45, "cx": 300.0, "cy": 275.0,
     "confidence": "high"},
]


def run(all_blocked_go, crowded, queue):
    b = duplo_bridge.DuploBridge(motion=False, arms={"left": ("http://x:8012", "ck"), "right": ("http://x:8011", "ck")})
    b.all_blocked_go = all_blocked_go
    b._head_pieces = lambda: [dict(p) for p in TABLE]
    b._save_head_photo = lambda name: None
    b._crowded = [{"colour": p["colour"], "cell": p["cell"], "cx": p["cx"], "cy": p["cy"]}
                  for p in TABLE if p["cell"] in crowded]
    b._queue = list(queue)
    _, out = b.observe_scene("scene_clear_table", 0.0)
    shown = [o.object_id for o in out]
    first = next(p for p in TABLE if duplo_bridge.piece_id(p) == shown[0])
    force = b._all_blocked and b._is_crowded(first)
    fc = b._pick_args("left", first["colour"], finger_check=not force).finger_check
    return shown, force, fc


a = run(True, {"L6", "L5"}, ["yellow_2x2_L6"])
b = run(True, {"L6"}, ["yellow_2x2_L6"])
c = run(False, {"L6", "L5"}, ["yellow_2x2_L6"])
print("both waiting, queue L6        :", a)
print("only L6 waiting (L5 is free)   :", b, "(L5 shown too; L6 has 0 room, so his selector takes L5 first)")
print("both waiting, old behaviour    :", c)
ok = (a[0] == ["yellow_2x2_L6"] and a[1] is True and a[2] is False
      and "red_plate_L5" in b[0] and b[1] is False and b[2] is True
      and c[1] is False and c[2] is True)
print("ALL BLOCKED OK" if ok else "ALL BLOCKED FAILED")
sys.exit(0 if ok else 1)
