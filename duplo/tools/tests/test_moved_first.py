r"""MOVED-FIRST test (2 Dec, run 131523): after a brick moved mid-pick, the next look shows THAT brick at its new
spot, not the roomiest brick of the same colour (which was on the other arm's side and made both arms go Home).
Offline, no robot: the bridge's observe_scene with a fake head-camera reading.

    python tests\test_moved_first.py        (run from tools\)
"""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, str(TOOLS))
import duplo_bridge  # noqa: E402

# the 131523 situation: teal 2x4 was at L6, moved to L5 (49 mm room); a teal 2x2 at R1 has more room (62 mm)
TABLE = [
    {"colour": "teal", "shape": "2x4", "cell": "L5", "grid": "left", "angle_deg": 90, "cx": 300.0, "cy": 260.0,
     "confidence": "high"},
    {"colour": "red", "shape": "2x2", "cell": "L7", "grid": "left", "angle_deg": 0, "cx": 290.0, "cy": 300.0,
     "confidence": "high"},
    {"colour": "teal", "shape": "2x2", "cell": "R1", "grid": "right", "angle_deg": 0, "cx": 520.0, "cy": 230.0,
     "confidence": "high"},
]


def shown(moved_first, moved):
    b = duplo_bridge.DuploBridge(motion=False, arms={"left": ("http://x:8012", "ck"), "right": ("http://x:8011", "ck")},
                                 moved_first=moved_first)
    b._head_pieces = lambda: [dict(p) for p in TABLE]
    b._save_head_photo = lambda name: None
    b._moved_retry = moved
    _, out = b.observe_scene("scene_clear_table", 0.0)
    return sorted(o.object_id for o in out)


moved = {"colour": "teal", "shape": "2x4", "cx": 330.0, "cy": 265.0}      # where it was before (L6)
old = shown(False, moved)
new = shown(True, moved)
none = shown(True, None)
print("before 2 Dec (--no-moved-first):", old)
print("moved first                    :", new)
print("no brick moved                 :", none)
ok = (new == ["teal_2x4_L5"]) and ("teal_2x2_R1" in old) and (none == old)
print("MOVED FIRST OK" if ok else "MOVED FIRST FAILED")
sys.exit(0 if ok else 1)
