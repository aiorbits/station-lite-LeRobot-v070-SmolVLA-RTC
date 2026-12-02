r"""QUEUE ALERT test (2 Dec, user): a queued brick the finger check cannot pick (neighbour too close) comes off the
queue, the page gets an alert, and the page re-sending its old queue does not put it back until a brick is placed.
Offline, no robot.

    python tests\test_queue_alert.py        (run from tools\)
"""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, str(TOOLS))
import duplo_bridge  # noqa: E402
from v070_demo.contracts import ExecutionPhase  # noqa: E402

b = duplo_bridge.DuploBridge(motion=False, arms={"left": ("http://x:8012", "ck")})
b._table_all = []
y = {"colour": "yellow", "shape": "2x2", "cell": "L6", "grid": "left", "angle_deg": 0, "cx": 300.0, "cy": 260.0}
b.set_wanted("yellow_2x2_L6", ["yellow_2x2_L6", "red_plate_L5"])
b._crowded_result(ExecutionPhase.DESCENDING_CONTACT, 1, {"piece": y, "obj": "yellow_2x2_L6", "arm": "left"})
after = list(b._queue)
alerts = b.table_state()["queue_alerts"]
b.set_wanted(None, ["yellow_2x2_L6", "red_plate_L5"])       # the page re-sends its old queue
resent = list(b._queue)
b._queue_blocked = set()                                      # what a place does
b.set_wanted(None, ["yellow_2x2_L6", "red_plate_L5"])
after_place = list(b._queue)
print("queue after the skip :", after)
print("alert                :", alerts[-1]["text"] if alerts else None)
print("page re-sends        :", resent)
print("after a place        :", after_place)
ok = (after == ["red_plate_L5"] and alerts and alerts[-1]["id"] == "yellow_2x2_L6"
      and resent == ["red_plate_L5"] and after_place == ["yellow_2x2_L6", "red_plate_L5"])
print("QUEUE ALERT OK" if ok else "QUEUE ALERT FAILED")
sys.exit(0 if ok else 1)
