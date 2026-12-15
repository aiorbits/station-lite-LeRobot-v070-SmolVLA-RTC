r"""QUEUE LOCK test (7 Dec, user): the brick being picked stays #1 until it is placed, then the queue moves up; and a
typed run for named bricks ("pick yellow R6") shows his session only those. Offline, no robot.

    python tests\test_queue_lock.py        (run from tools\)

The page side: tests\run_panel_mock_local.py 28 --switch --slow, then drop bricks in the queue while one is picked.
"""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, str(TOOLS))
import duplo_bridge  # noqa: E402
from v070_demo.contracts import ExecutionPhase as P  # noqa: E402

b = duplo_bridge.DuploBridge(motion=False, arms={"left": ("http://x:8012", "ck"), "right": ("http://x:8011", "ck")})
R5 = {"colour": "red", "shape": "2x2", "cell": "R5", "grid": "right", "angle_deg": 0, "cx": 400.0, "cy": 260.0, "confidence": "high"}
L5 = dict(R5, colour="yellow", cell="L5", grid="left", cx=250.0)
L6 = dict(L5, cell="L6", cx=270.0)
b._display = {f"{p['colour']}_{p['cell']}": {"piece": p, "missed": 0} for p in (R5, L5, L6)}
table = [dict(R5, shape="plate"), L5, L6]          # the fresh look reads R5's shape differently from the map
b._head_pieces = lambda: list(table)
b.table_state_locked = lambda: (b._locked or {}).get("id")
bad = []


def check(name, got, want):
    print(f"{'ok ' if got == want else 'BAD'} {name}: {got}")
    if got != want:
        bad.append(name)


def step(obj, phase):
    return b.run_phase_step(obj=obj, phase=phase, task_generation=1, attempt_number=1, now_mono=0.0)


b.begin_new_batch(allow_slot_recycling=True)
b.set_wanted("red_2x2_R5", ["red_2x2_R5"], only=None)
objs = b.observe_scene("scene_clear_table", 0.0)[1]
check("first shown", [o.object_id for o in objs], ["red_plate_R5"])
step(objs[0], P.APPROACHING_EMPTY)
check("locked by its map id", b.table_state_locked(), "red_2x2_R5")
b.set_wanted("red_2x2_R5", ["red_2x2_R5", "yellow_2x2_L5"])
for ph in (P.DESCENDING_CONTACT, P.GRASPING, P.LIFTING_CHECK, P.TRANSPORTING, P.PLACING):
    step(objs[0], ph)
check("still locked while carried", b.table_state_locked(), "red_2x2_R5")
step(objs[0], P.RELEASING_CHECK)
check("free once placed", b.table_state_locked(), None)
check("the queue moved up", b._queue, ["yellow_2x2_L5"])
check("the page is told", [d["id"] for d in b._queue_done], ["red_2x2_R5"])
table.pop(0)
objs = b.observe_scene("scene_clear_table", 0.0)[1]
check("next shown", [o.object_id for o in objs], ["yellow_2x2_L5"])
step(objs[0], P.APPROACHING_EMPTY)
b.request_phase_hold(current_phase=P.APPROACHING_EMPTY, reason="operator_pause")
check("a pause keeps the lock", b.table_state_locked(), "yellow_2x2_L5")
b.request_phase_hold(current_phase=P.APPROACHING_EMPTY, reason="cancel_batch")
check("a cancel frees it", b.table_state_locked(), None)
b.begin_new_batch(allow_slot_recycling=True)
b.set_wanted("yellow_2x2_L6", ["yellow_2x2_L6"], only=["yellow_2x2_L6"])
check("only L6", [o.object_id for o in b.observe_scene("scene_clear_table", 0.0)[1]], ["yellow_2x2_L6"])
table.remove(L6)
b.set_wanted(None, [])
check("L6 gone: nothing left for this run", b.observe_scene("scene_clear_table", 0.0)[1], [])
b.set_wanted(None, [], only=None)
check("a new run sees all again", [o.object_id for o in b.observe_scene("scene_clear_table", 0.0)[1]], ["yellow_2x2_L5"])
print("QUEUE LOCK OK" if not bad else f"QUEUE LOCK FAILED: {bad}")
sys.exit(1 if bad else 0)
