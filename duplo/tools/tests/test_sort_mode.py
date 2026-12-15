r"""SORT MODE test (4 Dec): the dashboard's --sort switch. Offline, no robot.
  1. a sort pick gets the tested combined command (colour sentence, model drop + close, no code takeoff, 14 chunks,
     blend 12, exec 25, lift-first on); the cork-pad mode's pick is unchanged
  2. right-grid bricks are not pickable while the right arm has no colour model; left-grid ones are
  3. the release check: gripper open + brick gone from its cell = sorted; brick still in its cell = not placed

    python tests\test_sort_mode.py        (run from tools\)
"""
import sys
import types
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, str(TOOLS))
import duplo_bridge  # noqa: E402
import duplo_client as dc  # noqa: E402
from v070_demo.contracts import ExecutionPhase  # noqa: E402

ARMS = {"left": ("http://x:8012", "ck"), "right": ("http://x:8011", "ck")}
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("  ok   " if cond else "  FAIL ") + name)


# 1. pick arguments
sort = duplo_bridge.DuploBridge(motion=False, arms=ARMS, sort_boxes=True)
old = duplo_bridge.DuploBridge(motion=False, arms=ARMS)
a = sort._pick_args("left", "red")
check("sort: colour sentence", a.colour_sentence and a.task == dc.COLOUR_SENTENCE["red"])
check("sort: model drop + model close", a.model_drop and a.model_close)
check("sort: no code takeoff, 14 approach chunks", a.code_takeoff is False and a.max_approach_chunks == 14)
check("sort: blend 12, exec 25", a.blend_overlap == 12 and a.exec_steps == 25)
check("sort: lift-first on", a.lift_first is True)
check("sort: finger check left to the dashboard", a.finger_check is True)
b = old._pick_args("left", "red")
check("cork pad: unchanged (no drop, no close, no sentence)",
      not b.model_drop and not b.model_close and not b.colour_sentence)
try:
    duplo_bridge.DuploBridge(motion=False, arms=ARMS, sort_boxes=True, pick_mode="aim")
    check("sort refuses --pick-mode aim", False)
except ValueError:
    check("sort refuses --pick-mode aim", True)

# 2. which bricks the sort mode may pick
left_cell = sorted(sort._cell_table("left"))[0]
right_cell = sorted(sort._cell_table("right"))[0]
lp = {"colour": "red", "shape": "2x2", "cell": left_cell, "grid": "left"}
rp = {"colour": "red", "shape": "2x2", "cell": right_cell, "grid": "right"}
check(f"sort: left brick {left_cell} pickable", sort._pickable(lp)[0])
check(f"sort: right brick {right_cell} not pickable (no right colour model): {sort._pickable(rp)[1]}",
      not sort._pickable(rp)[0])
check("cork pad: right brick still pickable", old._pickable(rp)[0])

# 3. the release check after a sort pick
sort.motion = True                              # the check reads the real gripper + head camera
piece = {"colour": "red", "shape": "2x2", "cell": "L5", "grid": "left", "cx": 300.0, "cy": 260.0}
obj = types.SimpleNamespace(object_id="red_2x2_L5", grid_cell="L5", color="red")
pick = {"obj": obj.object_id, "arm": "left", "piece": piece, "events": {}, "rc": 0}
sort._pick = pick
sort._save_head_photo = lambda name: None
dc.RUN_RESULT.clear()
dc.RUN_RESULT["model_drop_xyz"] = [0.30, -0.10, 0.27]


def release(width, table):
    sort._robot = types.SimpleNamespace(left_arm=types.SimpleNamespace(
        get_gripper_distance=lambda: width, get_ee_pose_euler=lambda: ([0.3, -0.1, 0.3], [3.14, 0.0, 0.0])))
    sort._head_pieces = lambda: [dict(p) for p in table]
    r = sort.run_phase_step(obj=obj, phase=ExecutionPhase.RELEASING_CHECK, task_generation=1, attempt_number=1,
                            now_mono=0.0)
    return r


r1 = release(0.075, [])
r2 = release(0.075, [dict(piece, cx=303.0)])
r3 = release(0.030, [])
print("  results:", [(r.visual_block_in_brown_zone, r.visual_block_at_gripper) for r in (r1, r2, r3)])
check("open + gone from its cell = sorted", r1.visual_block_in_brown_zone is True)
check("still in its cell = not placed", r2.visual_block_in_brown_zone is False)
check("gripper still closed = not placed", r3.visual_block_in_brown_zone is False)
check("picks list shows the sorted brick", sort._pick_rows[0]["placed"] is True)
check("page data carries sort=True", sort.table_state()["sort"] is True and old.table_state()["sort"] is False)

print("SORT MODE OK" if ok else "SORT MODE FAILED")
sys.exit(0 if ok else 1)
