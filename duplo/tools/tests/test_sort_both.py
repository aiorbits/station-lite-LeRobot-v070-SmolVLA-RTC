"""BOTH-ARMS sorting (7 Dec): duplo_panel --sort --sort-arms both. Offline, no robot.
  1. both grids pickable; plain --sort still left only
  2. the right arm's pick = the right3 robot-run command; the left arm's pick unchanged
  3. one right and one left pick after another: each gets its own box, centre and middle line
  4. no pick starts while either hand is away from Home

    python tests/test_sort_both.py        (run from tools)
"""
import sys
import types
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, "C:/intern/station-lite/src")
sys.path.insert(0, str(TOOLS))
import duplo_aim  # noqa: E402
import duplo_bridge  # noqa: E402
import duplo_client as dc  # noqa: E402
import duplo_panel  # noqa: E402
from v070_demo.contracts import ExecutionPhase  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("  ok   " if cond else "  FAIL ") + name)


ARMS = {"left": ("http://x:8012", "ck"), "right": ("http://x:8011", "ck")}
both = duplo_bridge.DuploBridge(motion=False, arms=ARMS, sort_boxes=True, sort_arms=("left", "right"))
left = duplo_bridge.DuploBridge(motion=False, arms=ARMS, sort_boxes=True)
rp = {"colour": "red", "shape": "2x2", "cell": "R5", "grid": "right", "cx": 1.0, "cy": 1.0}
lp = {"colour": "yellow", "shape": "2x2", "cell": "L5", "grid": "left", "cx": 1.0, "cy": 1.0}
check("both: right and left bricks pickable", both._pickable(rp)[0] and both._pickable(lp)[0])
check("plain sort: left only", left._pickable(lp)[0] and not left._pickable(rp)[0])
a = duplo_panel.parse_args(["--mode", "mock", "--sort", "--sort-arms", "both"])
check("panel switch", a.sort_arms == "both" and duplo_panel.parse_args(["--mode", "mock", "--sort"]).sort_arms == "left")
r, l = both._pick_args("right", "red"), both._pick_args("left", "red")
check("right: model drop + close, no lift-first", r.model_drop and r.model_close and not r.lift_first and r.task == dc.COLOUR_SENTENCE["red"])
check("right: way down and after the drop as the left", not r.straight_down and not r.rise_after_drop)
check("left: unchanged (lift-first on)", l.model_drop and l.model_close and l.lift_first)

# picks with a fake robot; run_motion only records what it was given
HOME = [0.127, 0.0, 0.178]
pos = {"left": list(HOME), "right": list(HOME)}
robot = types.SimpleNamespace(go_home=lambda: None, **{f"{n}_arm": types.SimpleNamespace(
    get_ee_pose_euler=(lambda n=n: (pos[n], [0, 0, 0])), get_gripper_distance=lambda: 0.069) for n in pos})
seen = []


def fake_run(args, server, health, **kw):
    seen.append((args.arm, server, dc.ACTIVE_ARM, dc.MIDLINE_LIMIT[args.arm], duplo_aim.HOVER_RPY, duplo_aim.GRASP_U_PX,
                 float(dc.DEMO_XYZ_MAX[1]), float(dc.DEMO_XYZ_MIN[1]), kw["stay_up"], kw["from_home"]))
    return 0


dc.run_motion = fake_run
both.motion, both._robot, both._health = True, robot, {"left": {}, "right": {}}
both._images = lambda: None


def pick(p):
    obj = types.SimpleNamespace(object_id=duplo_bridge.piece_id(p), grid_cell=p["cell"], color=p["colour"])
    both._last_pieces = {obj.object_id: p}
    k = both._start_pick(obj)
    k["thread"].join(5)
    both._pick = k


for p in (rp, lp, rp, lp):
    pick(p)
for s in seen:
    print("   ", s)
check("order right, left, right, left; own server", [s[0] for s in seen] == ["right", "left", "right", "left"]
      and all(s[0] == s[2] and s[1].endswith("8011" if s[0] == "right" else "8012") for s in seen))
check("right: far-box reach + new centre every time", all(s[3] == 0.406 and s[5] == 322.5 and s[4] == duplo_aim.RIGHT_BOX_CENTRE["hover_rpy"] for s in seen if s[0] == "right"))
check("left: own reach + own centre every time", all(s[3] == -0.395 and s[5] == 321.0 and s[4] == tuple(duplo_aim.LEFT_PROFILE["hover_rpy"]) for s in seen if s[0] == "left"))
check("every pick starts and ends at Home", all(s[9] and not s[8] for s in seen))
n = len(seen)
for stuck, p in (("right", lp), ("left", rp), ("right", rp)):
    pos[stuck] = [0.42, 0.33, 0.25]
    try:
        pick(p)
        check(f"{stuck} arm out: no pick starts", False)
    except ValueError as exc:
        check(f"{stuck} arm out, {p['cell']} wanted: refused ({exc})", len(seen) == n)
    pos[stuck] = list(HOME)
pos["right"] = [0.42, 0.33, 0.25]
obj = types.SimpleNamespace(object_id=duplo_bridge.piece_id(lp), grid_cell="L5", color="yellow")
both._last_pieces = {obj.object_id: lp}
both._pick = None
try:
    res = both.run_phase_step(obj=obj, phase=ExecutionPhase.APPROACHING_EMPTY, task_generation=1, attempt_number=1, now_mono=0.0)
    print("    dashboard step result:", res)
    check("the dashboard gets a normal 'failed' answer", len(seen) == n)
except Exception as exc:
    print("    dashboard step raised", type(exc).__name__, exc)
    check("the dashboard step raised", False)
print("SORT BOTH OK" if ok else "SORT BOTH FAILED")
sys.exit(0 if ok else 1)
