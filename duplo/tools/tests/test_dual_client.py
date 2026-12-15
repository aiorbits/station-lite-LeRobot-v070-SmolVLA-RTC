"""10 Dec: the two-arm model client (duplo_dual_client.py), offline: fake arms + a fake model.
The teacher's IK check is replaced by a pass-through (its own tests cover it); everything of ours runs as on the robot.
  1. a recording-like run: reach, both hold, carry, let go, up -> "done", both arms got every chunk together
  2. the model squeezes the hands 4 cm while holding -> refused before it is sent, nothing of it moves
  3. a target outside the recordings' box -> refused, NEITHER arm moves
  4. a hand that does not follow (blocked) -> stopped
  5. --check sends nothing;  6. request = 14 numbers + 3 photos;  7. time limit

    python tests/test_dual_client.py      (run from tools)
"""
import sys
import types
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, "C:/intern/station-lite/src")
sys.path.insert(0, str(TOOLS))
import duplo_client as dc  # noqa: E402
import duplo_dual_client as dd  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("  ok   " if cond else "  FAIL ") + name)


class Arm:
    """Pose follows the last sent waypoint (the fake 'joints' are the pose: see fake_check); gripper too."""
    def __init__(self, xyz):
        self.pose = np.r_[xyz, 0.0, 1.0, 0.0]
        self.grip = 0.08
        self.sent = []
        self.block = False
        self.squeeze_to = None

    def get_joint_positions(self):
        return [0.0] * 6

    def get_gripper_distance(self):
        return self.grip

    def get_ee_pose_euler(self):
        return self.pose[:3].copy(), self.pose[3:6].copy()

    def update_joint_waypoint_chunk_with_gripper(self, wps, grips, time_sec, switch_delay_sec):
        self.sent.append(len(wps))
        self.pose = np.asarray(wps[-1], dtype=float)[:6].copy()
        if self.block:
            self.pose[2] -= 0.040                     # something holds the hand 4 cm short
        g = float(grips[-1]) * dc.GRIPPER_MAX_M
        self.grip = 0.018 if g < 0.02 else g          # closing on the container wall stops at ~18 mm


def fake_check(arm, seg, *a, **k):
    return [list(r[:6]) for r in seg], [float(r[6]) / dc.GRIPPER_MAX_M for r in seg]


dc.check_right_targets = fake_check


class Images:
    def get_head_frame(self): return np.zeros((480, 640, 3), np.uint8), 0.0
    get_left_wrist_frame = get_right_wrist_frame = get_head_frame


L0, R0 = np.array([0.20, -0.05, 0.30]), np.array([0.20, 0.05, 0.30])
LG, RG = np.array([0.40, -0.13, 0.20]), np.array([0.40, 0.13, 0.20])     # grip points: 0.375 m apart in the world


def robot():
    return types.SimpleNamespace(left_arm=Arm(L0), right_arm=Arm(R0))


def script(squeeze_at=None, outside_at=None):
    """Recording-like model: reach (6 chunks), close (2), carry 5 cm (4), open (2), up (3)."""
    phases = [("reach", 6), ("close", 2), ("carry", 4), ("open", 2), ("up", 3)]
    plan = []
    for name, n in phases:
        plan += [name] * n

    def model(payload, rb):
        i = payload["seq"]
        name = plan[min(i, len(plan) - 1)]
        out = np.zeros((50, 14))
        for k, (arm, grip_pt) in enumerate((("left", LG), ("right", RG))):
            here = getattr(rb, f"{arm}_arm").pose
            tgt = here.copy()
            g = 0.08
            if name == "reach":
                tgt[:3] = here[:3] + np.clip(grip_pt - here[:3], -0.025, 0.025)
            elif name == "close":
                g = 0.0
            elif name == "carry":
                tgt[0] = here[0] - 0.0125; g = 0.0
                if squeeze_at is not None and i >= squeeze_at:
                    tgt[1] += 0.02 if arm == "left" else -0.02      # both hands 2 cm inwards = 4 cm squeeze
            elif name == "open":
                g = 0.08
            else:
                tgt[2] = here[2] + 0.02
            if outside_at is not None and i >= outside_at and arm == "right":
                tgt[0] = 0.70
            w = np.minimum(1.0, np.arange(1, 51) / 20.0)[:, None]            # step 20 lands on tgt
            out[:, 7 * k:7 * k + 6] = here + w * (tgt - here)
            out[:, 7 * k + 6] = g
        return out
    return model


def args(**kw):
    a = dd.parse_args(["--server", "http://fake", "--smooth-passes", "0", "--log-dir",
                       str(Path(__import__("tempfile").mkdtemp()))])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


quiet = lambda s: None      # noqa: E731
seen = {}


def capture(model, rb):
    def f(payload):
        seen.setdefault("p", payload)
        return model(payload, rb)
    return f


print("1. a recording-like run")
rb = robot()
out = dd.run(rb, Images(), args(), predict_fn=capture(script(), rb), log=print, sleep=lambda s: None)
check(f"result done ({out['result']}: {out['why']})", out["result"] == "done")
check("both arms got every chunk, together", rb.left_arm.sent == rb.right_arm.sent and len(rb.left_arm.sent) == out["chunks"])
check("held more than 1 s", out["held_s"] > 1.0)
check("not holding at the end", not out["holding_now"])
p = seen["p"]
check("request: 14 numbers", len(p["state"]) == 14 and p["schema"] == dd.REQUEST_SCHEMA)
check("request: 3 photos (head, left wrist, right wrist)", set(p["images_jpeg_base64"]) == set(dd.CAMERAS))
check("request: the sentence", p["task"] == "Put the container back on the mark.")

print("2. squeeze while holding")
rb = robot()
out = dd.run(rb, Images(), args(), predict_fn=script(squeeze_at=9).__call__ if False else (lambda pl: script(squeeze_at=9)(pl, rb)),
             log=print, sleep=lambda s: None)
check(f"stopped ({out['why'][:90]})", out["result"] == "stopped" and "squeeze" in out["why"])
k = int(out["why"].split("chunk ")[1].split(" ")[0])
check(f"refused at chunk {k} (80 mm squeeze planned), not sent; chunk 9 (40 mm, like the recordings) went",
      k == 10 and len(rb.left_arm.sent) == k and len(rb.right_arm.sent) == k)
check("still holding -> the caller asks a person", out["holding_now"])

print("3. a target outside the recordings' box")
rb = robot()
out = dd.run(rb, Images(), args(), predict_fn=lambda pl: script(outside_at=3)(pl, rb), log=print, sleep=lambda s: None)
check(f"stopped ({out['why'][:80]})", out["result"] == "stopped" and "outside" in out["why"])
k = int(out["why"].split("chunk ")[1].split(" ")[0])
check(f"NEITHER arm got chunk {k}", len(rb.left_arm.sent) == k and len(rb.right_arm.sent) == k)

print("4. a hand that does not follow")
rb = robot(); rb.left_arm.block = True
out = dd.run(rb, Images(), args(), predict_fn=lambda pl: script()(pl, rb), log=quiet, sleep=lambda s: None)
check(f"stopped ({out['why']})", out["result"] == "stopped" and "left hand" in out["why"])

print("5. --check")
rb = robot()
rc = dd.run_check(rb, Images(), args(), predict_fn=lambda pl: script()(pl, rb), log=print)
check("check passes and sends nothing", rc == 0 and not rb.left_arm.sent and not rb.right_arm.sent)
rb = robot()
rc = dd.run_check(rb, Images(), args(), predict_fn=lambda pl: script(outside_at=0)(pl, rb), log=print)
check("check refuses a bad plan, sends nothing", rc == 1 and not rb.right_arm.sent)

print("6. time limit")
rb = robot()
out = dd.run(rb, Images(), args(max_chunks=4), predict_fn=lambda pl: script()(pl, rb), log=quiet, sleep=lambda s: None)
check("stops at max chunks", out["result"] == "time_limit" and out["chunks"] == 4)

print("7. server contract matches rtc/duplo_server_dual.py")
sys.path.insert(0, str(TOOLS.parent / "rtc"))
src = (TOOLS.parent / "rtc" / "duplo_server_dual.py").read_text(encoding="utf-8")
check("schemas", f'SCHEMA = "{dd.SCHEMA}"' in src and f'SOURCE_SCHEMA = "{dd.REQUEST_SCHEMA}"' in src)
check("camera keys", all(f'"{k}"' in src for k in dd.CAMERAS))

print("8. the 17 recordings, replayed as if the model copied them exactly (every check except the teacher's IK)")
import json  # noqa: E402
import convert_dual14_dataset as cv  # noqa: E402
DEMOS = TOOLS.parent / "container_demos"
m = "task_container_to_mark_left"
takes = [DEMOS / m / f"zc0_touch_20261209_{t}_suzhou2_001" for t in ("111720", "112150", "112510", "112943", "113105")]
takes += sorted(q.parent for q in (DEMOS / "recovery_1209pm").rglob("data.json"))
takes = [t for t in takes if (t / "data.json").exists()]
if len(takes) != 17:
    print(f"  (skipped: {len(takes)} of the 17 takes on this laptop)")
else:
    refused = []
    for t in takes:
        fr = json.loads((t / "data.json").read_text(encoding="utf-8"))["data"]
        rec = np.array([cv.vectors(f)[1] for f in fr])
        meas = [{a: float(f["states"][f"{a}_gripper"][0]) / cv.GRIP_SCALE for a in ("left", "right")} for f in fr]
        rb = robot()
        for a, k in (("left", 0), ("right", 7)):
            getattr(rb, f"{a}_arm").pose = rec[0, k:k + 6].copy()

        class Rec(Arm):
            pass

        def model(pl, rec=rec):
            i = 20 * pl["seq"]
            seg = rec[i:i + 50]
            return np.vstack([seg, np.repeat(seg[-1:], 50 - len(seg), 0)]) if len(seg) < 50 else seg

        orig = Arm.update_joint_waypoint_chunk_with_gripper
        step = {"n": 0}

        def upd(self, wps, grips, time_sec, switch_delay_sec, step=step, meas=meas):
            self.sent.append(len(wps))
            self.pose = np.asarray(wps[-1], dtype=float)[:6].copy()
            j = min(len(meas) - 1, 20 * (len(self.sent)) - 1)
            self.grip = meas[j]["left" if self is rb.left_arm else "right"]
        Arm.update_joint_waypoint_chunk_with_gripper = upd
        out = dd.run(rb, Images(), args(max_chunks=len(fr) // 20), predict_fn=model, log=quiet, sleep=lambda s: None)
        Arm.update_joint_waypoint_chunk_with_gripper = orig
        if out["result"] == "stopped":
            refused.append(f"{t.name[19:25]}: {out['why'][:110]}")
    for r in refused:
        print("   ", r)
    check(f"no recording refused ({17 - len(refused)}/17 pass)", not refused)

print("9. 'home' after a stop while holding: open both where they are, then up, then Home (10 Dec add-on)")
rb = robot()
for arm, xyz in ((rb.left_arm, LG), (rb.right_arm, RG)):
    arm.pose = np.r_[xyz, 0.0, 1.0, 0.0]
    arm.grip = 0.018
    arm.get_joint_positions = (lambda arm=arm: list(arm.pose))       # fake joints = pose (as fake_check)
order = []
orig_send = dd.send_both
dd.send_both = lambda r, plan, secs: (order.append(("send", {a: plan[a][2][-1] * dc.GRIPPER_MAX_M for a in dd.ARMS})),
                                      orig_send(r, plan, secs),
                                      after.append(rb.left_arm.pose[:3].copy()))
after = []
rb.go_home = lambda: order.append(("home", None))
orig_sleep = dd.time.sleep
dd.time.sleep = lambda s: None
dd.release_then_home(rb, args(), log=quiet)
dd.time.sleep, dd.send_both = orig_sleep, orig_send
check("first move opens both grippers", order[0][0] == "send" and min(order[0][1].values()) > 0.075)
check("hands did not move while opening", np.allclose(after[0], LG))
check("then up, then Home", [o[0] for o in order] == ["send", "send", "home"])
check("ended 8 cm above the grip points", abs(rb.left_arm.pose[2] - (LG[2] + dd.LIFT_DONE_M)) < 1e-6
      and abs(rb.right_arm.pose[2] - (RG[2] + dd.LIFT_DONE_M)) < 1e-6)
check("--no-release keeps the old flow", dd.parse_args(["--server", "x", "--no-release"]).no_release
      and not dd.parse_args(["--server", "x"]).no_release)

print("10. after a 'done' model run the code checks the mark (and only then)")
import duplo_container_move as cm  # noqa: E402
calls = []
orig_model, orig_cm = dd._model_main, cm.main
cm.main = lambda argv, images=None: (calls.append((argv, images)), 0)[1]
closed = []
class Cam:
    def close(self): closed.append(1)
orig_open = dd.open_images
dd.open_images = lambda host: Cam()
for res, flag, want_call, want_rc in (("done", [], True, 0), ("time_limit", [], False, 2), ("done", ["--no-code-fix"], False, 0)):
    calls.clear()
    closed.clear()
    dd._model_main = lambda a, st, im, res=res: (st.update(out={"result": res}), 0 if res == "done" else 2)[1]
    rc = dd.main(["--server", "x"] + flag)
    check(f"{res} {flag or ''}: code check {'runs' if want_call else 'skipped'}, rc {want_rc}, camera closed once",
          bool(calls) == want_call and rc == want_rc and closed == [1]
          and (not calls or (calls[0][0][:2] == ["--to", "mark"] and isinstance(calls[0][1], Cam))))
cm.main = lambda argv, images=None: 2
dd._model_main = lambda a, st, im: (st.update(out={"result": "done"}), 0)[1]
check("code still off -> rc 3", dd.main(["--server", "x"]) == 3)
dd._model_main, cm.main, dd.open_images = orig_model, orig_cm, orig_open

print("11. seed retry: exact pose found again from the unclipped seed (the 10 Dec 13:53 refusal)")
class IkArm:
    """Fake IK: exact only when the seed's joint 2 is within 0.01 rad of the answer (like a local solver)."""
    def __init__(self): self.calls = 0
    def get_joint_positions(self): return [0.0, 0.0, -0.002, 0.0, 0.0, 0.0]
    def get_ee_pose_euler(self): return np.zeros(3), np.zeros(3)
    def solve_ik_euler(self, pos, euler, seed):
        self.calls += 1
        q = np.array([0.0, 0.0, pos[0], 0.0, 0.0, 0.0])
        return list(q), abs(seed[2] - q[2]) < 0.01
ia = IkArm()
sv = dd.seed_retry_solver(ia, log=quiet)
q1, ok1, a1 = sv(ia, [-0.003, 0, 0], [0, 0, 0], [0, 0, -0.002, 0, 0, 0])
q2, ok2, a2 = sv(ia, [-0.004, 0, 0], [0, 0, 0], [0, 0, -0.02, 0, 0, 0])     # clipped seed: 0.016 off -> fails
check("first point exact from its seed", ok1 and a1 == 1.0)
check("clipped seed fails, unclipped last solution finds it exactly", ok2 and a2 == 1.0 and abs(q2[2] + 0.004) < 1e-9)
check("--no-seed-retry = the teacher's solver", not dd.parse_args(["--server", "x", "--no-seed-retry"]).seed_retry)

print("DUAL CLIENT OK" if ok else "DUAL CLIENT FAILED")
sys.exit(0 if ok else 1)
