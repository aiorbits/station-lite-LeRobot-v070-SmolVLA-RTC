r"""Two-arm (14 numbers) model client: lets the two-arm container model move BOTH arms (10 Dec 2026).

    python src/duplo_dual_client.py --server http://<VM>:8015 --check        one look + one plan + every check, NO motion
    python src/duplo_dual_client.py --server http://<VM>:8015                the real run (asks 'go' first)
    (robot, from ~/smolvla, lumosteleop env; nothing else may hold the arms: stop the dashboard first)

What it does, about 30 times a second of robot time:
  1. reads both arms (6 joints + gripper each = 14 numbers) and the 3 cameras (head, left wrist, right wrist)
  2. sends them + the sentence to the model on the VM (rtc/duplo_server_dual.py, port 8015)
  3. gets back 50 steps x 14 numbers (left hand pose + gripper, right hand pose + gripper), runs the first --exec-steps
  4. but only after every check passes for BOTH arms; one arm fails = neither moves, the run stops
  5. stops when the model is done (both hands held the container, let go and are up) or at the time limit;
     then both hands go straight up and Home. Holding something when it stops = asks a person first.

The checks (the same as the one-arm brick client where they fit, plus two for carrying with two hands):
  * every target inside the box the 17 recordings used (+3 cm; floor +1 cm), per arm
  * the first target near the real hand (30-60 mm: glide in, as the brick client; more = stop)
  * the teacher's check_right_targets for each arm: exact IK, joint limits + margin, 0.25 rad steps
  * after each move each hand must be within 3 cm of where it was sent
  * TWO HANDS ON THE CONTAINER: while both grippers hold, the fingertips' distance may change at most 60 mm (planned
    and measured; the 17 recordings did up to 58). The 9 Dec tryout squeezed 4-5 cm and the boxes bent: watch it.
Every run writes ~/smolvla/logs/dual/dual_<time>/ (each chunk: state, model output, what was sent; run.json).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import duplo_client as dc          # noqa: E402  (teacher's checks, send/bridge helpers, as the brick picks use them)

SCHEMA = "station_lite_smolvla_dual14_v1"          # rtc/duplo_server_dual.py
REQUEST_SCHEMA = "station_lite_smolvla_dual14_request_v1"
CHUNK, DIM = 50, 14
ARMS = ("left", "right")                            # left = numbers 0-6, right = 7-13
CAMERAS = {"observation.images.cam_high": "get_head_frame",
           "observation.images.cam_left_wrist": "get_left_wrist_frame",
           "observation.images.cam_right_wrist": "get_right_wrist_frame"}
TASK = "Put the container back on the mark."
BASE_Y = {"left": 0.3175, "right": -0.3175}         # arm bases in the world (URDF), as convert_dual14_dataset.py

# where the 17 recordings' commands went (10 Dec, tools: measured over all frames), each arm's own frame
REC_XYZ_MIN = {"left": np.array([0.118, -0.248, 0.164]), "right": np.array([0.115, -0.003, 0.169])}
REC_XYZ_MAX = {"left": np.array([0.508, 0.120, 0.334]), "right": np.array([0.499, 0.370, 0.322])}
BOX_PAD_M = 0.030
FLOOR_PAD_M = 0.010
HOME_MAX_RAD = 0.05                 # every recording starts at Home (|q| <= 0.007)
MAX_TRACK_ERR_M = 0.030             # a hand further than this from where it was sent, after the move = stop
HOLD_MIN_M, HOLD_MAX_M = 0.003, 0.030   # measured gripper between these = a wall between the fingers (converter's)
OPEN_M = 0.050                      # measured gripper wider than this = let go
# while holding: the FINGERTIPS' distance may change at most this much. 10 Dec, the 17 recordings while both held
# (after the first 0.5 s): commanded 6-58 mm, measured 5-51 mm (fingers slide on the walls, the walls flex), so 25 mm
# would stop runs like our own good takes. The 9 Dec code tryout bent the boxes at 40-50 mm of real squeeze: watch
# the first robot runs ([DUAL] lines print the change) and lower this if the boxes bend.
SQUEEZE_MAX_M = 0.060
TIP_M = 0.173                       # wrist -> fingertips along the hand (duplo_container_move.TIP_FROM_WRIST_M)
DONE_UP_M = 0.030                   # done = after holding, both open and both hands this much above where they held
LIFT_DONE_M = 0.080                 # at the end: both hands straight up this far before Home
TIME_LIMIT_S = 40.0                 # recordings are 15-30 s at 1x; the limit grows with 1/speed


def _hold(width: float) -> bool:
    return HOLD_MIN_M <= width <= HOLD_MAX_M


def world_xy(arm: str, xyz) -> np.ndarray:
    return np.array([float(xyz[0]), float(xyz[1]) + BASE_Y[arm]])


def tip_xy(arm: str, pose6) -> np.ndarray:
    p = np.asarray(pose6[:6], dtype=float)
    return world_xy(arm, p[:3] + dc._rot(p[3:6]) @ np.array([TIP_M, 0.0, 0.0]))


def hands_apart(left_pose6, right_pose6) -> float:
    """Fingertip to fingertip, in the world (a turning container swings the wrists, not the fingertips)."""
    return float(np.linalg.norm(tip_xy("left", left_pose6) - tip_xy("right", right_pose6)))


def box_problems(arm: str, seg: np.ndarray) -> list[str]:
    lo = REC_XYZ_MIN[arm] - BOX_PAD_M
    hi = REC_XYZ_MAX[arm] + BOX_PAD_M
    lo[2] = REC_XYZ_MIN[arm][2] - FLOOR_PAD_M
    out = []
    for i, p in enumerate(seg[:, :3]):
        if np.any(p < lo) or np.any(p > hi):
            out.append(f"{arm} target {i} xyz={np.round(p, 3).tolist()} outside the recordings' box")
    return out[:1] + ([f"(+{len(out) - 1} more)"] if len(out) > 1 else [])


def read_state(robot) -> np.ndarray:
    st = []
    for a in ARMS:
        arm = getattr(robot, f"{a}_arm")
        st += [*np.asarray(arm.get_joint_positions(), dtype=float).reshape(-1), float(arm.get_gripper_distance())]
    st = np.asarray(st, dtype=float)
    if st.shape != (DIM,) or not np.isfinite(st).all():
        raise ValueError(f"bad two-arm state {st.shape}")
    return st


def observe(robot, images, session: str, seq: int, task: str) -> dict:
    """The request rtc/duplo_server_dual.py expects (same JPEG encoding as the brick client)."""
    photos = {key: dc.enc_jpeg_b64(dc.wait_frame(getattr(images, fn))) for key, fn in CAMERAS.items()}
    return {"schema": REQUEST_SCHEMA, "task": task, "session_id": session, "seq": seq,
            "state": read_state(robot).tolist(), "images_jpeg_base64": photos}


def check_health(server: str) -> dict:
    with urllib.request.urlopen(server + "/health", timeout=10) as r:
        h = json.load(r)
    if h.get("schema") != SCHEMA or h.get("action_dim") != DIM or h.get("chunk_size") != CHUNK:
        raise RuntimeError(f"{server} is not the two-arm model server: schema {h.get('schema')}, "
                           f"action_dim {h.get('action_dim')} (want {SCHEMA}, 14)")
    return h


def predict(server: str, payload: dict) -> np.ndarray:
    req = urllib.request.Request(server + "/predict", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        res = json.load(r)
    if res.get("schema") != SCHEMA or res.get("seq") != payload["seq"] or res.get("session_id") != payload["session_id"]:
        raise RuntimeError(f"wrong reply from the model server: {str(res)[:200]}")
    acts = np.asarray(res.get("actions"), dtype=float)
    if acts.shape != (CHUNK, DIM) or not np.isfinite(acts).all():
        raise RuntimeError(f"model reply is {acts.shape}, want ({CHUNK}, {DIM})")
    return acts


def seed_retry_solver(arm, log=print):
    """10 Dec pm add-on (--no-seed-retry = before): the teacher's solve_with_retreat, but when the EXACT pose fails
    from the seed it was given, try the exact pose again from two other seeds before the teacher's partial retreat:
      1. the last exact (unclipped) solution - the teacher's loop seeds each point with the CLIPPED previous joints;
         right at Home joint 2 sits on its band edge (-0.02), so that seed is up to 0.02 rad off the real arm
      2. the arm's measured joints now.
    Only exact solutions count; the teacher's limit, soft-clip and joint-step checks still judge every one
    (a solution on another IK branch fails the step check)."""
    state = {"raw": None, "now": np.asarray(arm.get_joint_positions(), dtype=float).reshape(-1)}

    def solve(arm_, pos, euler, seed):
        q, ok = arm_.solve_ik_euler(list(pos), list(euler), list(seed))
        if ok:
            state["raw"] = np.asarray(q, dtype=float).reshape(-1)
            return state["raw"], True, 1.0
        for name in ("raw", "now"):
            s = state[name]
            if s is None:
                continue
            q2, ok2 = arm_.solve_ik_euler(list(pos), list(euler), list(s))
            if ok2:
                state["raw"] = np.asarray(q2, dtype=float).reshape(-1)
                log(f"  [SEED RETRY] exact pose found from the {'last exact solution' if name == 'raw' else 'measured joints'}")
                return state["raw"], True, 1.0
        return dc.solve_with_retreat(arm_, pos, euler, seed)
    return solve


def near_solver(arm, solver, near_mm: float, near_deg: float, log=print):
    """10 Dec add-on, OUR rule (off unless near_mm > 0): when the exact pose is not found, the teacher's retreat gives a
    pose part of the way from the hand to the target (alpha 0.7 / 0.4 / 0.15). Accept it as the target only if it
    misses the model's target by at most near_mm AND near_deg - measured, not counted: miss = (1 - alpha) x the
    distance from the hand now. Joint limits, soft clip and the 0.25 rad step are still checked by the teacher's
    check on every pose. Far targets miss by more, so they are still refused."""
    pos0, eul0 = arm.get_ee_pose_euler()
    pos0, eul0 = np.asarray(pos0, dtype=float).reshape(3), np.asarray(eul0, dtype=float).reshape(3)

    def solve(arm_, pos, euler, seed):
        q, ok, alpha = solver(arm_, pos, euler, seed)
        if not ok or alpha >= 1.0:
            return q, ok, alpha
        d_mm = 1000 * (1 - alpha) * float(np.linalg.norm(np.asarray(pos, dtype=float) - pos0))
        rot = (np.asarray(euler, dtype=float) - eul0 + np.pi) % (2 * np.pi) - np.pi
        d_deg = math.degrees((1 - alpha) * float(np.max(np.abs(rot))))
        if d_mm <= near_mm and d_deg <= near_deg:
            log(f"  [NEAR] target reached within {d_mm:.1f} mm / {d_deg:.1f} deg (alpha {alpha}) - accepted")
            return q, ok, 1.0
        return q, ok, alpha
    return solve


def plan_chunk(robot, actions: np.ndarray, args, hold_apart: float | None) -> dict:
    """Both arms' joint waypoints for the first exec_steps of a model chunk, or ValueError (then NEITHER moves).
    hold_apart: the hands' distance when both took hold (None = not both holding)."""
    segs, out, problems = {}, {}, []
    for k, a in enumerate(ARMS):
        seg = np.asarray(actions[:args.exec_steps, 7 * k:7 * k + 7], dtype=float).copy()
        seg[:, 6] = np.clip(seg[:, 6], 0.0, 0.08)
        arm = getattr(robot, f"{a}_arm")
        gap = dc.bridge_chunk_start(seg, arm)        # 30-60 mm: glide in from the measured hand (prints [BRIDGE])
        if gap > dc.MAX_BRIDGE_GAP_M:
            problems.append(f"{a} chunk starts {1000 * gap:.0f} mm from the hand (max {1000 * dc.MAX_BRIDGE_GAP_M:.0f})")
        problems += box_problems(a, seg)
        segs[a] = seg
    if hold_apart is not None:
        d = [hands_apart(segs["left"][i], segs["right"][i]) for i in range(len(segs["left"]))]
        worst = max(abs(v - hold_apart) for v in d)
        if worst > SQUEEZE_MAX_M:
            problems.append(f"while holding, the plan changes the hands' distance by {1000 * worst:.0f} mm "
                            f"(max {1000 * SQUEEZE_MAX_M:.0f}): it would squeeze / pull the container")
    if problems:
        raise ValueError("; ".join(problems))
    for a in ARMS:
        arm = getattr(robot, f"{a}_arm")
        try:
            solver = seed_retry_solver(arm) if getattr(args, "seed_retry", True) else dc.solve_with_retreat
            if getattr(args, "near_mm", 0) > 0:
                solver = near_solver(arm, solver, args.near_mm, args.near_deg)
            wps, grips = dc.check_right_targets(arm, segs[a], args.margin, solver, dc.JOINT_LOW,
                                                dc.JOINT_UP, dc.GRIPPER_MAX_M, max_soft_clip_rad=args.max_soft_clip_rad,
                                                # 10 Dec add-on: the teacher's bounded start allowance (0 = before)
                                                max_initial_retreat_targets=getattr(args, "initial_retreat", 0))
        except ValueError as exc:
            raise ValueError(f"{a} arm: {exc}") from None
        if args.smooth_passes > 0:
            raw = np.asarray(wps, dtype=float)
            wps = dc.smooth_joint_waypoints(wps, alpha=0.20, passes=args.smooth_passes)
            dc.validate_post_smoothing_waypoints(wps, raw_waypoints=raw, margin=args.margin,
                                                 max_soft_clip_rad=args.max_soft_clip_rad, max_joint_step_rad=0.25)
        out[a] = (segs[a], wps, grips)
    return out


def send_both(robot, plan: dict, secs: float) -> None:
    """The SDK call returns at once, so both arms move together."""
    if dc.PAUSE_WAIT is not None:
        dc.PAUSE_WAIT()
    for a in ARMS:
        _, wps, grips = plan[a]
        getattr(robot, f"{a}_arm").update_joint_waypoint_chunk_with_gripper(wps, grips, time_sec=secs,
                                                                           switch_delay_sec=0.05)


def lift_both(robot, args, up_m: float = LIFT_DONE_M, secs: float = 2.0) -> None:
    """Both hands straight up (open), checked like a model chunk; not possible = left where they are."""
    n = max(10, int(secs * dc.RATE_HZ))
    w = 0.5 - 0.5 * np.cos(np.pi * np.linspace(1.0 / n, 1.0, n))
    plan = {}
    for a in ARMS:
        arm = getattr(robot, f"{a}_arm")
        p0 = dc._pose_now(arm)
        seg = np.tile(np.r_[p0, 0.08], (n, 1))
        seg[:, 2] = p0[2] + w * up_m
        wps, grips = dc.check_right_targets(arm, seg, args.margin, dc.solve_with_retreat, dc.JOINT_LOW, dc.JOINT_UP,
                                            dc.GRIPPER_MAX_M, max_soft_clip_rad=args.max_soft_clip_rad)
        plan[a] = (seg, wps, grips)
    send_both(robot, plan, secs)
    time.sleep(secs + 0.2)


def open_both(robot, secs: float = 1.5) -> None:
    """10 Dec add-on: both grippers open, each arm held where it is now (its own measured joints, no IK).
    For 'home' after a stop while holding: let go of the walls first, then lift, then Home."""
    n = max(10, int(secs * dc.RATE_HZ))
    plan = {}
    for a in ARMS:
        arm = getattr(robot, f"{a}_arm")
        q = np.asarray(arm.get_joint_positions(), dtype=float).reshape(-1)[:6]
        g0 = min(float(arm.get_gripper_distance()), 0.080)
        w = np.linspace(1.0 / n, 1.0, n)
        plan[a] = (None, [q.tolist()] * n, [float(g) for g in (g0 + w * (0.080 - g0)) / dc.GRIPPER_MAX_M])
    send_both(robot, plan, secs)
    time.sleep(secs + 0.3)


def release_then_home(robot, args, log=print) -> None:
    """open both -> straight up LIFT_DONE_M (checked; skipped if not possible) -> Home."""
    log("[DUAL] opening both grippers where the hands are ...")
    open_both(robot)
    w = {a: float(getattr(robot, f"{a}_arm").get_gripper_distance()) for a in ARMS}
    log(f"[DUAL] grippers now L {1000 * w['left']:.0f} mm, R {1000 * w['right']:.0f} mm; lifting "
        f"{100 * LIFT_DONE_M:.0f} cm")
    try:
        lift_both(robot, args)
    except ValueError as exc:
        log(f"[DUAL] straight up not possible ({exc}); going Home from here")
    robot.go_home()
    time.sleep(4.0)


def run(robot, images, args, predict_fn=None, log=print, sleep=time.sleep) -> dict:
    """The model loop. Returns {"result": done|time_limit|stopped, "why", "chunks", "held_s", ...}.
    Raises nothing for a refused chunk: the run stops there and says why (the caller decides about Home)."""
    predict_fn = predict_fn or (lambda payload: predict(args.server, payload))
    session = uuid.uuid4().hex[:12]
    folder = Path(args.log_dir) / time.strftime("dual_%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    limit_s = TIME_LIMIT_S / args.speed
    t0 = time.monotonic()
    seg_s = args.exec_steps / dc.RATE_HZ / args.speed
    hold_apart, hold_z, held_s, rows = None, None, 0.0, []
    out = {"result": "stopped", "why": "", "chunks": 0, "held_s": 0.0, "log_dir": str(folder)}
    try:
        for i in range(args.max_chunks):
            if time.monotonic() - t0 > limit_s:
                out.update(result="time_limit", why=f"{limit_s:.0f} s without finishing")
                break
            payload = observe(robot, images, session, i, args.task)
            state = np.asarray(payload["state"])
            actions = predict_fn(payload)
            try:
                plan = plan_chunk(robot, actions, args, hold_apart)
            except ValueError as exc:
                out.update(result="stopped", why=f"chunk {i} refused: {exc}")
                np.savez(folder / f"chunk_{i:02d}_refused.npz", state=state, actions=actions)
                break
            sent = np.concatenate([plan[a][0] for a in ARMS], axis=1)
            np.savez(folder / f"chunk_{i:02d}.npz", state=state, actions=actions, sent=sent)
            log(f"[DUAL {i}] {args.exec_steps} steps {seg_s:.2f} s  L grip {1000 * plan['left'][0][-1, 6]:.0f} mm "
                f"R grip {1000 * plan['right'][0][-1, 6]:.0f} mm" + ("" if hold_apart is None else
                f"  (holding; fingertips {1000 * (hands_apart(plan['left'][0][-1], plan['right'][0][-1]) - hold_apart):+.0f} mm)"))
            send_both(robot, plan, seg_s)
            sleep(seg_s + 0.05)
            out["chunks"] = i + 1
            # after the move: where the hands are, what they hold
            pose = {a: dc._pose_now(getattr(robot, f"{a}_arm")) for a in ARMS}
            width = {a: float(getattr(robot, f"{a}_arm").get_gripper_distance()) for a in ARMS}
            for a in ARMS:
                err = float(np.linalg.norm(pose[a][:3] - plan[a][0][-1, :3]))
                if err > MAX_TRACK_ERR_M:
                    out.update(result="stopped", why=f"the {a} hand is {1000 * err:.0f} mm from where it was sent")
                    raise StopIteration
            both_hold = _hold(width["left"]) and _hold(width["right"])
            apart = hands_apart(pose["left"], pose["right"])
            rows.append({"chunk": i, "t": round(time.monotonic() - t0, 2), "apart_m": round(apart, 4),
                         "grip_mm": {a: round(1000 * width[a], 1) for a in ARMS},
                         "z": {a: round(float(pose[a][2]), 4) for a in ARMS}})
            if both_hold:
                if hold_apart is None:
                    hold_apart, hold_z = apart, {a: float(pose[a][2]) for a in ARMS}
                    log(f"[DUAL] both hands hold the container (fingertips {1000 * apart:.0f} mm apart)")
                elif abs(apart - hold_apart) > SQUEEZE_MAX_M:
                    out.update(result="stopped", why=f"while holding, the hands moved {1000 * (apart - hold_apart):+.0f} mm "
                                                      f"apart (max {1000 * SQUEEZE_MAX_M:.0f})")
                    break
                held_s += seg_s
            elif hold_apart is not None and all(width[a] >= OPEN_M for a in ARMS):
                hold_apart = None                    # let go: no squeeze guard any more
            if (held_s > 1.0 and hold_apart is None and all(width[a] >= OPEN_M for a in ARMS)
                    and all(pose[a][2] >= hold_z[a] + DONE_UP_M for a in ARMS)):
                out.update(result="done", why=f"held {held_s:.1f} s, let go, both hands up")
                break
        else:
            out.update(result="time_limit", why=f"{args.max_chunks} chunks without finishing")
    except StopIteration:
        pass
    out["held_s"] = round(held_s, 1)
    out["holding_now"] = any(_hold(float(getattr(robot, f"{a}_arm").get_gripper_distance())) for a in ARMS)
    (folder / "run.json").write_text(json.dumps({**out, "args": vars(args), "rows": rows}, indent=1, default=str))
    log(f"[DUAL END] {out['result']}: {out['why']}  (log {folder})")
    return out


def run_check(robot, images, args, predict_fn=None, log=print) -> int:
    """One look + one model reply + every check, NOTHING is sent to the arms."""
    predict_fn = predict_fn or (lambda payload: predict(args.server, payload))
    payload = observe(robot, images, "check" + uuid.uuid4().hex[:6], 0, args.task)
    actions = predict_fn(payload)
    try:
        plan = plan_chunk(robot, actions, args, None)
    except ValueError as exc:
        log(f"[DUAL CHECK] REFUSED: {exc}")
        return 1
    for a in ARMS:
        log(f"[DUAL CHECK] {a}: first target {np.round(plan[a][0][0, :3], 3).tolist()} -> "
            f"{np.round(plan[a][0][-1, :3], 3).tolist()}, gripper {1000 * plan[a][0][-1, 6]:.0f} mm")
    log("[DUAL CHECK] OK: every check passed for both arms (nothing moved)")
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True, help="the two-arm model server, e.g. http://<VM>:8015")
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--check", action="store_true", help="one look + one plan + every check; no motion")
    ap.add_argument("--speed", type=float, default=0.3, help="1.0 = recording speed; first tests 0.3")
    ap.add_argument("--exec-steps", type=int, default=20, help="steps of each 50-step chunk before looking again")
    ap.add_argument("--max-chunks", type=int, default=60)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--max-soft-clip-rad", type=float, default=0.02)
    ap.add_argument("--smooth-passes", type=int, default=1)
    ap.add_argument("--img-host", default="127.0.0.1")
    ap.add_argument("--no-release", action="store_true",
                    help="before 10 Dec: on 'home' after a stop, do NOT open the grippers first (open them yourself)")
    ap.add_argument("--no-seed-retry", dest="seed_retry", action="store_false",
                    help="before 10 Dec pm: exact IK only from the teacher's (clipped) seed, then partial retreat")
    ap.add_argument("--no-code-fix", dest="code_fix", action="store_false",
                    help="before 10 Dec pm: after the model, do NOT check/correct the container with the code")
    ap.add_argument("--log-dir", default=str(Path.home() / "smolvla" / "logs" / "dual"))
    args = ap.parse_args(argv)
    if not 0.05 <= args.speed <= 1.0:
        ap.error("--speed must be 0.05 .. 1.0")
    if not 1 <= args.exec_steps <= CHUNK:
        ap.error(f"--exec-steps must be 1 .. {CHUNK}")
    return args


def main(argv=None) -> int:
    """The model run; then (10 Dec add-on, --no-code-fix = before) the code checks with the head camera and, if the
    container is more than duplo_container_move.FIX_MM / FIX_DEG off its mark, grips it again and puts it right.
    The model does the move; the code only finishes it. It runs after the model's run has let go of the arms."""
    args = parse_args(argv)
    state = {}
    images = open_images(args.img_host)                # ONE camera connection for the model and the code check:
    try:                                               # the camera library cannot open a 2nd after closing the 1st
        rc = _model_main(args, state, images)
        out = state.get("out")
        if args.code_fix and out is not None and out["result"] == "done":
            print("[DUAL] model done. The code now checks the container with the head camera (and puts it right if "
                  "it is off the mark):", flush=True)
            import duplo_container_move as cm
            fix_rc = cm.main(["--to", "mark", "--fixes", "1"], images=images)
            print(f"[DUAL] code check: {({0: 'on the mark', 1: 'not possible / not seen', 2: 'still off'}).get(fix_rc, fix_rc)}",
                  flush=True)
            return 0 if fix_rc == 0 else 3
        return rc
    finally:
        if hasattr(images, "close"):
            images.close()


def open_images(host: str):
    from teleimager.image_client import ImageClient
    images = ImageClient(host=host, auto_subscribe=False)
    images.start_subscriptions()
    return images


def _model_main(args, state: dict, images) -> int:
    """images: the open camera connection (main opens it and closes it after the code check too)."""
    h = check_health(args.server)
    print(f"[DUAL] model: {h.get('checkpoint')} (start noise {h.get('start_noise')})", flush=True)
    from xr_teleoperate2.robot_control.robot_dual_touch import DualTouchRobot
    robot = DualTouchRobot()
    time.sleep(2.0)
    safe, moved = True, False
    try:
        for a in ARMS:
            q = np.asarray(getattr(robot, f"{a}_arm").get_joint_positions(), dtype=float)
            if np.max(np.abs(q)) > HOME_MAX_RAD:
                print(f"[DUAL] the {a} arm is not at Home (every recording starts there). Press Home first.", flush=True)
                return 1
        if args.check:
            return run_check(robot, images, args)
        if input("Container shifted, nothing else on the table, nobody near the arms? Type go: ").strip().lower() != "go":
            return 1
        moved = True
        out = run(robot, images, args, log=lambda s: print(s, flush=True))
        state["out"] = out
        safe = not out["holding_now"]
        if safe:
            try:
                lift_both(robot, args)
            except ValueError as exc:
                print(f"[DUAL] straight up not possible ({exc}); going Home from here", flush=True)
        return 0 if out["result"] == "done" else 2
    except KeyboardInterrupt:
        print("\n[DUAL] Ctrl+C: nothing more is sent.", flush=True)
        safe = False
        return 130
    finally:
        holding = any(_hold(float(getattr(robot, f"{a}_arm").get_gripper_distance())) for a in ARMS)
        if not moved:
            pass                                     # nothing was sent: the arms stay where they are
        elif safe and not holding:
            robot.go_home()
            time.sleep(4.0)
        else:
            if args.no_release:                      # before 10 Dec: the operator opens the grippers
                print("[DUAL] STOPPED. A hand may hold the container. Support it, open the grippers from the teleop "
                      "tool, then type 'home' only when both hands are clear and above the walls.", flush=True)
                if dc.ask("Type 'home' (both arms go Home) or 'off': ", {"home", "off"}) == "home":
                    robot.go_home()
                    time.sleep(4.0)
            else:
                print("[DUAL] STOPPED. A hand may hold the container. 'home' = both grippers open where they are, "
                      f"hands go {100 * LIFT_DONE_M:.0f} cm straight up, then Home. The container is let go: make "
                      "sure it rests on the table (or support it).", flush=True)
                if dc.ask("Type 'home' (open, lift, Home) or 'off': ", {"home", "off"}) == "home":
                    release_then_home(robot, args, log=lambda s: print(s, flush=True))
        for fn in (getattr(robot, "disconnect", None), getattr(robot, "cleanup", None)):
            if callable(fn):
                fn()
                break


if __name__ == "__main__":
    raise SystemExit(main())
