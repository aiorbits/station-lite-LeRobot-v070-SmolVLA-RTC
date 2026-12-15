r"""Container back to its mark: the MODEL grips, the CODE carries (10 Dec 2026). Add-on; nothing old changed.

    python -B src/duplo_container_hybrid.py --server http://<VM>:8015              (robot, from ~/smolvla)
    python -B src/duplo_container_hybrid.py --server http://<VM>:8015 --speed 0.5 --carry-slow 1.0
    --no-code-fix   skip the camera check + correction at the end

Like the cork-pad picks (model approaches + grips, code does the rest), for the two-arm container move:
  1. LOOK    head camera, arms at Home: where the container is (x, y, turn). Not seen / already on the mark = stop.
  2. GRIP    the two-arm model (duplo_dual_client: same server, checks, seed retry) reaches both hands to the end walls
             and closes. The moment its plan closes BOTH grippers, that chunk is cut a few steps later and the hands
             are HELD STILL while the fingers close (the model's own lift is not used).
  3. CARRY   code: both hands move as ONE rigid piece by exactly the container's shift + turn (start -> mark), so it
             does not matter where on the walls the model gripped: lift 4.5 cm, glide to the mark (one flowing move,
             rounded corners), slow landing, open, straight up 10 cm, Home. Every point of both arms is checked with
             the teacher's check BEFORE the carry starts (duplo_container_move.preflight); not possible = let go, Home.
  4. CHECK   (default on) duplo_container_move --to mark: the camera looks; more than 8 mm / 2.5 deg off = fix once.

Why: 10 Dec runs 2-5 - the model's hands let go within 2-11 mm of the recordings' spot, yet the box ended 2-4 cm off
(run 5: hands moved 5 cm, box ~0.6 cm = the fingers slid along the walls while the box was dragged on the table).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import uuid
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import duplo_client as dc                  # noqa: E402
import duplo_container                     # noqa: E402
import duplo_container_move as mv          # noqa: E402
import duplo_dual_client as dd             # noqa: E402

ARMS = dd.ARMS
CLOSE_CMD_M = 0.030          # the model's gripper target below this on BOTH arms = it is closing on the walls
CLOSE_EXTRA_STEPS = 12       # the cut chunk runs this many steps past that point (hands held still, fingers closing)
FINGERS_SETTLE_S = 0.5       # then wait this long before the widths are read
CARRY_SLOW = 1.0             # duplo_container_move's carry pace x this (its own runs use --slow 2; 1.0 = its 1x)
UP_S = 2.0                   # straight up after letting go
# 10 Dec ~15:40 (user: "be in the middle of the outer wall and both hands aligned"; 15:34 log: model's fingers 1.9 cm
# and 5.4 cm off the end walls' middle): the model only brings the hands NEAR; the moment its plan starts closing, the
# code puts both hands on the exact middle of the end walls (the code mover's grip) and closes. --model-closes = before.
OPEN_CUT_M = 0.060           # the model's gripper target below this on BOTH arms = it is about to close: stop there
NEAR_MAX_M = 0.15            # a fingertip further than this from its wall's middle = the model did not get near: stop
                             # (16:23: 85 mm refused at 0.08; the model closes 3-9 cm off the middle as a habit - 16:02
                             # 70 mm. The move over is 3 cm above the grip = ~2 cm above the rim, so it clears the walls)
ONTO_UP_M = 0.03             # onto the wall middle: via this far above it, then straight down
ONTO_SPEED_MPS = 0.05
# 11 Dec (user video 11:04: "three big jerks from the start", "hands overshoot the middle, then refix - just use code to
# always fix to the middle"; 16:38 log: plan 0 stands still 7 steps then jumps 41 mm in ONE step; high above the box the
# model's fingertips were already 2-4 cm from the wall middles, then the left drifted to 8 cm while going down):
JUMP_M = 0.015               # one step longer than this = a jump: spread it over the still steps before it (same timing)
STILL_M = 0.003              # a step shorter than this = standing still
TAKEOVER_M = 0.06            # both fingertips this close (top view) to their wall middles = the code takes over there
# 14 Dec (user: "grip not centred", "don't reach so far, code take over faster"; run 143331: the second look was "not
# seen clearly" - the hands were low over the box - so the grip used the first look; the box ended 9 mm off; the model's
# left hand was 109 mm from its wall when it started closing, so the 6 cm takeover never came). HIGH LOOK (default;
# --no-high-look = before): the code takes over once both fingertips are within HIGH_TAKEOVER_M (top view) - in the 17
# takes that is steps 46-87 of 183-319, hands still 24-32 cm up - then moves both hands LOOK_UP_M above the wall middles
# of the first look (the hands-up check sees the box clearly from there), looks again, and goes down onto the middles of
# THAT look.
HIGH_TAKEOVER_M = 0.15
LOOK_UP_TRIES_M = (0.10, 0.08, 0.06)
LOOK_SETTLE_S = 0.4
JOIN_PIECES = True           # carry + landing, open + up: one move each (--split-pieces = before)
UP_TRIES_M = (0.100, 0.080, 0.060)   # how far up after letting go: first that the arms can do (the walls need ~5 cm;
                                     # 10 Dec replays: 2/17 model grips could not go 10 cm straight up at the mark)


# ---- 3. the rigid carry ----------------------------------------------------------------------------------------------
def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def carried_pose(arm: str, pose0, box0, box, prev_rpy=None) -> np.ndarray:
    """The wrist pose (arm frame, 6) that keeps this hand where it was on the container, with the container moved from
    box0 = (x, y, heading) to box = (x, y, up, heading). Rigid: the hand turns with the container about its centre."""
    p0 = np.asarray(pose0[:6], dtype=float)
    w0 = p0[:3] + np.array([0.0, dd.BASE_Y[arm], 0.0])                    # wrist in the world
    R = _rz(box[3] - box0[2])
    w = np.array([box[0], box[1], 0.0]) + R @ (w0 - np.array([box0[0], box0[1], 0.0]))
    w[2] = w0[2] + box[2]
    rot = R @ dc._rot(p0[3:6])
    rpy = dc._rpy(rot, p0[3:6] if prev_rpy is None else prev_rpy)
    return np.r_[w - np.array([0.0, dd.BASE_Y[arm], 0.0]), rpy]


def join_steps(steps: list, pairs=(("lift, carry, most of the way down", "land (slow)"), ("open", "straight up"))) -> list:
    """10 Dec 16:02 (user: still jerky; log: the arms paused 0.7-1.2 s between the code's pieces): join a piece with
    the next one into ONE sent move - the timing inside each stays (same points per second), so the landing is still
    slow, only the stop + ease-in between them is gone. --split-pieces = before."""
    out = []
    for label, secs, per_arm in steps:
        if out and (out[-1][0].split(" + ")[-1], label) in pairs:
            l0, s0, p0 = out[-1]
            out[-1] = (f"{l0} + {label}", s0 + secs, {a: np.vstack([p0[a], per_arm[a]]) for a in per_arm})
        else:
            out.append((label, secs, per_arm))
    return out


def carry_steps(held: dict, box0, goal, slow: float = CARRY_SLOW, up_m: float = mv.ABOVE_M) -> list:
    """Steps (label, secs, {arm: (n, 7) poses + gripper}) for duplo_container_move.preflight / run:
    lift + carry + most of the way down (one flow), slow landing, open, straight up."""
    def n_of(secs):
        return max(8, int(round(secs * dc.RATE_HZ)))

    boxes = [(box0[0], box0[1], 0.0, box0[2]), (box0[0], box0[1], mv.LIFT_M, box0[2]),
             (goal[0], goal[1], mv.LIFT_M, goal[2]), (goal[0], goal[1], mv.SET_DOWN_M + mv.LAND_FROM_M, goal[2])]
    pts = np.asarray(boxes, dtype=float)
    pts[:, 3] *= mv.TURN_AS_M
    secs = max(3.5, mv._path_len(pts) / mv.CARRY_SPEED_MPS) * slow
    n = n_of(secs)
    path, _ = mv._glide(pts, n)
    path[:, 3] /= mv.TURN_AS_M
    carry = {}
    for a in ARMS:
        out, prev = np.empty((n, 7)), None
        for i, b in enumerate(path):
            out[i, :6] = carried_pose(a, held[a], box0, b, prev)
            prev = out[i, 3:6]
        out[:, 6] = mv.GRIP_SHUT_M
        carry[a] = out
    steps = [("lift, carry, most of the way down", secs, carry)]
    down = {a: carried_pose(a, held[a], box0, (goal[0], goal[1], mv.SET_DOWN_M, goal[2]), carry[a][-1, 3:6])
            for a in ARMS}
    secs = mv.LAND_S * slow
    steps.append(("land (slow)", secs, {a: mv._straight(carry[a][-1], np.r_[down[a], 0.0], mv.GRIP_SHUT_M,
                                                        mv.GRIP_SHUT_M, n_of(secs)) for a in ARMS}))
    secs = 1.0 * slow
    steps.append(("open", secs, {a: mv._straight(np.r_[down[a], 0.0], np.r_[down[a], 0.0], mv.GRIP_SHUT_M,
                                                 mv.GRIP_OPEN_M, n_of(secs)) for a in ARMS}))
    up = {a: down[a] + np.r_[0.0, 0.0, up_m, 0.0, 0.0, 0.0] for a in ARMS}
    secs = UP_S * slow
    steps.append(("straight up", secs, {a: mv._straight(np.r_[down[a], 0.0], np.r_[up[a], 0.0], mv.GRIP_OPEN_M,
                                                        mv.GRIP_OPEN_M, n_of(secs)) for a in ARMS}))
    return steps if not JOIN_PIECES else join_steps(steps)


# ---- 2. the model's grip ---------------------------------------------------------------------------------------------
def cut_at_close(actions: np.ndarray, exec_steps: int):
    """(actions, steps to run, closing?) - if BOTH grippers' targets go below CLOSE_CMD_M within the steps that would
    run, keep the hands where they are at that point and run only CLOSE_EXTRA_STEPS more (fingers close, no lift)."""
    g = actions[:exec_steps, [6, 13]]
    both = np.flatnonzero((g < CLOSE_CMD_M).all(axis=1))
    if len(both) == 0:
        return actions, exec_steps, False
    k = int(both[0])
    n = min(dd.CHUNK, k + CLOSE_EXTRA_STEPS)
    acts = np.asarray(actions, dtype=float).copy()
    acts[k:n, 0:6] = acts[k, 0:6]
    acts[k:n, 7:13] = acts[k, 7:13]
    acts[k:n, 6] = np.minimum(acts[k:n, 6], acts[k, 6])
    acts[k:n, 13] = np.minimum(acts[k:n, 13], acts[k, 13])
    return acts, n, True


def ease_joint_jumps(plan: dict, log=None) -> dict:
    """On the CHECKED joint waypoints: a step where a hand moves more than JUMP_M is spread over the standing-still
    steps just before it (at most 10), cosine-shaped, in joint space - between two checked joint sets every joint stays
    inside its limits, and the steps only get smaller. Same number of steps (timing unchanged)."""
    out = {}
    for j, a in enumerate(ARMS):
        seg, wps, grips = plan[a]
        wps = np.asarray(wps, dtype=float).copy()
        d = np.linalg.norm(np.diff(np.asarray(seg, dtype=float)[:, :3], axis=0), axis=1)
        for k in np.flatnonzero(d > JUMP_M):
            s0 = k
            while s0 > 0 and k - s0 < 10 and d[s0 - 1] < STILL_M:
                s0 -= 1
            if k - s0 < 2:
                continue
            w = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, k + 2 - s0))
            wps[s0:k + 2] = wps[s0] + w[:, None] * (wps[k + 1] - wps[s0])
            if log:
                log(f"[EASE] {a} hand: a {1000 * d[k]:.0f} mm jump at step {k} spread over steps {s0}-{k + 1}")
        out[a] = (seg, wps.tolist(), grips)
    return out


def ease_jumps(actions: np.ndarray, log=None) -> np.ndarray:
    """(not used: hand-space version - the straight line near Home is not reachable; kept for reference)"""
    acts = np.asarray(actions, dtype=float).copy()
    for j in range(2):
        p = acts[:, 7 * j:7 * j + 3]
        d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        for k in np.flatnonzero(d > JUMP_M):
            s0 = k
            while s0 > 0 and k - s0 < 10 and d[s0 - 1] < STILL_M:
                s0 -= 1
            if k - s0 < 2:
                continue
            w = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, k + 2 - s0))
            a0, a1 = acts[s0, 7 * j:7 * j + 6].copy(), acts[k + 1, 7 * j:7 * j + 6].copy()
            acts[s0:k + 2, 7 * j:7 * j + 3] = a0[:3] + w[:, None] * (a1[:3] - a0[:3])
            acts[s0:k + 2, 7 * j + 3:7 * j + 6] = dc.slerp_euler(a0[3:6], a1[3:6], w)
            if log:
                log(f"[EASE] {ARMS[j]} hand: a {1000 * d[k]:.0f} mm jump at step {k} spread over steps {s0}-{k + 1}")
    return acts


def cut_at_takeover(actions: np.ndarray, exec_steps: int, box, radius: float = TAKEOVER_M):
    """(step, True) at the first step where BOTH fingertips are within TAKEOVER_M of their wall middles (top view);
    else (exec_steps, False)."""
    want = {a: dd.tip_xy(a, mv.hand_pose(a, box, 0.0, (0.0, 0.0, 0.0))) for a in ARMS}
    for k in range(min(exec_steps, len(actions))):
        if all(np.linalg.norm(dd.tip_xy(a, actions[k, 7 * j:7 * j + 6]) - want[a]) <= radius
               for j, a in enumerate(ARMS)):
            return k, True
    return exec_steps, False


def cut_before_close(actions: np.ndarray, exec_steps: int):
    """(steps to run, about to close?) - stop at the first step where BOTH grippers' targets go below OPEN_CUT_M."""
    g = actions[:exec_steps, [6, 13]]
    both = np.flatnonzero((g < OPEN_CUT_M).all(axis=1))
    return (int(both[0]), True) if len(both) else (exec_steps, False)


# ---- 2a. no stop between the model's plans (10 Dec add-on; --no-prefetch = before) ---------------------------------
# The cork client's way (duplo_client.take_prefetch, the teacher's --async-prefetch): while a plan still runs, look
# PREFETCH_LEAD_S before its end and ask the model for the next one; when it comes back, drop the steps the arms have
# already passed since that look, cross-fade the first BLEND steps from the old plan into the new, and hand it over
# just before the old one ends - the arms go straight on. Too late / too far from the hands = stop, look again.
PREFETCH_LEAD_S = 0.8          # the VM answers in ~0.5-0.7 s
BLEND_STEPS = 8


def _blend(old_tail, new, n):
    out = np.asarray(new, dtype=float).copy()
    old_tail = np.asarray(old_tail, dtype=float)
    n = int(min(n, len(old_tail), len(out)))
    if n <= 0:
        return out
    w = (np.arange(1, n + 1) / (n + 1.0))[:, None]
    d = out[:n] - old_tail[:n]
    for k in (3, 10):
        d[:, k:k + 3] = (d[:, k:k + 3] + np.pi) % (2 * np.pi) - np.pi
    out[:n] = old_tail[:n] + w * d
    return out


def take_prefetch(pending, robot, args, i, log=print):
    """The plan asked for while the last one ran -> (actions, payload), or (None, None) = look again."""
    future, payload, t_obs, old_tail = pending
    try:
        raw = np.asarray(future.result(timeout=dc.PREFETCH_WAIT_S), dtype=float)
    except Exception as exc:                                   # noqa: BLE001
        future.cancel()
        log(f"[PREFETCH {i}] miss ({type(exc).__name__}); looking again")
        return None, None, None
    k = int(round((time.monotonic() - t_obs) * dc.RATE_HZ * args.speed))
    if k > dc.PREFETCH_MAX_SKIP:
        log(f"[PREFETCH {i}] miss ({k} steps out of date); looking again")
        return None, None, None
    actions = np.vstack([raw[k:], np.repeat(raw[-1:], k, axis=0)]) if k else raw
    if old_tail is not None and len(old_tail):
        actions = _blend(old_tail, actions, BLEND_STEPS)
    for j, a in enumerate(ARMS):
        pos, _ = getattr(robot, f"{a}_arm").get_ee_pose_euler()
        gap = float(np.linalg.norm(actions[0, 7 * j:7 * j + 3] - np.asarray(pos, dtype=float).reshape(3)))
        if gap > dc.PREFETCH_MAX_GAP_M:
            log(f"[PREFETCH {i}] miss (the {a} plan starts {1000 * gap:.0f} mm from the hand); looking again")
            return None, None, None
    log(f"[PREFETCH {i}] hit: asked {1000 * (time.monotonic() - t_obs):.0f} ms ago, skipped {k} passed steps")
    return actions, payload, len(raw) - k


def model_grip(robot, images, args, predict_fn=None, log=print, sleep=time.sleep) -> dict:
    """The model loop of duplo_dual_client.run, up to the moment both hands hold. Returns
    {"result": gripped|missed|stopped|time_limit, "why", "chunks", "held": {arm: pose6} (gripped only)}."""
    predict_fn = predict_fn or (lambda payload: dd.predict(args.server, payload))
    session = uuid.uuid4().hex[:12]
    folder = Path(args.log_dir) / time.strftime("hybrid_%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    limit_s, t0 = dd.TIME_LIMIT_S / args.speed, time.monotonic()
    out = {"result": "time_limit", "why": "", "chunks": 0, "log_dir": str(folder)}
    import concurrent.futures
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="hybrid-predict")
    try:
        return _model_loop(robot, images, args, predict_fn, log, sleep, session, folder, limit_s, t0, out, pool)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _model_loop(robot, images, args, predict_fn, log, sleep, session, folder, limit_s, t0, out, pool) -> dict:
    pending, seq = None, 0
    for i in range(args.max_chunks):
        if time.monotonic() - t0 > limit_s:
            out["why"] = f"{limit_s:.0f} s without both hands holding"
            break
        actions, real = None, None
        if pending is not None:
            actions, payload, real = take_prefetch(pending, robot, args, i, log)
            pending = None
        if actions is None:
            payload = dd.observe(robot, images, session, seq, args.task)
            seq += 1
            actions = predict_fn(payload)
        # 10 Dec 16:02 fix: a prefetched plan is the model's 50 steps minus the k already passed, padded with its last
        # point; running 40 ran into that padding -> the arms stopped at every plan's end. Run only real steps, and
        # leave BLEND_STEPS real ones for the cross-fade into the next plan.
        exec_now = args.exec_steps if real is None else max(6, min(args.exec_steps, real - BLEND_STEPS))
        if getattr(args, "code_grip", False):
            n, near = cut_before_close(actions, exec_now)
            if getattr(args, "early_takeover", False) and getattr(args, "box", None) is not None:
                n2, over = cut_at_takeover(actions, exec_now, args.box)
                if over and n2 <= n:
                    n, near = n2, True
                    log(f"[TAKEOVER] plan {i} step {n2}: both hands within {100 * TAKEOVER_M:.0f} cm of the wall "
                        f"middles - the code goes straight onto them from here")
            if getattr(args, "high_look", False) and getattr(args, "box", None) is not None:
                n3, over3 = cut_at_takeover(actions, exec_now, args.box, HIGH_TAKEOVER_M)
                if over3 and n3 <= n:
                    n, near = n3, True
                    log(f"[TAKEOVER HIGH] plan {i} step {n3}: both hands within {100 * HIGH_TAKEOVER_M:.0f} cm of the "
                        f"wall middles, still high - the code takes over: up over the walls, look again, grip")
            acts, closing = actions, False
            if near and n < 3:                       # already there: nothing worth sending
                out.update(result="near", why=f"chunk {i}: the model starts closing; the code takes over",
                           held={a: dc._pose_now(getattr(robot, f"{a}_arm")) for a in ARMS}, chunks=i)
                break
        else:
            near = False
            acts, n, closing = cut_at_close(actions, exec_now)
        run_args = argparse.Namespace(**{**vars(args), "exec_steps": n,
                                         "initial_retreat": args.max_initial_retreat_targets if i == 0 else 0})
        try:
            plan = dd.plan_chunk(robot, acts, run_args, None)
            if getattr(args, "ease_jumps", False):
                plan = ease_joint_jumps(plan, log)
        except ValueError as exc:
            out.update(result="stopped", why=f"chunk {i} refused: {exc}")
            np.savez(folder / f"chunk_{i:02d}_refused.npz", state=payload["state"], actions=actions)
            break
        np.savez(folder / f"chunk_{i:02d}.npz", state=payload["state"], actions=actions,
                 sent=np.concatenate([plan[a][0] for a in ARMS], axis=1))
        secs = n / dc.RATE_HZ / args.speed
        log(f"[GRIP {i}] {n} steps {secs:.2f} s" + ("  closing: hands held still while the fingers close" if closing else ""))
        dd.send_both(robot, plan, secs)
        if getattr(args, "prefetch", False) and not near and not closing and n == exec_now                 and secs > PREFETCH_LEAD_S + 0.3:
            t_sent = time.monotonic()
            sleep(secs - PREFETCH_LEAD_S)
            t_obs = time.monotonic()
            p_payload = dd.observe(robot, images, session, seq, args.task)
            seq += 1
            pending = (pool.submit(predict_fn, p_payload), p_payload, t_obs, np.asarray(acts, dtype=float)[n:].copy())
            rest = secs - (time.monotonic() - t_sent) - dc.PREFETCH_SEND_EARLY_S
            if rest > 0:
                sleep(rest)
        else:
            sleep(secs + 0.05)
        out["chunks"] = i + 1
        pose = {a: dc._pose_now(getattr(robot, f"{a}_arm")) for a in ARMS}
        for a in ARMS:
            err = float(np.linalg.norm(pose[a][:3] - plan[a][0][-1, :3]))
            if err > dd.MAX_TRACK_ERR_M:
                out.update(result="stopped", why=f"the {a} hand is {1000 * err:.0f} mm from where it was sent")
                return out
        if near:
            out.update(result="near", why=f"chunk {i}: the model starts closing; the code takes over",
                       held={a: dc._pose_now(getattr(robot, f"{a}_arm")) for a in ARMS})
            break
        if closing:
            sleep(FINGERS_SETTLE_S)
            width = {a: float(getattr(robot, f"{a}_arm").get_gripper_distance()) for a in ARMS}
            if all(dd._hold(width[a]) for a in ARMS):
                pose = {a: dc._pose_now(getattr(robot, f"{a}_arm")) for a in ARMS}
                out.update(result="gripped", why=f"both hold (L {1000 * width['left']:.0f} mm, "
                                                 f"R {1000 * width['right']:.0f} mm)", held=pose)
                break
            out.update(result="missed", why=f"closed, but not both on a wall (L {1000 * width['left']:.1f} mm, "
                                            f"R {1000 * width['right']:.1f} mm)")
            break
    return out


def _save_grip(folder, out, args, log):
    (folder / "grip.json").write_text(json.dumps({k: v for k, v in out.items() if k != "held"} | {
        "held": {a: [round(float(x), 5) for x in p] for a, p in out.get("held", {}).items()},
        "args": vars(args)}, indent=1, default=str))
    log(f"[GRIP END] {out['result']}: {out['why']}")
    return out


# ---- 2b. the code's grip on the middle of the end walls ----------------------------------------------------------------
def code_grip_steps(now: dict, box, variant, slow: float = CARRY_SLOW) -> tuple[list, dict]:
    """From where the model left the hands (open, near the walls): via ONTO_UP_M above the middle of each end wall,
    down onto it, close (quick, then slow squeeze). Returns (steps, the wrists' grip poses)."""
    def n_of(secs):
        return max(8, int(round(secs * dc.RATE_HZ)))
    low = {a: mv.hand_pose(a, box, 0.0, variant) for a in ARMS}
    over = {a: mv.hand_pose(a, box, ONTO_UP_M, variant) for a in ARMS}
    secs = max(1.5, max(mv._path_len([now[a][:3], over[a][:3], low[a][:3]]) for a in ARMS) / ONTO_SPEED_MPS) * slow
    steps = [("onto the middle of the end walls", secs,
              {a: mv._hand_glide([np.asarray(now[a][:6], dtype=float), over[a], low[a]], mv.GRIP_OPEN_M, n_of(secs))
               for a in ARMS})]
    secs = mv.NEAR_S * slow
    steps.append(("close", secs, {a: mv._straight(low[a], low[a], mv.GRIP_OPEN_M, mv.GRIP_NEAR_M, n_of(secs))
                                  for a in ARMS}))
    secs = mv.SQUEEZE_S * slow
    steps.append(("squeeze (slow)", secs, {a: mv._straight(low[a], low[a], mv.GRIP_NEAR_M, mv.GRIP_SHUT_M, n_of(secs))
                                           for a in ARMS}))
    return steps, low


def look_again(images, first, log=print):
    """The hands are open near the walls and still: look again (the model's fingers may have nudged the box).
    Not seen, or more than 3 cm / 10 deg from the first look = keep the first look."""
    try:
        look = duplo_container.judge(mv._outlines(images))
    except Exception as exc:                                   # noqa: BLE001
        log(f"[CODE GRIP] second look failed ({exc}); using the first look")
        return first
    if look.get("state") in ("missing", "blocked", None):
        log("[CODE GRIP] second look: not seen clearly; using the first look")
        return first
    box = mv.look_to_pose(look)
    d = math.hypot(box[0] - first[0], box[1] - first[1])
    turn = math.degrees((box[2] - first[2] + math.pi / 2) % math.pi - math.pi / 2)
    if d > 0.03 or abs(turn) > 10:
        log(f"[CODE GRIP] second look {100 * d:.1f} cm / {turn:+.1f} deg from the first: odd, using the first look")
        return first
    log(f"[CODE GRIP] second look: box moved {1000 * d:.0f} mm / {turn:+.1f} deg since the first look; using it")
    return box


def high_look(robot, images, args, now: dict, start, log=print):
    """14 Dec: both hands to LOOK_UP_M above the first look's wall middles (open), then the head camera looks again
    with nothing low over the box. Returns (box, hands' poses now) - the first look if this height cannot be reached."""
    for up in LOOK_UP_TRIES_M:
        over = {a: mv.hand_pose(a, start, up, (0.0, 0.0, 0.0)) for a in ARMS}
        secs = max(1.2, max(mv._path_len([now[a][:3], over[a][:3]]) for a in ARMS) / ONTO_SPEED_MPS * 0.5) * args.carry_slow
        n = max(8, int(round(secs * dc.RATE_HZ)))
        step = [(f"up over the walls to look ({100 * up:.0f} cm)", secs,
                 {a: mv._hand_glide([np.asarray(now[a][:6], dtype=float), over[a]], mv.GRIP_OPEN_M, n) for a in ARMS})]
        try:
            plan = mv.preflight(robot, step, margin=args.margin, soft_clip=args.max_soft_clip_rad)
        except ValueError as exc:
            log(f"[HIGH LOOK] {100 * up:.0f} cm over the walls not possible ({str(exc)[:80]})")
            continue
        mv.run(robot, plan, log=log)
        time.sleep(LOOK_SETTLE_S)
        box = look_again(images, start, log) if images is not None else start
        return box, {a: dc._pose_now(getattr(robot, f"{a}_arm")) for a in ARMS}
    log("[HIGH LOOK] could not get the hands up over the walls: the grip uses the look from where they are")
    return (look_again(images, start, log) if images is not None else start), now


def code_grip_and_carry(robot, images, args, g, start, goal, log=print) -> dict:
    if getattr(args, "high_look", False):
        for a in ARMS:
            far = float(np.linalg.norm(dd.tip_xy(a, g["held"][a]) - dd.tip_xy(a, mv.hand_pose(a, start, 0.0, (0, 0, 0)))))
            log(f"[CODE GRIP] {a} fingertip {1000 * far:.0f} mm from its wall's middle when the code takes over")
            if far > max(args.near_max_cm / 100.0, HIGH_TAKEOVER_M + 0.05):     # it takes over at 15 cm, high up
                Path(g["log_dir"], "carry.json").write_text(json.dumps({"start": start, "box": start, "goal": goal}))
                return {**g, "result": "not_near", "why": f"the model left the {a} hand {100 * far:.0f} cm from the wall "
                                                         f"(limit --near-max-cm {args.near_max_cm:.0f})"}
        box, now = high_look(robot, images, args, g["held"], start, log)
        g = {**g, "held": now}
    else:
        box = look_again(images, start, log) if images is not None else start
    for a in ([] if getattr(args, "high_look", False) else ARMS):      # high look: checked above, with its own limit
        far = float(np.linalg.norm(dd.tip_xy(a, g["held"][a]) - dd.tip_xy(a, mv.hand_pose(a, box, 0.0, (0, 0, 0)))))
        log(f"[CODE GRIP] {a} fingertip {1000 * far:.0f} mm from its wall's middle")
        if far > args.near_max_cm / 100.0:
            Path(g["log_dir"], "carry.json").write_text(json.dumps({"start": start, "box": box, "goal": goal}))
            return {**g, "result": "not_near", "why": f"the model left the {a} hand {100 * far:.0f} cm from the wall "
                                                     f"(limit --near-max-cm {args.near_max_cm:.0f})"}
    plan, why = None, ""
    for variant in mv.GRIP_VARIANTS:
        grip, held = code_grip_steps(g["held"], box, variant, args.carry_slow)
        for up_m in UP_TRIES_M:
            try:
                plan = mv.preflight(robot, grip + carry_steps(held, box, goal, args.carry_slow, up_m),
                                    margin=args.margin, soft_clip=args.max_soft_clip_rad)
                break
            except ValueError as exc:
                why = why or str(exc)
        if plan is not None:
            break
    if plan is None:
        return {**g, "result": "carry_not_possible", "why": f"code grip + carry not possible: {why}"}
    log(f"[CODE GRIP] grip variant {variant}: {sum(p[1] for p in plan[:3]):.1f} s onto the walls + close, then carry "
        f"{sum(p[1] for p in plan[3:]):.0f} s")
    rec = []
    try:
        mv.run(robot, plan[:3], log=log, rec=rec)                         # onto the walls, close, squeeze
        time.sleep(FINGERS_SETTLE_S)
        width = {a: float(getattr(robot, f"{a}_arm").get_gripper_distance()) for a in ARMS}
        if not all(dd._hold(width[a]) for a in ARMS):
            return {**g, "result": "missed", "why": f"code grip: not both on a wall (L {1000 * width['left']:.1f} mm, "
                                                    f"R {1000 * width['right']:.1f} mm)", "held": held}
        log(f"[CODE GRIP] both hold (L {1000 * width['left']:.0f} mm, R {1000 * width['right']:.0f} mm)")
        mv.run(robot, plan[3:], log=log, rec=rec)
    except RuntimeError as exc:
        return {**g, "result": "stopped", "why": f"code grip / carry: {exc}"}
    finally:
        Path(g["log_dir"], "carry.json").write_text(json.dumps({"start": start, "box": box, "goal": goal,
                                                                "variant": variant, "rows": rec}, default=str))
    return {**g, "result": "placed", "why": "code grip on the wall middles, carried, let go, hands up",
            "held": held, "plan": plan, "steps": None}


# ---- the whole run ---------------------------------------------------------------------------------------------------
def look_start(images) -> tuple[dict, tuple]:
    look = duplo_container.judge(mv._outlines(images))
    return look, mv.look_to_pose(look)


def hybrid(robot, images, args, look, start, predict_fn=None, log=print, sleep=time.sleep) -> dict:
    """GRIP with the model, then the code's rigid CARRY. Returns {"result": placed|...|stopped, "why", ...}.
    The arms end at Home on placed; otherwise the caller decides (holding = ask a person)."""
    goal = mv.goal_pose("mark")
    args = argparse.Namespace(**{**vars(args), "box": start})
    g = model_grip(robot, images, args, predict_fn, log, sleep)
    _save_grip(Path(g["log_dir"]), g, args, log)
    if g["result"] == "near":
        return code_grip_and_carry(robot, images, args, g, start, goal, log)
    if g["result"] != "gripped":
        return g
    plan, why = None, ""
    for up_m in UP_TRIES_M:
        steps = carry_steps(g["held"], start, goal, args.carry_slow, up_m)
        try:
            plan = mv.preflight(robot, steps, margin=args.margin, soft_clip=args.max_soft_clip_rad)
            break
        except ValueError as exc:
            why = why or str(exc)
    if plan is None:
        return {**g, "result": "carry_not_possible", "why": f"code carry not possible: {why}"}
    total = sum(p[1] for p in plan)
    log(f"[CARRY] start x={start[0]:.3f} y={start[1]:.3f} turn={math.degrees(start[2]):.1f} -> mark x={goal[0]:.3f} "
        f"y={goal[1]:.3f} turn={math.degrees(goal[2]):.1f}: {len(plan)} pieces, {total:.0f} s")
    rec = []
    try:
        mv.run(robot, plan, log=log, rec=rec)
    except RuntimeError as exc:
        return {**g, "result": "stopped", "why": f"carry: {exc}", "carry_log": rec}
    finally:
        Path(g["log_dir"], "carry.json").write_text(json.dumps({"start": start, "goal": goal, "rows": rec},
                                                               default=str))
    return {**g, "result": "placed", "why": f"carried {total:.0f} s, let go, hands up", "steps": steps, "plan": plan}


# ---- 4. check with the hands still up (10 Dec add-on; --look-at-home = before) ----------------------------------------
def look_and_fix(robot, images, args, log=print) -> str:
    """Hands just let go and are up above the box (the recordings: the head camera sees the outline normally then).
    Look; within --fix-mm / --fix-deg = 'in_place'. Else the code mover's own checked move (over the walls and down,
    grip, carry, land, open, up) STRAIGHT FROM HERE - no trip Home - and look again, up to --fixes times.
    Returns in_place | still_off | not_seen (caller goes Home and looks the old way) | not_possible | stopped."""
    goal, goal_look = mv.goal_pose("mark"), mv._goal_look("mark")
    for attempt in range(args.fixes + 1):
        mv.wait_still(robot)
        look = duplo_container.judge(mv._outlines(images))
        if look["state"] in ("missing", "blocked"):
            log(f"[HYBRID CHECK] hands up: the camera does not see the box clearly ({look.get('text', '')})")
            return "not_seen"
        mm, deg = mv._off_by(look, goal_look)
        log(f"[HYBRID CHECK] hands up: {mm:.0f} mm and {deg:+.1f} deg from the mark ({look.get('text', '')})")
        if mm <= args.fix_mm and abs(deg) <= args.fix_deg:
            return "in_place"
        if attempt == args.fixes:
            return "still_off"
        start = mv.look_to_pose(look)
        plan, variant = mv.find_plan(robot, start, goal, args.carry_slow)
        if plan is None:
            log(f"[HYBRID FIX] not possible from here: {variant}")
            return "not_possible"
        log(f"[HYBRID FIX] {attempt + 1}: from x={start[0]:.3f} y={start[1]:.3f} turn={math.degrees(start[2]):.1f}, "
            f"grip {variant}, {sum(p[1] for p in plan):.0f} s, starting from the hands up (no Home)")
        try:
            mv.run(robot, plan, log=log, rec=[])
        except RuntimeError as exc:
            log(f"[HYBRID FIX] stopped: {exc}")
            return "stopped"
    return "still_off"


def look_at_home(images, log=print) -> None:
    """Arms at Home: one more look, only printed - shows whether the hands-up look agrees with the old way."""
    look = duplo_container.judge(mv._outlines(images))
    if look["state"] not in ("missing", "blocked"):
        mm, deg = mv._off_by(look, mv._goal_look("mark"))
        log(f"[HYBRID CHECK] at Home (for comparison): {mm:.0f} mm and {deg:+.1f} deg from the mark")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True, help="the two-arm model server, e.g. http://<VM>:8015")
    ap.add_argument("--task", default=dd.TASK)
    ap.add_argument("--speed", type=float, default=0.5, help="the model's part: 1.0 = recording speed")
    ap.add_argument("--exec-steps", type=int, default=40, help="steps of each 50-step chunk before looking again")
    ap.add_argument("--carry-slow", type=float, default=CARRY_SLOW,
                    help="the code carry's pace: 1.0 = duplo_container_move at --slow 1; 2.0 = its usual first runs")
    ap.add_argument("--max-chunks", type=int, default=40)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--max-soft-clip-rad", type=float, default=0.02)
    ap.add_argument("--smooth-passes", type=int, default=1)
    ap.add_argument("--near-mm", type=float, default=10.0,
                    help="OUR rule: a pose the exact IK cannot reach is accepted if the teacher's retreat pose misses it "
                         "by <= this many mm (and --near-deg); limits + steps still checked. 0 = off (exact only)")
    ap.add_argument("--near-deg", type=float, default=3.0)
    ap.add_argument("--max-initial-retreat-targets", type=int, default=0,
                    help="first chunk only: up to this many of its FIRST targets may be the teacher's close-enough "
                         "(retreat) pose - right at Home the right arm's joint 2 sits on its limit band (10 Dec 14:52: "
                         "targets 0-2 refused). Still limit + step checked. 0 = exact only (before). Teacher's max: 3")
    ap.add_argument("--no-seed-retry", dest="seed_retry", action="store_false")
    ap.add_argument("--no-code-fix", dest="code_fix", action="store_false",
                    help="no camera check + correction at the end")
    ap.add_argument("--no-high-look", dest="high_look", action="store_false",
                    help="14 Dec: before = no takeover at 15 cm, no look from 10 cm over the walls (the grip uses the look "
                         "taken with the hands low over the box, or the first look)")
    ap.add_argument("--no-early-takeover", dest="early_takeover", action="store_false",
                    help="before: the code takes over only when the model starts closing (its hands may dip first)")
    ap.add_argument("--no-ease-jumps", dest="ease_jumps", action="store_false",
                    help="before: the model's plans are sent as they are (one 4 cm jump in the first plan)")
    ap.add_argument("--near-max-cm", type=float, default=100 * NEAR_MAX_M,
                    help="code grip: the model's fingertip at most this far from its wall's middle (before: 8)")
    ap.add_argument("--split-pieces", action="store_true",
                    help="before: the code's carry, landing, opening and going up as separate moves (stops between)")
    ap.add_argument("--no-prefetch", dest="prefetch", action="store_false",
                    help="before: the arms stop after each model plan while the next one is asked for")
    ap.add_argument("--model-closes", dest="code_grip", action="store_false",
                    help="before: the model closes the grippers wherever its hands are (code_grip off)")
    ap.add_argument("--fix-mm", type=float, default=15.0,
                    help="the end check fixes the box only if it is further than this from the mark (code mover: 8)")
    ap.add_argument("--fix-deg", type=float, default=1.5,
                    help="turned more than this from the mark = fix (10 Dec 16:10 user: 1.5 for consistency; before 2.5)")
    ap.add_argument("--fixes", type=int, default=1, help="corrections at most")
    ap.add_argument("--look-at-home", action="store_true",
                    help="the check the old way: arms Home, then duplo_container_move --to mark")
    ap.add_argument("--img-host", default="127.0.0.1")
    ap.add_argument("--log-dir", default=str(Path.home() / "smolvla" / "logs" / "dual"))
    args = ap.parse_args(argv)
    global JOIN_PIECES
    JOIN_PIECES = not args.split_pieces
    if not 0.05 <= args.speed <= 1.0:
        ap.error("--speed must be 0.05 .. 1.0")
    if not 1 <= args.exec_steps <= dd.CHUNK:
        ap.error(f"--exec-steps must be 1 .. {dd.CHUNK}")
    if not (0 <= args.near_mm <= 15 and 0 <= args.near_deg <= 5):
        ap.error("--near-mm must be 0 .. 15 and --near-deg 0 .. 5")
    if not 0 <= args.max_initial_retreat_targets <= 3:
        ap.error("--max-initial-retreat-targets must be 0 .. 3 (the teacher's limit)")
    if not (0 <= args.fix_mm <= 50 and 0 <= args.fix_deg <= 10 and 0 <= args.fixes <= 3):
        ap.error("--fix-mm 0 .. 50, --fix-deg 0 .. 10, --fixes 0 .. 3")
    if not 0.5 <= args.carry_slow <= 3.0:
        ap.error("--carry-slow must be 0.5 .. 3.0")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    h = dd.check_health(args.server)
    print(f"[HYBRID] model: {h.get('checkpoint')}", flush=True)
    images = dd.open_images(args.img_host)
    try:
        look, start = look_start(images)
        print(f"[HYBRID LOOK] {look.get('text', look)}", flush=True)
        if look["state"] in ("missing", "blocked"):
            return 1
        mm, deg = mv._off_by(look, mv._goal_look("mark"))
        if mm <= mv.FIX_MM and abs(deg) <= mv.FIX_DEG:
            print("[HYBRID] already on the mark; nothing to move.", flush=True)
            return 0
        rc, out = _arms(args, images, look, start)
        if out is not None and out.get("fix") in ("in_place", "still_off", "not_possible", "stopped"):
            return {"in_place": 0, "still_off": 3}.get(out["fix"], 2)
        if out is not None and out["result"] == "placed" and args.code_fix:
            print("[HYBRID] placed. The code checks the mark with the head camera, arms at Home "
                  f"(fixes it once if more than {args.fix_mm:.0f} mm / {args.fix_deg} deg off):", flush=True)
            mv.FIX_MM, mv.FIX_DEG = args.fix_mm, args.fix_deg        # this run only
            fix_rc = mv.main(["--to", "mark", "--fixes", str(args.fixes)], images=images)
            print(f"[HYBRID] check: {({0: 'on the mark', 1: 'not possible / not seen', 2: 'still off'}).get(fix_rc, fix_rc)}",
                  flush=True)
            return 0 if fix_rc == 0 else 3
        return rc
    finally:
        if hasattr(images, "close"):
            images.close()


def _arms(args, images, look, start):
    from xr_teleoperate2.robot_control.robot_dual_touch import DualTouchRobot
    robot = DualTouchRobot()
    time.sleep(2.0)
    out, safe = None, False
    try:
        for a in ARMS:
            q = np.asarray(getattr(robot, f"{a}_arm").get_joint_positions(), dtype=float)
            if np.max(np.abs(q)) > dd.HOME_MAX_RAD:
                print(f"[HYBRID] the {a} arm is not at Home. Press Home first.", flush=True)
                safe = None
                return 1, None
        if input("Container empty, nothing else on the table, nobody near the arms? Type go: ").strip().lower() != "go":
            safe = None
            return 1, None
        log = lambda s: print(s, flush=True)                        # noqa: E731
        out = hybrid(robot, images, args, look, start, log=log)
        print(f"[HYBRID END] {out['result']}: {out['why']}", flush=True)
        if out["result"] == "placed" and args.code_fix and not args.look_at_home:
            out["fix"] = look_and_fix(robot, images, args, log)
            log(f"[HYBRID CHECK] {out['fix']}")
            if out["fix"] == "stopped":
                out["result"] = "fix_stopped"
        safe = out["result"] == "placed" or not any(dd._hold(float(getattr(robot, f"{a}_arm").get_gripper_distance()))
                                                    for a in ARMS)
        return (0 if out["result"] == "placed" else 2), out
    except KeyboardInterrupt:
        print("\n[HYBRID] Ctrl+C: nothing more is sent.", flush=True)
        return 130, out
    finally:
        if safe is None:
            pass                                       # nothing was sent
        elif safe:
            if out is not None and out["result"] != "placed":
                try:
                    dd.lift_both(robot, args)
                except ValueError as exc:
                    print(f"[HYBRID] straight up not possible ({exc}); going Home from here", flush=True)
            robot.go_home()
            time.sleep(4.0)
            if out is not None and out.get("fix") in ("in_place", "still_off"):
                look_at_home(images, log=lambda s: print(s, flush=True))
        else:
            print("[HYBRID] STOPPED. The hands may hold the container. 'home' = both grippers open where they are, "
                  "hands 8 cm straight up, then Home (make sure the container rests on the table).", flush=True)
            if dc.ask("Type 'home' (open, lift, Home) or 'off': ", {"home", "off"}) == "home":
                dd.release_then_home(robot, args, log=lambda s: print(s, flush=True))
        for fn in (getattr(robot, "disconnect", None), getattr(robot, "cleanup", None)):
            if callable(fn):
                fn()
                break


if __name__ == "__main__":
    raise SystemExit(main())
