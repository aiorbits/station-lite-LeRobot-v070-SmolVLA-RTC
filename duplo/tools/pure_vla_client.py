#!/usr/bin/env python3
"""PURE-VLA test runner (2 Dec 2026): the model does the whole move, code only guards.

For the full-VLA slices (ABC style, user 1 Dec: "fully vla, i have enough of code"). A separate
file on purpose: duplo_client.py, the dashboard and the bridge are NOT changed, so everything that
works today works the same. This file only borrows the client's guard functions.

What the model does: reach, turn, close, lift, carry, open over the box, rise. The robot gets the
model's chunks as they are (first `--exec-steps` points of each 50-step chunk, then a new look).

What code still does (setup and guards only, never steering):
  start      both arms Home (DualTouchRobot), then the same fixed Home -> READY_Q unfold as the
             client (the IK cannot solve the first small moves at Home; READY_Q is in every demo)
  guards     every chunk: inside the slice demos' workspace box (+3 cm), not past the midline,
             IK + joint limits + 0.25 rad step limit (teacher's check_right_targets), first point
             within 3 cm of the arm (30-60 mm: the teacher's 6-point glide into it). Any failure STOPS
             the arm where it is; nothing is corrected.
  end        done once the gripper closed, opened again, and the hand rose 3 cm above the release; then the
             teacher's exit-Home rule (or the operator types home / off).
NOT here (all of these are in duplo_client.py and stay there): head-camera cell, wrist centring,
code takeoff / transport / set-down / release lift, path smoothing, retries.

Workspace box = the 30 left yellow-slice demos (task 15, measured 1 Dec 2026 from their commanded
poses): x 0.125-0.467, y -0.325-0.005, z 0.170-0.411 m. Their releases were at z 0.235-0.285 m over
the middle box, which duplo_client's pad release rule (z <= 0.203 m) would have pulled down.

Run on the robot from ~/smolvla (same PYTHONPATH as duplo_client.py), dashboard stopped:
    python3 src/pure_vla_client.py --server http://<VM>:8012 --expected-checkpoint <path> \
        --arm left --speed 0.25 --confirm-clear --log-dir ~/smolvla/logs/pure_<time>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import duplo_client as dc  # noqa: E402  (guards, observe, predict, unfold, safe_finish)

# Slice demos' box (see the docstring); same margins as duplo_client (3 cm, floor 1 cm).
SLICE_BOXES = {
    "left_yellow_middle": {"arm": "left", "xyz_min": [0.125, -0.325, 0.170], "xyz_max": [0.467, 0.005, 0.411]},
}
DONE_RISE_M = 0.030                  # finished once the hand is 3 cm above where the model let go


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--expected-checkpoint", required=True)
    ap.add_argument("--task", default=dc.TASK, help="must equal the training text (the server's /health task)")
    ap.add_argument("--arm", choices=("left", "right"), default="left")
    ap.add_argument("--box", choices=sorted(SLICE_BOXES), default="left_yellow_middle",
                    help="which slice's demo workspace the guard uses")
    ap.add_argument("--speed", type=float, default=0.25, help="1.0 = demo speed; 0.25 for the first tests")
    ap.add_argument("--exec-steps", type=int, default=20, help="points of each 50-point chunk run before a new look")
    ap.add_argument("--max-chunks", type=int, default=60)
    ap.add_argument("--margin", type=float, default=0.02, help="joint-limit safety band (rad), teacher default")
    ap.add_argument("--max-soft-clip-rad", type=float, default=0.02)
    ap.add_argument("--unfold-s", type=float, default=2.0)
    ap.add_argument("--confirm-clear", action="store_true",
                    help="required: both arm workspaces are clear (startup homes BOTH arms)")
    ap.add_argument("--confirm-exit-home", action="store_true",
                    help="go Home by itself after a clean finish (teacher's exit-Home rule)")
    ap.add_argument("--img-host", default="127.0.0.1")
    ap.add_argument("--log-dir", default="")
    args = ap.parse_args(argv)
    if not 0.05 <= args.speed <= 1.0:
        ap.error("--speed must be 0.05..1.0")
    if not 5 <= args.exec_steps <= 50:
        ap.error("--exec-steps must be 5..50")
    if SLICE_BOXES[args.box]["arm"] != args.arm:
        ap.error(f"--box {args.box} is for the {SLICE_BOXES[args.box]['arm']} arm")
    if not args.confirm_clear:
        ap.error("real motion needs --confirm-clear (DualTouchRobot homes BOTH arms at start)")
    return args


def use_slice_box(name):
    """Point duplo_client's workspace guard at this slice's demo box (this process only)."""
    box = SLICE_BOXES[name]
    dc.DEMO_XYZ_MIN = np.array(box["xyz_min"], dtype=float)
    dc.DEMO_XYZ_MAX = np.array(box["xyz_max"], dtype=float)


def save_head_photo(args, image_client, name):
    """Logging only (DAgger, 2 Dec): the head-camera picture at the start and after the run, with the
    arm back Home, so a failure's brick position can be set up again for the correction demos.
    Never stops or moves the arm."""
    if not args.log_dir or image_client is None:
        return
    try:
        dc._save_wrist_photo(args, name, dc.wait_frame(image_client.get_head_frame))
    except Exception as exc:                       # a missing picture must never end a run
        print(f"[LOG] no head photo {name}: {exc}", flush=True)


def stop(reason, log):
    print(f"[GUARD STOP] {reason}  (arm holds where it is)", flush=True)
    log["stop"] = reason
    return 1


def run(args, server, health, robot=None, image_client=None):
    own_robot = robot is None
    log = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "arm": args.arm, "box": args.box,
           "checkpoint": health.get("checkpoint"), "speed": args.speed, "chunks": []}
    finished_ok = False
    try:
        if own_robot:
            from teleimager.image_client import ImageClient
            from xr_teleoperate2.robot_control.robot_dual_touch import DualTouchRobot
            print("[ROBOT] DualTouchRobot starts and homes BOTH arms", flush=True)
            robot = DualTouchRobot()
            dc.time.sleep(2.0)
            image_client = ImageClient(host=args.img_host, auto_subscribe=False)
            image_client.start_subscriptions()
        arm = getattr(robot, f"{args.arm}_arm")
        save_head_photo(args, image_client, "head_start.jpg")
        dc.unfold_from_home(arm, args.unfold_s)
        session = "pure-" + uuid.uuid4().hex[:8]
        closed = released = False
        for index in range(args.max_chunks):
            payload = dc.observe(arm, image_client, session, index, args)
            actions = np.asarray(dc.predict(server, payload, health), dtype=float)
            segment = actions[:args.exec_steps].copy()
            # Grip width into 0-80 mm, the SAME clip the training converter applied to every demo target
            # (convert_left_only_dataset.py) and duplo_client.py applies (line 'same clip as the training
            # converter'). Not a correction: the model was trained on clipped numbers, and the teacher's
            # check rejects a close command of -0.3 mm (2 Dec: 6 of 9 runs stopped on gripper_raw_m=-0.0003).
            segment[:, 6] = np.clip(segment[:, 6], 0.0, 0.080)
            gap = dc.bridge_chunk_start(segment, arm)
            pos, _ = arm.get_ee_pose_euler()
            problems = dc.workspace_problems(segment, pos)
            entry = {"chunk": index, "start_gap_mm": round(1000 * gap, 1),
                     "end_xyz": np.round(segment[-1, :3], 3).tolist(),
                     "grip_min": round(float(segment[:, 6].min()), 3),
                     "grip_max": round(float(segment[:, 6].max()), 3)}
            log["chunks"].append(entry)
            if problems:
                dc.save_chunk(args.log_dir, index, payload["state"], actions, np.zeros(0))
                return stop(f"chunk {index}: " + "; ".join(problems), log)
            try:
                waypoints, grippers = dc.check_right_targets(
                    arm, segment, args.margin, dc.solve_with_retreat, dc.JOINT_LOW, dc.JOINT_UP,
                    dc.GRIPPER_MAX_M, max_soft_clip_rad=args.max_soft_clip_rad)
            except ValueError as exc:
                dc.save_chunk(args.log_dir, index, payload["state"], actions, np.zeros(0))
                return stop(f"chunk {index}: {exc}", log)
            seg_time = len(segment) / dc.RATE_HZ / args.speed
            moved_mm = 1000 * float(np.linalg.norm(segment[-1, :3] - segment[0, :3]))
            print(f"[SEND {index}] {len(waypoints)} pts {seg_time:.2f}s xyz_end="
                  f"{entry['end_xyz']} grip {entry['grip_min']:.3f}-{entry['grip_max']:.3f} "
                  f"moved {moved_mm:.0f} mm", flush=True)
            dc.send_chunk(arm, waypoints, grippers, time_sec=seg_time, switch_delay_sec=0.05)
            dc.save_chunk(args.log_dir, index, payload["state"], actions, np.asarray(waypoints))
            dc.time.sleep(seg_time + 0.15)
            if entry["grip_min"] < dc.GRIP_CLOSED_M and not closed:
                closed = True
                log["closed_at_xyz"] = np.round(segment[int(np.argmin(segment[:, 6])), :3], 3).tolist()
                print(f"[CLOSE] model closes at {log['closed_at_xyz']}", flush=True)
            if closed and not released and float(segment[-1, 6]) > dc.GRIP_OPEN_M:
                released = True
                i = int(np.argmax(segment[:, 6] > dc.GRIP_OPEN_M))
                log["released_at_xyz"] = np.round(segment[i, :3], 3).tolist()
                print(f"[RELEASE] model opens at {log['released_at_xyz']}", flush=True)
            z_now = float(np.asarray(arm.get_ee_pose_euler()[0]).reshape(3)[2])
            if released and z_now >= log["released_at_xyz"][2] + DONE_RISE_M:
                # the demos rise after letting go and then head Home; the exit-Home rule takes it from here
                print(f"[DONE] the model let go and rose to z={z_now:.3f}", flush=True)
                finished_ok = True
                return 0
        return stop(f"no finish after {args.max_chunks} chunks (closed={closed}, released={released})", log)
    except (RuntimeError, ValueError) as exc:
        return stop(str(exc), log)
    finally:
        log["finished_ok"] = finished_ok
        if args.log_dir:
            Path(args.log_dir).mkdir(parents=True, exist_ok=True)
            (Path(args.log_dir) / "pure_run.json").write_text(json.dumps(log, indent=2))
        try:
            dc.safe_finish(robot, finished_ok, args.confirm_exit_home, disconnect=False)
            save_head_photo(args, image_client, "head_end.jpg")
            if own_robot:
                for fn in (getattr(robot, "disconnect", None), getattr(robot, "cleanup", None)):
                    if callable(fn):
                        fn()
                        break
        finally:
            if own_robot and image_client is not None and hasattr(image_client, "close"):
                image_client.close()


def main(argv=None):
    args = parse_args(argv)
    dc.apply_arm_config(args.arm)
    use_slice_box(args.box)
    print(f"[PURE VLA] {args.arm} arm, box {args.box}: xyz {dc.DEMO_XYZ_MIN.tolist()} .. "
          f"{dc.DEMO_XYZ_MAX.tolist()} (+{dc.WORKSPACE_PAD_M} m); no code help", flush=True)
    server = args.server.rstrip("/")
    health = dc.validate_right7_health(server, args.expected_checkpoint)
    if health.get("task") != args.task:
        print(f"[WARN] --task differs from the server's training task: {health.get('task')!r}", flush=True)
    print(f"[MODEL] {health['checkpoint']} on {health.get('gpu')}", flush=True)
    return run(args, server, health)


if __name__ == "__main__":
    raise SystemExit(main())
