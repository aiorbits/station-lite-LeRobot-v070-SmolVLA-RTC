#!/usr/bin/env python3
"""DUPLO right-arm client: the SmolVLA model does the whole pick-and-place.

Why this exists
    The teacher's client (station_lite_smolvla_right7_guarded.py) was built for one
    27 mm wooden cube. Its own grasp code (--condition-final-grasp etc.) turns the
    wrist and checks a cube-sized grip, which overrides the DUPLO demos. This client
    keeps the teacher's safe parts and lets the model drive, the same way the demos
    were recorded (Home -> reach -> grip -> lift -> place).

Reused from the teacher's repo (imported, not copied):
    check_right_targets  IK for every target, joint limits + margin, 0.25 rad step limit
    solve_with_retreat, enc_jpeg_b64, wait_frame, JOINT_LOW/UP, GRIPPER_MAX_M
    validate_right7_health, validate_predict_response, read_observation (server contract)
    detect_high_cam_grid_target (head camera check, with the DUPLO size patch)

Added here:
    unfold_from_home  plain joint move Home -> READY_Q before the model starts.
                      At Home joint 2 sits on its 0.000 limit and the IK solver cannot
                      solve the model's first small moves. READY_Q is the median joint
                      pose of all 99 DUPLO demos 5 frames after the arm starts moving
                      (spread about 0.02 rad), so the model has seen it in every demo.
    workspace check   every target must stay inside the box the demos used
                      (x 0.112-0.441, y -0.018-0.304, z >= 0.135 m) plus a margin.
    end detection     done when the gripper has closed, opened again, and the model
                      stops moving.

Modes
    --check   no motion: one observation, one prediction, all safety checks, print.
    default   real motion; --speed 0.25 for the first slow test, 0.5 normal.
    --aim     the model reaches; when it starts the grasp, code does the last centimetre:
              wrist camera -> centre + turn to the grip rule (up to 3 looks), straight down,
              squeeze, lift; then the model carries and places. See duplo_aim.py.
              Offline on the 99 demos it predicts the demo grasp within ~5-6 mm (the demos'
              own spread) and picks the right grip rule for all 99.
    --vla-led the MODEL does the pick, the way the teacher's v070 runner works
              (live_robot_runner.py): code takeoff to above the head-camera cell (his arc), then
              the model approaches, turns the gripper and DECIDES WHEN TO GRIP; at that moment
              the wrist camera checks the piece and code only shifts the hand by the offset
              (his condition_grasp_actions hold_pose idea, with our DUPLO targets) and closes.
              The model then lifts and carries; its set-down goes through his
              condition_placement_actions (straight down, gradual open). Code aiming (--aim's
              aim_and_grasp) runs only as a fallback when the model is clearly off.

Run from ~/smolvla on the robot (same PYTHONPATH as the teacher's client).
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

from station_lite_smolvla_single_chunk import (  # noqa: E402  (teacher's code)
    GRIPPER_MAX_M, JOINT_LOW, JOINT_UP, check_right_targets, enc_jpeg_b64,
    solve_with_retreat, wait_frame,
)
from station_lite_smolvla_right7_guarded import (  # noqa: E402  (teacher's code)
    REQUEST_SCHEMA, TASK, evaluate_exit_home_safety, read_observation,
    refine_joint_steps, smooth_joint_waypoints, validate_post_smoothing_waypoints,
    validate_predict_response, validate_right7_health,
)
from build_grasp_replay_cases import (  # noqa: E402  (teacher's code)
    condition_approach_actions, trim_segment_idle_tail,
)

# Median right-arm joints 5 frames after motion starts, over all 99 DUPLO demos.
READY_Q = np.array([0.006, 0.098, -0.142, 0.047, -0.002, -0.007])
# Per-arm numbers, each measured the same way from that arm's own demos (right 99, left 64):
#   ready_q      median joints 5 frames after the arm starts moving (left spread ~0.03 rad)
#   xyz_min/max  box the commanded hand positions stayed in
#   release_z    median hand height when the gripper re-opened over the brown pad
ARM_CONFIG = {
    "right": {"ready_q": [0.006, 0.098, -0.142, 0.047, -0.002, -0.007],
              "xyz_min": [0.112, -0.018, 0.135], "xyz_max": [0.441, 0.304, 0.369], "release_z": 0.175},
    "left": {"ready_q": [-0.013, 0.134, -0.165, 0.039, -0.015, 0.019],
             "xyz_min": [0.119, -0.352, 0.159], "xyz_max": [0.454, 0.063, 0.367], "release_z": 0.183},
}
ARM_RELEASE_Z_M = 0.175
# --model-drop (2 Dec): box the drop model's own demos stayed in, joined to the arm's pick box above.
# left = the 30 yellow-slice demos (task 15, 1 Dec, commanded poses): they carry higher (z up to 0.411)
# and let go over the middle box at z 0.235-0.285. Same numbers as pure_vla_client.SLICE_BOXES.
MODEL_DROP_BOXES = {
    "left": {"xyz_min": [0.125, -0.325, 0.170], "xyz_max": [0.467, 0.005, 0.411]},
    # 3 Dec, with --colour-sentence: the 90 left demos (yellow -> middle, teal -> right box, red -> left box).
    # The right box lies PAST the left arm's middle line (teal drops at y -0.33 .. -0.385), so this box also moves
    # the left midline guard to 1 cm beyond the furthest demo point.
    "left_colours": {"xyz_min": [0.121, -0.385, 0.163], "xyz_max": [0.467, 0.011, 0.417], "midline": -0.395},
    # 7 Dec, right3_45k: the 90 right demos (tasks 21-23), every frame (the rise after the drop too). The red (left)
    # box lies past the right arm's middle line (red takes go to y 0.396), so the guard moves 1 cm beyond that.
    # Only with --colour-sentence; there is no plain "right" drop model. The LEFT arm must be at Home.
    "right_colours": {"xyz_min": [0.111, -0.026, 0.162], "xyz_max": [0.471, 0.396, 0.385], "midline": 0.406},
}
MODEL_DROP_RISE_M = 0.030
# 7 Dec, dashboard --skip-home (container mode): from over the container straight to the next brick, as on the cork pad
OVER_BOX_CLEAR_Z_M = 0.300         # the empty hand crosses the container walls at least this high
# where the hand waits when the head camera misses a brick: the box nearest the arm's own side, hand angle included
# (middle value of the 30 demos that let go there: right arm teal, left arm red)
WAIT_BESIDE = {"right": (0.422, 0.120, -0.256, 0.778, 0.542), "left": (0.422, -0.186, 0.664, 0.939, -0.173)}
RISE_AFTER_DROP_M = 0.050          # --rise-after-drop: straight up this far above the let-go height
# 9 Dec (run 102228: the LEFT arm's straight lift over the left box was out of reach 2-4 times per pick, so the hand
# hovered 3-4 s while the model shuffled it): when straight up is refused, try up + pulled back towards the arm's
# own base (back inside its reach), then a smaller lift. RISE_FALLBACK = False = before (straight up only).
RISE_FALLBACK = True
RISE_FALLBACK_TRIES = ((0.04, RISE_AFTER_DROP_M), (0.08, RISE_AFTER_DROP_M), (0.0, MODEL_DROP_RISE_M + 0.005))


def rise_after_drop_tries():
    """(pull back towards the arm base m, rise m), in order; the first is always the old straight lift."""
    return ((0.0, RISE_AFTER_DROP_M),) + (RISE_FALLBACK_TRIES if RISE_FALLBACK else ())
# 4 Dec (left3_1204_103149: yellow 2x4 L3 135, the model carried at most z 0.282 and the brick hit a box wall):
# --model-drop with --model-close: once the model has lifted the brick to the carry floor, the code takes it
# straight up to LIFT_FIRST_Z_M, and until the model's own let-go spot no carry point is lower than that.
# Near where the model opens (LIFT_FIRST_NONE_M .. LIFT_FIRST_FULL_M) the floor slopes down so it can drop
# into the box as in its demos (yellow let go at z 0.235-0.285). --no-lift-first = before 4 Dec.
LIFT_FIRST_Z_M = 0.290
LIFT_FIRST_FULL_M = 0.060
LIFT_FIRST_NONE_M = 0.020
# 7 Dec (right3 replays: the hand hung at 0.29 over the box, the model wanted to come down to ~0.24 BEFORE opening):
# a chunk that hardly travels sideways, well away from the pick spot, is the model coming down into its box: let it.
LIFT_FIRST_OVER_BOX_M = 0.015      # sideways travel of the chunk below this = over its box
LIFT_FIRST_AWAY_M = 0.060          # ... and at least this far from where the brick was lifted
LIFT_FIRST_DONE_Z_M = 0.300        # after a high let-go: up here = clear, finished (before: let-go + 3 cm, up to 0.32)
# 3 Dec: the sentence each colour's demos were recorded with (tasks 15, 19, 20); teal is "blue" in the teacher's words
COLOUR_SENTENCE = {
    "yellow": "Put the yellow brick in the middle box.",
    "blue": "Put the teal brick in the right box.",
    "teal": "Put the teal brick in the right box.",
    "red": "Put the red brick in the left box.",
}
MODEL_CLOSE_WAIT_CHUNKS = 3   # --model-close: chunks the model may take to close after the centring, then code closes     # --model-drop: finished once the hand is 3 cm above where the model let go
# Box the demos' commanded poses stayed in (metres), widened by WORKSPACE_PAD_M.
DEMO_XYZ_MIN = np.array([0.112, -0.018, 0.135])
DEMO_XYZ_MAX = np.array([0.441, 0.304, 0.369])
WORKSPACE_PAD_M = 0.030
Z_FLOOR_PAD_M = 0.010          # targets may go at most 10 mm below the lowest demo point
MAX_CHUNK_START_GAP_M = 0.030  # first target of a chunk vs the measured pose
MAX_BRIDGE_GAP_M = 0.060       # 30-60 mm: glide into the chunk instead of stopping (24 Nov: v2 started 39 mm off)
BRIDGE_STEPS = 6               # first 6 of the 20 points blend from the measured pose into the chunk
RATE_HZ = 30.0                 # demos were recorded at 30 Hz
GRIP_CLOSED_M = 0.040
GRIP_OPEN_M = 0.060
GRIP_HELD_MAX_M = 0.045       # gripper wider than this = holding nothing (same 0.045 as the exit-Home rule)
RELEASE_HOLD_STEPS = 6        # ~0.2 s at demo speed with the gripper open before lifting
RELEASE_TOO_HIGH_M = 0.020    # the model may not let go more than 2 cm above the demos' release height
RELEASE_LIFT_M = 0.060        # straight up this far after the release (at least to DONE_MIN_Z_M + 2 cm)
DONE_MIN_Z_M = 0.200           # only finish once lifted clear after release (demos end at z ~0.27)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--expected-checkpoint", required=True)
    ap.add_argument("--task", default=TASK, help="must equal the training text (the server's /health task)")
    ap.add_argument("--target-color", default=None, help="yellow / red / blue (teal); head-camera check only")
    ap.add_argument("--check", action="store_true", help="no motion: predict once and run every safety check")
    ap.add_argument("--speed", type=float, default=0.5, help="1.0 = demo speed; use 0.25 for the first real test")
    ap.add_argument("--exec-steps", type=int, default=20, help="steps of each 50-step chunk to run before re-observing")
    ap.add_argument("--max-chunks", type=int, default=40)
    ap.add_argument("--margin", type=float, default=0.02, help="joint-limit safety band (rad), teacher default")
    ap.add_argument("--max-soft-clip-rad", type=float, default=0.02)
    ap.add_argument("--smooth-passes", type=int, default=1,
                    help="teacher's smooth_joint_waypoints on every model chunk (alpha 0.20); 0 = off")
    ap.add_argument("--unfold-s", type=float, default=2.0, help="duration of the Home -> READY_Q joint move")
    ap.add_argument("--confirm-clear", action="store_true",
                    help="required for real motion: both arm workspaces are clear (startup homes BOTH arms)")
    ap.add_argument("--confirm-exit-home", action="store_true",
                    help="go Home by itself after a clean finish (teacher's rule: normal finish, "
                         "gripper empty, hand >= 0.175 m); any early stop still asks")
    ap.add_argument("--aim", action="store_true",
                    help="wrist-camera aiming before the grasp (duplo_aim.py); needs --target-color")
    ap.add_argument("--vla-led", action="store_true",
                    help="the model approaches and decides when to grip; code only centres the hand "
                         "(wrist camera) and smooths the set-down, like the teacher's runner; needs --target-color")
    ap.add_argument("--no-code-takeoff", dest="code_takeoff", action="store_false",
                    help="with --aim / --vla-led: let the model do the rise from Home (default: code does it)")
    ap.add_argument("--no-code-transport", dest="code_transport", action="store_false",
                    help="let the model carry to the pad (default, like the teacher's runner: his transport "
                         "arc carries the held brick; the model still chooses where to let go)")
    ap.add_argument("--trim-90-mm", type=float, default=None,
                    help="90 deg (short-end) grip only: shift the gripper this many mm to the right "
                         "(front view); default 2.0 from duplo_aim.SHORT_END_TRIM_MM; negative = left")
    ap.add_argument("--grasp-z", type=float, default=None,
                    help="hand height for the grasp with --aim (default: demo median 0.180 m)")
    ap.add_argument("--no-prefetch", dest="prefetch", action="store_false",
                    help="stop after every model chunk and ask the server then (old behaviour); "
                         "default: ask for the next chunk while the arm is still moving (teacher's --async-prefetch)")
    ap.add_argument("--prefetch-lead-s", type=float, default=0.6,
                    help="how long before a model chunk ends the next observation is taken (~ one server round trip)")
    ap.add_argument("--blend-overlap", type=int, default=8,
                    help="with prefetch: the first N steps of each new chunk cross-fade from the old chunk's "
                         "own plan into the new one (teacher's --blend-overlap; 0 = off)")
    ap.add_argument("--no-finger-check", dest="finger_check", action="store_false",
                    help="do not check the wrist picture for another brick in a finger's path (27 Nov)")
    ap.add_argument("--no-repick-moved", dest="repick_moved", action="store_false",
                    help="brick > 60 mm from its cell at the hover: go on with the model's chunk (before 30 Nov); "
                         "default: up, the head camera looks again, pick it at its new cell")
    ap.add_argument("--no-wrist-first", dest="wrist_first", action="store_false",
                    help="brick not where the head camera said: always up + look again (before 2 Dec); default: if "
                         "the wrist camera sees exactly ONE whole brick of that colour, go straight over it")
    ap.add_argument("--no-moved-aside", dest="moved_aside", action="store_false",
                    help="brick moved: only straight up before the head camera looks again (before 2 Dec); default: "
                         "up, then over this arm's pad, so the arm does not hide the brick from the head camera")
    ap.add_argument("--no-aim-follow", dest="aim_follow", action="store_false",
                    help="14 Dec: the wrist sees the brick 6-15 cm away -> do NOT move over it once; go up, Home, look again (as before)")
    ap.add_argument("--no-aim-lost-retry", dest="aim_lost_retry", action="store_false",
                    help="code aiming cannot line up on the brick (not seen / too far) with the gripper EMPTY: stop "
                         "and wait for the operator (before 2 Dec); default: up, the dashboard looks again and "
                         "retries, like a moved brick (counts as one of the tries per brick)")
    ap.add_argument("--no-empty-retry", dest="empty_retry", action="store_false",
                    help="gripper closed on nothing: stop and wait for the operator (before 30 Nov); default: up, "
                         "open, the dashboard looks again and retries (teacher's empty-grasp path)")
    ap.add_argument("--no-teacher-approach", dest="teacher_approach", action="store_false",
                    help="with --vla-led: send the model's approach chunks as they are; default: the teacher's "
                         "approach smoothing (straight line to the cell hover, his curved align + descent, "
                         "joint-step refine)")
    ap.add_argument("--max-approach-chunks", type=int, default=None,
                    help="2 Dec, with --vla-led: chunks the model may take to start its grip before code aiming "
                         f"takes over (default {VLA_MAX_APPROACH_CHUNKS}). With --no-code-takeoff the model rises from "
                         "Home itself and the slice model started closing at chunk 6-10 (2 Dec pure runs): use 14")
    ap.add_argument("--model-close", action="store_true",
                    help="2 Dec, with --vla-led: code ONLY centres the hand and turns the wrist when the model starts "
                         "its grip; the MODEL then closes and lifts itself (the hand is held on the centred spot "
                         "until the fingers have closed). If the model does not close within "
                         "MODEL_CLOSE_WAIT_CHUNKS chunks, the code closes. Off = code closes and lifts")
    ap.add_argument("--colour-sentence", action="store_true",
                    help="3 Dec: send the colour's own sentence (COLOUR_SENTENCE, the one its demos were recorded "
                         "with) instead of --task; for a model trained with convert_left_only_dataset --own-sentence")
    ap.add_argument("--straight-down", action="store_true",
                    help="7 Dec: line up over the brick at hover height first (sideways + wrist turn), THEN go straight "
                         "down. Off = the teacher's curve (sideways while going down), as before")
    ap.add_argument("--rise-after-drop", action="store_true",
                    help="7 Dec: with --model-drop, once the gripper has opened over the box the code lifts the hand "
                         "straight up and the run ends, instead of waiting for the model to leave (right3 hardly moved "
                         "for ~6 s around the drop, left3 ~4 s). Off = the model leaves by itself, as before")
    ap.add_argument("--hold-still", action="store_true",
                    help="8 Dec: with --model-close, the hand stays on the centred spot (height and wrist angle too) until "
                         "the fingers are really shut, then lifts from there. Off = it is let go as soon as the gripper "
                         "target passes 4 cm, as before (run 094413: 33 mm sideways while closing on a turned teal brick)")
    ap.add_argument("--old-right-centre", action="store_true",
                    help="7 Dec: right arm into the boxes: aim at the cork-pad grip centre as before, not the one "
                         "measured on the 90 right box takes (duplo_aim.RIGHT_BOX_CENTRE)")
    ap.add_argument("--no-lift-first", dest="lift_first", action="store_false",
                    help="4 Dec, with --model-drop --model-close: the model carries at its own height (before 4 Dec); "
                         f"default: code lifts the held brick straight up to {LIFT_FIRST_Z_M} m first and the carry "
                         "stays that high until near the model's let-go spot (a brick hit a box wall at z 0.282)")
    ap.add_argument("--model-drop", action="store_true",
                    help="2 Dec, with --vla-led: the code-helped pick as usual, then the MODEL carries and lets go "
                         "itself (for a model trained on box drops, e.g. yellow_left_30k): no code transport, no "
                         "pad set-down rule, finish once it rose 3 cm after letting go; workspace box widened to "
                         "that model's demos (MODEL_DROP_BOXES). Off = unchanged behaviour")
    ap.add_argument("--arm", choices=("right", "left"), default="right",
                    help="which arm; left = the left model (serve it on its own port, e.g. 8012)")
    ap.add_argument("--left-can-interface", default="can0",
                    help="CAN interface of the left arm (check mode only; right is --right-can-interface)")
    ap.add_argument("--img-host", default="127.0.0.1")
    ap.add_argument("--right-can-interface", default="can1")
    ap.add_argument("--log-dir", default="")
    args = ap.parse_args(argv)
    if not 0.05 <= args.speed <= 1.0:
        ap.error("--speed must be 0.05..1.0")
    if not 5 <= args.exec_steps <= 50:
        ap.error("--exec-steps must be 5..50")
    if not 0 <= args.blend_overlap <= 20:
        ap.error("--blend-overlap must be 0..20")
    if not 0.1 <= args.prefetch_lead_s <= 1.5:
        ap.error("--prefetch-lead-s must be 0.1..1.5")
    if not 0.0 <= args.max_soft_clip_rad <= 0.03:
        ap.error("--max-soft-clip-rad must be 0..0.03")
    if args.arm == "left" and (args.aim or args.vla_led):
        import duplo_aim
        if duplo_aim.LEFT_PROFILE is None:
            ap.error("--aim needs the left wrist-camera profile in duplo_aim.LEFT_PROFILE")
    if args.aim and not args.target_color:
        ap.error("--aim needs --target-color (the wrist camera looks for that colour)")
    if args.vla_led and args.aim:
        ap.error("use --vla-led OR --aim, not both")
    if args.vla_led and not args.target_color:
        ap.error("--vla-led needs --target-color (head camera picks the cell, wrist camera checks the grip)")
    if args.grasp_z is not None and not 0.165 <= args.grasp_z <= 0.200:
        ap.error("--grasp-z must be 0.165..0.200 m (demo grasps were 0.177-0.185)")
    if not args.check and not args.confirm_clear:
        ap.error("real motion needs --confirm-clear (DualTouchRobot homes BOTH arms at start)")
    if args.colour_sentence:
        if not args.target_color or args.target_color.lower() not in COLOUR_SENTENCE:
            ap.error(f"--colour-sentence needs --target-color {sorted(COLOUR_SENTENCE)}")
        args.task = COLOUR_SENTENCE[args.target_color.lower()]
    if args.model_close and not args.vla_led:
        ap.error("--model-close goes with --vla-led (the code centres + turns, the model closes)")
    if args.model_drop:
        if not args.vla_led:
            ap.error("--model-drop goes with --vla-led (code-helped pick, then the model carries and drops)")
        if args.arm not in MODEL_DROP_BOXES and not (args.colour_sentence
                                                     and f"{args.arm}_colours" in MODEL_DROP_BOXES):
            ap.error(f"--model-drop: no trained drop model for the {args.arm} arm yet")
        args.code_transport = False          # the model carries
    return args


def predict(server, payload, health, seed_mode="fixed"):
    req = urllib.request.Request(server + "/predict", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        result = json.load(resp)
    return validate_predict_response(result, expected_session_id=payload["session_id"],
                                     expected_seq=payload["seq"], expected_seed_mode=seed_mode,
                                     expected_seed_base=health.get("seed_base"))


# Midline guard (26 Nov, user: "the right arm must not go past the middle"). The middle strip M1-M3 lies
# between the grids; each arm may reach into it (the left arm picks there) but never past its far edge into
# the other arm's side. Right frame: +y is towards the middle (R1 column y ~0.24, middle strip ~0.26-0.31);
# left frame: -y (L3 column ~-0.25). Right demos never passed 0.304 (99 demos); left demos passed -0.31 only
# in the high carry near the pad (4/64), so their line sits slightly further out.
MIDLINE_LIMIT = {"right": 0.310, "left": -0.325}


def midline_clamp(segment, label=""):
    """Pull any point past this arm's midline back onto the line (the hand slides along it instead of
    crossing). Returns how many points were moved."""
    lim = MIDLINE_LIMIT[ACTIVE_ARM]
    sign = 1.0 if lim > 0 else -1.0
    over = sign * segment[:, 1] > sign * lim
    n = int(over.sum())
    if n:
        print(f"[MIDLINE] {label}{n} point(s) past the middle (furthest y={segment[over, 1].max() if sign > 0 else segment[over, 1].min():.3f}): "
              f"kept on the {ACTIVE_ARM} side at y={lim:+.3f}", flush=True)
        segment[over, 1] = lim
    return n


def workspace_problems(actions, measured_xyz):
    """Return a list of reasons the chunk leaves the demos' workspace (empty = OK)."""
    xyz = np.asarray(actions)[:, :3]
    lo = DEMO_XYZ_MIN - WORKSPACE_PAD_M
    hi = DEMO_XYZ_MAX + WORKSPACE_PAD_M
    lo[2] = DEMO_XYZ_MIN[2] - Z_FLOOR_PAD_M
    problems = []
    lim = MIDLINE_LIMIT[ACTIVE_ARM]
    sign = 1.0 if lim > 0 else -1.0
    for i, p in enumerate(xyz):
        if np.any(p < lo) or np.any(p > hi):
            problems.append(f"target {i} xyz={np.round(p, 3).tolist()} outside demo box")
        elif sign * p[1] > sign * lim + 0.002:
            problems.append(f"target {i} xyz={np.round(p, 3).tolist()} past the middle (line y={lim:+.3f})")
    gap = float(np.linalg.norm(xyz[0] - np.asarray(measured_xyz).reshape(3)))
    if gap > MAX_CHUNK_START_GAP_M:
        problems.append(f"first target {1000 * gap:.0f} mm from the arm (max {1000 * MAX_CHUNK_START_GAP_M:.0f})")
    return problems


HOLD_STILL_S = 0.5                 # --hold-still: the fingers get this long after the model's gripper target is down
# 8 Dec (run 105451): the hand waits on the brick anyway, so the model's waiting steps before its close are skipped (left
# arm: "closes in 40 steps" in every new plan, 25 of them run each time -> it never closed, ~9 s until the code did)
CLOSE_LEAD_STEPS = 4
# ... and the fingers may open only where a brick can be dropped (90 right takes: let go at x >= 0.387, z >= 0.213).
# The same run: two plans mixed, fingers closed and opened again down on the grid.
DROP_MIN_X_M, DROP_MIN_Z_M = 0.360, 0.205
DROP_LOOSE_M = 0.015               # a target above this already loosens the grip (a held 2x2 reads 26 mm)
DROP_BLOCKED_MAX = 3               # this many chunks in a row want to open elsewhere: let it open and try the brick again


def opens_over_container(p):
    return bool(p[0] >= DROP_MIN_X_M and p[2] >= DROP_MIN_Z_M)


def hold_while_closing(actions, hold, exec_steps, speed):
    """--hold-still: the model's chunk (it closes somewhere in it; its waiting steps before that are skipped) with the hand kept on `hold` until the fingers are
    shut. After that the model's own moves, but starting from where the hand IS (its plan may sit 3 cm away).
    Returns (points to send, the plan after them for the blend, number of held points)."""
    a = np.asarray(actions, dtype=float).copy()
    a[:, 6] = np.clip(a[:, 6], 0.0, 0.080)
    skip = max(0, int(np.flatnonzero(a[:, 6] < GRIP_CLOSED_M)[0]) - CLOSE_LEAD_STEPS)
    real = len(a) - skip
    a = np.vstack([a[skip:], np.repeat(a[-1:], skip, axis=0)])
    raw = a.copy()
    closed = int(np.flatnonzero(a[:, 6] < GRIP_CLOSED_M)[0])
    low = a[closed:closed + 10, 6]
    shut = closed + int(np.flatnonzero(low <= low.min() + 0.005)[0])
    n = min(shut + 1 + int(math.ceil(HOLD_STILL_S * RATE_HZ * speed)), len(a) - 1)
    a[:n, 0:2], a[:n, 3:6] = hold[0:2], hold[3:6]
    a[:n, 2] = np.clip(raw[:n, 2], hold[2] - 0.003, hold[2])
    a[closed:, 6] = np.minimum.accumulate(raw[closed:, 6])          # closed stays closed, in the blend's old plan too
    a[min(closed + CLOSE_LEAD_STEPS, n - 1):, 6] = 0.0              # a full squeeze (two mixed plans stopped at 23 mm)
    a[n:, :3] = a[n - 1, :3] + (raw[n:, :3] - raw[n - 1, :3])
    a[n:, 3:6] = a[n - 1, 3:6] + (raw[n:, 3:6] - raw[n - 1, 3:6] + np.pi) % (2 * np.pi) - np.pi
    a[n:, 2] = np.maximum(a[n:, 2], hold[2] - 0.003)
    # the next look needs the fingers shut; a plan with few real steps left is not padded with extra waiting
    m = max(min(int(exec_steps), real), n + int(math.ceil(HOLD_STILL_S * RATE_HZ * speed)))
    m = min(m, len(a) - 1)
    return a[:m], a[m:], n


def bridge_chunk_start(segment, arm):
    """If the model's chunk starts 30-60 mm from the arm, replace its first BRIDGE_STEPS points
    with a smooth glide from the measured pose to point BRIDGE_STEPS (same idea as the teacher's
    --initial-bridge-steps). Returns the gap in metres. Every point is still checked afterwards."""
    pos, eul = arm.get_ee_pose_euler()
    pos = np.asarray(pos, dtype=float).reshape(3)
    eul = np.asarray(eul, dtype=float).reshape(3)
    gap = float(np.linalg.norm(segment[0, :3] - pos))
    if not MAX_CHUNK_START_GAP_M < gap <= MAX_BRIDGE_GAP_M or len(segment) <= BRIDGE_STEPS:
        return gap
    k = BRIDGE_STEPS
    end = segment[k].copy()
    d_rot = (end[3:6] - eul + np.pi) % (2 * np.pi) - np.pi
    for j in range(k):
        w = 0.5 - 0.5 * math.cos(math.pi * (j + 1) / (k + 1))
        segment[j, :3] = pos + w * (end[:3] - pos)
        segment[j, 3:6] = eul + w * d_rot
    print(f"[BRIDGE] chunk started {1000 * gap:.0f} mm away: glide over the first {k} points", flush=True)
    return gap


def head_camera_check(image_client, target_color, arm_name="right"):
    """Find the asked-for piece. Right grid: duplo_detect (99/99 on the demos). Left grid:
    duplo_recognize (L1-L9 cells from the 64 left recordings)."""
    if not target_color:
        return None
    frame = wait_frame(image_client.get_head_frame)
    if arm_name == "left":
        import duplo_recognize
        colour = "teal" if target_color == "blue" else target_color
        found = [p for p in duplo_recognize.recognize(frame) if p["grid"] == "left" and p["colour"] == colour]
        found.sort(key=lambda p: -p["px"])
        if not found:
            print(f"[HEAD CAM] no {target_color} piece found on the left grid", flush=True)
            return None
        best = found[0]
        print(f"[HEAD CAM] {target_color} {best['shape']} at {best['cell']} ({best['px']} px)", flush=True)
        return best
    import duplo_detect
    found = duplo_detect.find_pieces(frame, target_color)
    if not found:
        print(f"[HEAD CAM] no {target_color} piece found on the grid", flush=True)
        return None
    best = found[0]
    print(f"[HEAD CAM] {target_color} piece at {best['cell']} ({best['area']} px)", flush=True)
    if len(found) > 1:
        print(f"[HEAD CAM] note: {len(found)} {target_color} pieces on the grid "
              f"({', '.join(d['cell'] for d in found)}); the demos had one piece at a time", flush=True)
    return best


ACTIVE_ARM = "right"


def wrist_getter(image_client):
    """The active arm's wrist camera."""
    return image_client.get_left_wrist_frame if ACTIVE_ARM == "left" else image_client.get_right_wrist_frame


def apply_arm_config(arm_name):
    """Switch the per-arm numbers (unfold pose, workspace box, release height)."""
    global READY_Q, DEMO_XYZ_MIN, DEMO_XYZ_MAX, ARM_RELEASE_Z_M, ACTIVE_ARM
    cfg = ARM_CONFIG[arm_name]
    READY_Q = np.array(cfg["ready_q"])
    DEMO_XYZ_MIN = np.array(cfg["xyz_min"])
    DEMO_XYZ_MAX = np.array(cfg["xyz_max"])
    ARM_RELEASE_Z_M = cfg["release_z"]
    ACTIVE_ARM = arm_name
    import duplo_aim
    if arm_name == "right" or duplo_aim.LEFT_PROFILE is not None:
        duplo_aim.set_arm(arm_name)       # both directions (the dashboard bridge alternates arms)


def apply_model_drop_box(arm_name, colours=False, right_centre=True):
    """--model-drop: widen this process's workspace box to also hold the drop model's demos (colours=True: the
    3-colour left demos, which also move the left midline guard out to reach the right box)."""
    global DEMO_XYZ_MIN, DEMO_XYZ_MAX
    box = MODEL_DROP_BOXES[f"{arm_name}_colours" if colours and f"{arm_name}_colours" in MODEL_DROP_BOXES else arm_name]
    if arm_name == "right" and right_centre:
        import duplo_aim
        duplo_aim.use_right_box_centre()
        print(f"[CENTRE] right grip centre {duplo_aim.RIGHT_BOX_CENTRE['grasp_px']} px, faces at 0 deg", flush=True)
    if "midline" in box:
        MIDLINE_LIMIT[arm_name] = float(box["midline"])
        print(f"[MODEL DROP] {arm_name} midline guard moved to y={box['midline']:+.3f} (the far box)", flush=True)
    DEMO_XYZ_MIN = np.minimum(DEMO_XYZ_MIN, np.array(box["xyz_min"], dtype=float))
    DEMO_XYZ_MAX = np.maximum(DEMO_XYZ_MAX, np.array(box["xyz_max"], dtype=float))
    print(f"[MODEL DROP] workspace box {np.round(DEMO_XYZ_MIN, 3).tolist()} .. "
          f"{np.round(DEMO_XYZ_MAX, 3).tolist()} (+{WORKSPACE_PAD_M} m)", flush=True)


def observe(arm, image_client, session, seq, args):
    """Request for the server. Right arm: the teacher's read_observation unchanged. Left arm:
    the same payload with the LEFT wrist picture and the left arm's 7 numbers. The picture goes
    in the server's second camera slot (cam_right_wrist -> camera2), the slot the left model was
    trained with (train_left_duplo.py renames cam_left_wrist -> camera2)."""
    if args.arm == "right":
        return read_observation(arm, image_client, wait_frame, enc_jpeg_b64, REQUEST_SCHEMA,
                                session, seq, task=args.task)
    head = wait_frame(image_client.get_head_frame)
    wrist = wait_frame(image_client.get_left_wrist_frame)
    q = np.asarray(arm.get_joint_positions(), dtype=float).reshape(-1)
    state = np.concatenate([q, [float(arm.get_gripper_distance())]])
    if state.shape != (7,) or not np.isfinite(state).all():
        raise ValueError("Invalid 7-dimensional left-arm observation")
    return {"schema": REQUEST_SCHEMA, "task": args.task, "session_id": session, "seq": seq,
            "state": state.tolist(),
            "images_jpeg_base64": {"observation.images.cam_high": enc_jpeg_b64(head),
                                   "observation.images.cam_right_wrist": enc_jpeg_b64(wrist)}}


def _save_wrist_photo(args, name, frame):
    """30 Nov, logging only: keep the wrist picture a decision was made from (hover look, each aim step).
    Never stops the arm."""
    if not getattr(args, "log_dir", None):
        return
    try:
        import base64
        Path(args.log_dir).mkdir(parents=True, exist_ok=True)
        data = bytes(frame) if isinstance(frame, (bytes, bytearray, memoryview)) else base64.b64decode(enc_jpeg_b64(frame))
        (Path(args.log_dir) / name).write_bytes(data)
    except Exception as exc:
        print(f"[LOG] could not save {name}: {exc}", flush=True)


def save_chunk(log_dir, index, state, actions, sent):
    if not log_dir:
        return
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(log_dir) / f"chunk_{index:02d}.npz", state=np.asarray(state), actions=actions, sent=sent)


def run_check(args, server, health):
    """One observation + prediction + all checks. Sends nothing to the arm."""
    from teleimager.image_client import ImageClient
    from superbot.bots.dual_touch_new import SingleArm

    image_client = ImageClient(host=args.img_host, auto_subscribe=False)
    arm = None
    try:
        image_client.start_subscriptions()
        can = args.left_can_interface if args.arm == "left" else args.right_can_interface
        print(f"[CHECK] {args.arm} arm on {can}", flush=True)
        arm = SingleArm(can_interface_=can, gripper=True, enable_fd_=False)
        head_camera_check(image_client, args.target_color, args.arm)
        payload = observe(arm, image_client, "duplo-check-" + uuid.uuid4().hex[:8], 0, args)
        actions = predict(server, payload, health)
        pos, _ = arm.get_ee_pose_euler()
        q = np.asarray(arm.get_joint_positions(), dtype=float)
        print(f"[STATE] q={np.round(q, 3).tolist()} xyz={np.round(np.asarray(pos), 3).tolist()} "
              f"grip={arm.get_gripper_distance():.4f}", flush=True)
        print(f"[MODEL] chunk xyz start={np.round(actions[0, :3], 3).tolist()} "
              f"after {args.exec_steps}={np.round(actions[args.exec_steps - 1, :3], 3).tolist()} "
              f"end={np.round(actions[-1, :3], 3).tolist()} grip_min={actions[:, 6].min():.3f}", flush=True)
        for p in workspace_problems(actions[:args.exec_steps], pos):
            print(f"[WORKSPACE] {p}", flush=True)
        try:
            check_right_targets(arm, actions[:args.exec_steps], args.margin, solve_with_retreat,
                                JOINT_LOW, JOINT_UP, GRIPPER_MAX_M, max_soft_clip_rad=args.max_soft_clip_rad)
            print("[CHECK] all targets pass IK / limits / step checks", flush=True)
        except ValueError as exc:
            print(f"[CHECK] {exc}  (normal at Home: the real run unfolds to READY_Q first)", flush=True)
        save_chunk(args.log_dir, 0, payload["state"], actions, np.zeros(0))
    finally:
        image_client.close() if hasattr(image_client, "close") else None
        if arm is not None:
            arm.arm.cleanup()
    print("[CHECK DONE] nothing was sent to the arm", flush=True)
    return 0


def unfold_from_home(arm, unfold_s):
    """Joint-space move from the measured pose to READY_Q, gripper open. No IK needed."""
    q0 = np.asarray(arm.get_joint_positions(), dtype=float).reshape(6)
    if np.max(np.abs(q0)) > 0.05:
        raise RuntimeError(f"arm is not at Home before unfold: q={np.round(q0, 3).tolist()}")
    lo, hi = JOINT_LOW + 0.02, JOINT_UP - 0.02
    if np.any(READY_Q < lo) or np.any(READY_Q > hi):
        raise RuntimeError("READY_Q outside the joint safety band")
    n = max(10, int(unfold_s * RATE_HZ))
    s = 0.5 - 0.5 * np.cos(np.pi * np.linspace(1.0 / n, 1.0, n))      # smooth start and stop
    waypoints = [(q0 + w * (READY_Q - q0)).tolist() for w in s]
    grippers = [0.080 / GRIPPER_MAX_M] * n
    print(f"[UNFOLD] Home -> READY_Q {np.round(READY_Q, 3).tolist()} over {unfold_s:.1f}s", flush=True)
    send_chunk(arm, waypoints, grippers, time_sec=unfold_s, switch_delay_sec=0.05)
    time.sleep(unfold_s + 0.3)


AIM_HOVER_Z_M = 0.230         # centre + turn here, 5 cm above the grip height (user 24 Nov: 0.200 felt too close)
AIM_FINAL_Z_M = 0.205         # last look just above the piece (demos 1 s before the grasp: z 0.19-0.21)
AIM_FINAL_MAX_XY_M = 0.010
AIM_GRIP_LOOK_MAX_XY_M = 0.012   # at grip height the open fingers leave ~8 mm a side; more = stop    # last look may only nudge this much; more means something moved
AIM_BEEN_HIGH_Z_M = 0.245     # only after the arm has been up (the start pose is low too)
AIM_LIFT_Z_M = 0.240
TAKEOFF_SPEED = 0.30          # teacher's --takeoff-speed default
TRANSPORT_SPEED = 0.30        # teacher's --transport-speed default
PLACE_HOVER_ABOVE_M = 0.035   # carry ends this far above the demos' release height; the model sets down
AIM_TAKEOVER_BY_CHUNK = 3     # take over by this chunk even if the model has not risen to AIM_BEEN_HIGH_Z_M
AIM_DONE_XY_M = 0.003
AIM_DONE_TURN_DEG = 3.0
AIM_ACCEPT_XY_M = 0.012          # at the 0.23 m hover; the last look at 0.205 m then allows <= 10 mm
AIM_ACCEPT_TURN_DEG = 6.0
AIM_ITERATIONS = 4
AIM_FOLLOW_MAX_M = 0.150   # 14 Dec: the wrist sees the brick this far at most -> follow it once (see aim_and_grasp)
GRIP_EMPTY_M = 0.004          # gripper this closed after the squeeze = nothing in it


# Pause (26 Nov, user: "when i press pause it doesnt pause"). Like his runner ("Execution hold active; chunk
# not sent"): before EVERY move the arm is sent, in every phase, a paused dashboard keeps the next move back
# and the arm holds where it is, gripper unchanged (a held brick stays held). Resume sends the next move.
# The dashboard's bridge sets PAUSE_WAIT; a standalone run has none.
PAUSE_WAIT = None
# 14 Dec: the bridge sets this; called with the hand's new spot when AIM FOLLOW moves over a shifted brick, so the
# dashboard map drops the old spot and shows the new one. Display only: the arm does not wait for it.
ON_AIM_FOLLOW = None


def send_chunk(arm, waypoints, grippers, **kw):
    if PAUSE_WAIT is not None:
        PAUSE_WAIT()
    arm.update_joint_waypoint_chunk_with_gripper(waypoints, grippers, **kw)


def _rot(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])      # same convention as the teacher's _euler_xyz_to_matrix


def _rpy(R, near):
    p = -math.asin(max(-1.0, min(1.0, R[2, 0])))
    r = math.atan2(R[2, 1], R[2, 2])
    y = math.atan2(R[1, 0], R[0, 0])
    out = np.array([r, p, y])
    return near + (out - near + np.pi) % (2 * np.pi) - np.pi    # no 2*pi jumps between points


def slerp_euler(rpy0, rpy1, ws):
    """Shortest smooth rotation from rpy0 to rpy1 (Rodrigues), sampled at weights ws."""
    R0, R1 = _rot(rpy0), _rot(rpy1)
    Rd = R0.T @ R1
    angle = math.acos(max(-1.0, min(1.0, (np.trace(Rd) - 1.0) / 2.0)))
    if angle < 1e-6:
        return np.tile(np.asarray(rpy1, dtype=float), (len(ws), 1))
    axis = np.array([Rd[2, 1] - Rd[1, 2], Rd[0, 2] - Rd[2, 0], Rd[1, 0] - Rd[0, 1]]) / (2 * math.sin(angle))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    out, prev = [], np.asarray(rpy0, dtype=float)
    for w in ws:
        a = w * angle
        prev = _rpy(R0 @ (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K), prev)
        out.append(prev)
    return np.array(out)


def move_cartesian(arm, args, goal_pose6, goal_grip_m, duration_s, label, hop_m=0.0):
    """Straight smooth move from the measured hand pose to goal_pose6, checked by the teacher's guard.
    hop_m > 0: one continuous hop instead (rises up to hop_m in the middle and comes back down, like
    the teacher's overlapped align + descent arc); the rise starts faster than the sideways move, so
    the fingers clear the piece before sliding over it."""
    pos, eul = arm.get_ee_pose_euler()
    start = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3)]
    grip0 = min(float(arm.get_gripper_distance()), 0.080)
    goal = np.asarray(goal_pose6, dtype=float).reshape(6)
    duration_s = float(duration_s) * max(1.0, 0.5 / args.speed)   # slower in the slow test
    n = max(8, int(round(duration_s * RATE_HZ)))
    w = 0.5 - 0.5 * np.cos(np.pi * np.linspace(1.0 / n, 1.0, n))
    acts = np.empty((n, 7))
    acts[:, :3] = start[:3] + w[:, None] * (goal[:3] - start[:3])
    if hop_m > 0.0:
        acts[:, 2] += float(hop_m) * np.sin(np.pi * w)
    acts[:, 3:6] = slerp_euler(start[3:6], goal[3:6], w)
    acts[:, 6] = grip0 + w * (float(goal_grip_m) - grip0)
    problems = workspace_problems(acts, start[:3])
    if problems:
        raise RuntimeError(f"{label}: " + "; ".join(problems))
    waypoints, grippers = check_right_targets(arm, acts, args.margin, solve_with_retreat, JOINT_LOW, JOINT_UP,
                                              GRIPPER_MAX_M, max_soft_clip_rad=args.max_soft_clip_rad)
    print(f"[AIM MOVE] {label}: xyz={np.round(goal[:3], 3).tolist()} "
          f"yaw={np.degrees(goal[5]):.1f} grip={goal_grip_m:.3f} {duration_s:.1f}s", flush=True)
    send_chunk(arm, waypoints, grippers, time_sec=duration_s, switch_delay_sec=0.05)
    time.sleep(duration_s + 0.3)


RUN_RESULT = {}      # what this run found out (e.g. red plate vs 2x2); written to --log-dir


def trim90(args):
    import duplo_aim
    return duplo_aim.SHORT_END_TRIM_MM if args.trim_90_mm is None else float(args.trim_90_mm)


def aim_and_grasp(arm, image_client, args, cell=None):
    """Code does the last centimetre: centre + turn from the wrist camera, then down, squeeze, lift.

    Returns True when a piece is held. Raises RuntimeError (run stops safely) when the wrist
    camera cannot see the piece or the correction is too large to trust.
    """
    import duplo_aim
    grasp_z = args.grasp_z if args.grasp_z is not None else duplo_aim.DEMO_GRASP_Z_M
    pos, eul = arm.get_ee_pose_euler()
    pose = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3)]
    print(f"[AIM] start at xyz={np.round(pose[:3], 3).tolist()}", flush=True)
    if cell is not None:
        # Fly to the cell the head camera found the asked-for piece in, hand in the demos' grasp orientation.
        goal = np.r_[duplo_aim.CELL_GRASP_XY[cell], AIM_HOVER_Z_M, duplo_aim.HOVER_RPY]
        dist = float(np.linalg.norm(goal[:3] - pose[:3]))
        if dist > 0.010:          # already there after the takeoff arc -> no extra move
            move_cartesian(arm, args, goal, 0.080, max(1.5, dist / 0.08), f"fly to {cell}")
    else:
        move_cartesian(arm, args, np.r_[pose[:2], AIM_HOVER_Z_M, pose[3:6]], 0.080, 1.0, "hover to measure")
    last = None
    first = None          # (square?, outline area) from the first look
    grip_mode = None
    followed = False      # 14 Dec: one follow of a brick the wrist sees 6-15 cm away (AIM_FOLLOW_MAX_M)
    for it in range(AIM_ITERATIONS + 1):
        if it == AIM_ITERATIONS and not followed:
            break         # the extra look is only for a pick that followed the brick
        pos, eul = arm.get_ee_pose_euler()
        pose = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3)]
        aim_frame = wait_frame(wrist_getter(image_client))
        _save_wrist_photo(args, f"aim_{it}_wrist.jpg", aim_frame)        # 30 Nov: logging only
        obb = duplo_aim.detect_piece(aim_frame, args.target_color)
        if obb is None and getattr(args, "aim_follow", True) and not followed:
            # 14 Dec (run 132540): the brick was in the wrist picture, just outside the small search circle. Look at
            # the WHOLE picture, keep the nearest brick of this colour that sits on the grid, follow it once.
            for o in duplo_aim.detect_pieces_wide(aim_frame, args.target_color):
                try:
                    w = duplo_aim.solve_aim(pose, o, short_end_trim_mm=trim90(args))
                except ValueError:
                    continue
                d = float(np.hypot(w["dx"], w["dy"]))
                if d <= AIM_FOLLOW_MAX_M and duplo_aim.on_grid((pose[0] + w["dx"], pose[1] + w["dy"])):
                    followed = True
                    first = None          # the size check starts again from the brick it follows
                    print(f"[AIM FOLLOW] the wrist sees the brick at the edge of its picture, {1000 * d:.0f} mm away "
                          f"(moved?): moving over it and looking again", flush=True)
                    goal = pose.copy()
                    goal[0] += w["dx"]
                    goal[1] += w["dy"]
                    goal[2] = AIM_HOVER_Z_M
                    if ON_AIM_FOLLOW is not None:      # 14 Dec: tell the dashboard map (display only)
                        try:
                            ON_AIM_FOLLOW(xy=(float(goal[0]), float(goal[1])))
                        except Exception as exc:
                            print(f"[MAP] could not tell the dashboard: {exc}", flush=True)
                    move_cartesian(arm, args, goal, 0.080, max(1.2, d / 0.08), "follow the brick")
                    last = None
                    break
            if followed and last is None:
                continue
        if obb is None:
            raise RuntimeError(f"aim: wrist camera sees no {args.target_color} piece")
        if first is not None and not 0.6 <= float(obb["area"]) / first[1] <= 1.6:
            raise RuntimeError(f"aim: piece outline changed size ({obb['area']:.0f} vs {first[1]:.0f} px)")
        try:
            s = duplo_aim.solve_aim(pose, obb, force_square=None if first is None else first[0], short_end_trim_mm=trim90(args))
        except ValueError as exc:
            raise RuntimeError(f"aim: {exc}") from exc
        if first is None:
            first = (s["square"], float(obb["area"]))
            grip_mode = s["mode"]
        dist = float(np.hypot(s["dx"], s["dy"]))
        print(f"[AIM {it}] grip={s['mode']} shift={1000 * dist:.1f} mm turn={s['turn_deg']:.1f} deg "
              f"(img axis {s['long_axis_img_deg']:.0f} deg, aspect {s['aspect']:.2f})", flush=True)
        if dist > duplo_aim.MAX_XY_CORRECTION_M:
            # 14 Dec (user: "i shift it once, the wrist goes up and checks then it goes back - i can see the block
            # from the wrist"). The wrist SEES the brick, just more than 6 cm away: once per pick, up to 15 cm, the
            # hand moves over it at the same hover height and measures again (size check + the 6 cm limit still
            # apply from there). Further, a second time, or --no-aim-follow -> up, Home, look again, as before.
            if getattr(args, "aim_follow", True) and not followed and dist <= AIM_FOLLOW_MAX_M:
                followed = True
                print(f"[AIM FOLLOW] the wrist sees the brick {1000 * dist:.0f} mm away (moved?): moving over it "
                      f"and looking again", flush=True)
                goal = pose.copy()
                goal[0] += s["dx"]
                goal[1] += s["dy"]
                goal[2] = AIM_HOVER_Z_M
                if ON_AIM_FOLLOW is not None:      # 14 Dec: tell the dashboard map (display only)
                    try:
                        ON_AIM_FOLLOW(xy=(float(goal[0]), float(goal[1])))
                    except Exception as exc:
                        print(f"[MAP] could not tell the dashboard: {exc}", flush=True)
                move_cartesian(arm, args, goal, 0.080, max(1.2, dist / 0.08), "follow the brick")
                last = None
                continue
            raise RuntimeError(f"aim: shift {1000 * dist:.0f} mm is too large to trust")
        last = (dist, abs(s["turn_deg"]))
        if dist <= AIM_DONE_XY_M and abs(s["turn_deg"]) <= AIM_DONE_TURN_DEG:
            break
        goal = pose.copy()
        goal[0] += s["dx"]
        goal[1] += s["dy"]
        goal[2] = AIM_HOVER_Z_M
        goal[5] = (goal[5] + math.radians(s["turn_deg"]) + np.pi) % (2 * np.pi) - np.pi
        move_cartesian(arm, args, goal, 0.080, 1.2, f"centre + turn ({it})")
        last = None
    if last is None:   # the last step was a move: measure once more to confirm
        pos, eul = arm.get_ee_pose_euler()
        pose = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3)]
        obb = duplo_aim.detect_piece(wait_frame(wrist_getter(image_client)), args.target_color)
        if obb is None:
            raise RuntimeError("aim: lost the piece in the wrist camera")
        s = duplo_aim.solve_aim(pose, obb, force_square=first[0], short_end_trim_mm=trim90(args))
        last = (float(np.hypot(s["dx"], s["dy"])), abs(s["turn_deg"]))
        print(f"[AIM check] shift={1000 * last[0]:.1f} mm turn={last[1]:.1f} deg", flush=True)
    if last[0] > AIM_ACCEPT_XY_M or last[1] > AIM_ACCEPT_TURN_DEG:
        raise RuntimeError(f"aim: not lined up after {AIM_ITERATIONS} tries "
                           f"({1000 * last[0]:.1f} mm, {last[1]:.1f} deg)")
    # Lined up from 5 cm up. Go down to just above the piece and take one last look there,
    # where the wrist picture matches the demos best; only a small nudge is allowed.
    pos, eul = arm.get_ee_pose_euler()
    pose = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3)]
    move_cartesian(arm, args, np.r_[pose[:2], AIM_FINAL_Z_M, pose[3:6]], 0.080, 1.0, "down to last look")
    pos, eul = arm.get_ee_pose_euler()
    pose = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3)]
    obb = duplo_aim.detect_piece(wait_frame(wrist_getter(image_client)), args.target_color)
    if obb is None:
        raise RuntimeError("aim: lost the piece at the last look")
    s = duplo_aim.solve_aim(pose, obb, force_square=first[0], short_end_trim_mm=trim90(args))
    dist = float(np.hypot(s["dx"], s["dy"]))
    print(f"[AIM last look] shift={1000 * dist:.1f} mm turn={s['turn_deg']:.1f} deg", flush=True)
    if dist > AIM_FINAL_MAX_XY_M or abs(s["turn_deg"]) > AIM_ACCEPT_TURN_DEG:
        raise RuntimeError(f"aim: last look too far off ({1000 * dist:.1f} mm, {s['turn_deg']:.1f} deg)")
    if dist > AIM_DONE_XY_M or abs(s["turn_deg"]) > AIM_DONE_TURN_DEG:
        goal = pose.copy()
        goal[0] += s["dx"]
        goal[1] += s["dy"]
        goal[5] = (goal[5] + math.radians(s["turn_deg"]) + np.pi) % (2 * np.pi) - np.pi
        move_cartesian(arm, args, goal, 0.080, 0.8, "last nudge")
    pos, eul = arm.get_ee_pose_euler()
    pose = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3)]
    move_cartesian(arm, args, np.r_[pose[:2], grasp_z, pose[3:6]], 0.080, 1.2, "straight down")
    # Short-end grip (90 deg) only: look once more AT the grip height, fingers open around the piece. The target pixel
    # (327, 314) was measured from the demos at exactly this moment, so no height conversion
    # is needed here (24 Nov photo: 2x4 at 90 deg sat ~8 mm toward one finger although the
    # 0.205 m look said 1.8 mm). Nudge sideways only; the open fingers leave ~8 mm per side.
    pos, eul = arm.get_ee_pose_euler()
    pose = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3)]
    obb = (duplo_aim.detect_piece(wait_frame(wrist_getter(image_client)), args.target_color)
           if grip_mode == "short_ends" else None)
    if grip_mode != "short_ends":
        pass   # long-side and square grips are already good (user, 24 Nov); no extra look
    elif obb is not None:
        s = duplo_aim.solve_aim(pose, obb, force_square=first[0], short_end_trim_mm=trim90(args))
        dist = float(np.hypot(s["dx"], s["dy"]))
        print(f"[AIM grip-height look] shift={1000 * dist:.1f} mm "
              f"(piece at pixel {obb['cx']:.0f},{obb['cy']:.0f}; target {s['target_px'][0]:.0f},"
              f"{s['target_px'][1]:.0f})", flush=True)
        if dist > AIM_GRIP_LOOK_MAX_XY_M:
            raise RuntimeError(f"aim: grip-height look {1000 * dist:.1f} mm off; not gripping")
        if dist > AIM_DONE_XY_M:
            move_cartesian(arm, args, np.r_[pose[0] + s["dx"], pose[1] + s["dy"], grasp_z, pose[3:6]],
                           0.080, 0.8, "grip-height nudge")
    else:
        print("[AIM grip-height look] piece not visible between the fingers; gripping as lined up", flush=True)
    if args.target_color == "red" and first[0]:
        # Red square: plate or 2x2? Only the wrist camera at grip height can tell (head camera ~82%).
        red = duplo_aim.detect_piece(wait_frame(wrist_getter(image_client)), "red")
        if red is not None:
            kind, size, close = duplo_aim.red_square_kind(red)
            print(f"[RED CHECK] {kind} (outline {red['major_px']:.0f} x {red['minor_px']:.0f} px, "
                  f"sum {size:.0f}; plate <= {duplo_aim.RED_SIZE_SPLIT_PX:.1f} < 2x2)"
                  f"{'  CLOSE CALL' if close else ''}", flush=True)
            RUN_RESULT["red_square"] = {"kind": kind, "outline_sum_px": round(size, 1), "close_call": close}
        else:
            print("[RED CHECK] red piece not visible between the fingers; kind unknown", flush=True)
    pos, eul = arm.get_ee_pose_euler()
    pose = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3)]
    move_cartesian(arm, args, np.r_[pose[:2], grasp_z, pose[3:6]], 0.000, 1.0, "close")
    time.sleep(0.5)
    held = float(arm.get_gripper_distance())
    print(f"[AIM] gripper after squeeze {held:.4f} m", flush=True)
    if held <= GRIP_EMPTY_M:
        move_cartesian(arm, args, np.r_[pose[:2], grasp_z, pose[3:6]], 0.080, 0.8, "open (empty)")
        move_cartesian(arm, args, np.r_[pose[:2], AIM_LIFT_Z_M, pose[3:6]], 0.080, 1.2, "lift (empty)")
        if getattr(args, "empty_retry", True):
            raise _EmptyGrip("aim: gripper closed on nothing")
        raise RuntimeError("aim: gripper closed on nothing")
    # 2 Dec (run 133707): the dashboard's lift check reads the grip mode to know how wide a held brick may be
    # (short ends of a 2x4 = up to 65 mm). Code aiming did not record it, so a 52 mm short-end hold after a
    # code-aim fallback looked "too wide" and the session paused itself after a good pick.
    RUN_RESULT["aim_grip_mode"] = grip_mode
    move_cartesian(arm, args, np.r_[pose[:2], AIM_LIFT_Z_M, pose[3:6]], 0.000, 1.5, "lift")
    # Turn the wrist back to the demos' grasp angle so the model's carry plan starts from a
    # hand angle it knows (24 Nov: after a 45 deg aim turn all 20 carry targets failed IK).
    back = np.r_[pose[:2], AIM_LIFT_Z_M, duplo_aim.HOVER_RPY]
    if math.degrees(abs(((pose[5] - back[5]) + np.pi) % (2 * np.pi) - np.pi)) > AIM_DONE_TURN_DEG:
        move_cartesian(arm, args, back, 0.000, 1.2, "turn back for the model")
    return True


def code_takeoff(arm, args, cell):
    """Rise from the unfold pose to above the target cell with the TEACHER'S takeoff curve
    (build_grasp_replay_cases.condition_home_takeoff_actions, his 'Option A': one smooth
    minimum-jerk-style arc, height finished by 75% of the move, <= 11 mm and 4.5 deg per
    point, 30-44 points, played at his --takeoff-speed 0.30). Only the target differs: our
    cell position and hand angle from the DUPLO demos instead of his tilted cube hover pose."""
    import duplo_aim
    from build_grasp_replay_cases import condition_home_takeoff_actions
    pos, eul = arm.get_ee_pose_euler()
    start = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3),
                  float(arm.get_gripper_distance())]
    hover = np.r_[duplo_aim.CELL_GRASP_XY[cell], AIM_HOVER_Z_M, duplo_aim.HOVER_RPY]
    acts = condition_home_takeoff_actions(start, hover_pose=hover, hover_z_m=AIM_HOVER_Z_M,
                                          open_grip=0.078, max_steps=44)
    problems = workspace_problems(acts, start[:3])
    if problems:
        raise RuntimeError("takeoff: " + "; ".join(problems))
    waypoints, grippers = check_right_targets(arm, acts, args.margin, solve_with_retreat, JOINT_LOW, JOINT_UP,
                                              GRIPPER_MAX_M, max_soft_clip_rad=args.max_soft_clip_rad)
    if args.smooth_passes > 0:
        raw_wp = np.asarray(waypoints, dtype=float)
        waypoints = smooth_joint_waypoints(waypoints, alpha=0.20, passes=args.smooth_passes)
        validate_post_smoothing_waypoints(waypoints, raw_waypoints=raw_wp, margin=args.margin,
                                          max_soft_clip_rad=args.max_soft_clip_rad, max_joint_step_rad=0.25)
    duration = len(acts) / RATE_HZ / TAKEOFF_SPEED
    print(f"[TAKEOFF] teacher's Home->hover arc to {cell}: {len(acts)} points, {duration:.1f}s", flush=True)
    send_chunk(arm, waypoints, grippers, time_sec=duration, switch_delay_sec=0.05)
    time.sleep(duration + 0.3)


def code_transport(arm, args):
    """Carry the held piece to just above the brown pad with the TEACHER'S transport curve
    (build_grasp_replay_cases.condition_direct_transport_actions, his 'Scheme 1': straight lift,
    then one cosine arc that stays high for the first 45%; <= 11 mm / 5 deg per point; played at
    his --transport-speed 0.30). Target = above the demos' release spot instead of his
    BROWN_TARGET_HOVER_POSE6 (measured for his tilted cube grip). Grip stays fully closed."""
    import duplo_aim
    from build_grasp_replay_cases import condition_direct_transport_actions
    pos, eul = arm.get_ee_pose_euler()
    held = float(arm.get_gripper_distance())
    start = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3),
                  min(held, 0.080)]
    target = np.r_[duplo_aim.RELEASE_XY, duplo_aim.RELEASE_Z_M + PLACE_HOVER_ABOVE_M, duplo_aim.RELEASE_RPY]
    acts = condition_direct_transport_actions(start, held_grip=held, target_pose=target,
                                              clear_z_m=duplo_aim.CARRY_Z_M)
    acts[:, 6] = 0.0                      # keep squeezing as in our grasp (his preload would ease off)
    problems = workspace_problems(acts, start[:3])
    if problems:
        raise RuntimeError("transport: " + "; ".join(problems))
    waypoints, grippers = check_right_targets(arm, acts, args.margin, solve_with_retreat, JOINT_LOW, JOINT_UP,
                                              GRIPPER_MAX_M, max_soft_clip_rad=args.max_soft_clip_rad)
    if args.smooth_passes > 0:
        raw_wp = np.asarray(waypoints, dtype=float)
        waypoints = smooth_joint_waypoints(waypoints, alpha=0.20, passes=args.smooth_passes)
        validate_post_smoothing_waypoints(waypoints, raw_waypoints=raw_wp, margin=args.margin,
                                          max_soft_clip_rad=args.max_soft_clip_rad, max_joint_step_rad=0.25)
    duration = len(acts) / RATE_HZ / TRANSPORT_SPEED
    print(f"[TRANSPORT] teacher's carry arc to above the pad: {len(acts)} points, {duration:.1f}s", flush=True)
    send_chunk(arm, waypoints, grippers, time_sec=duration, switch_delay_sec=0.05)
    time.sleep(duration + 0.3)


def code_place(arm, args):
    """Carry the held piece to the brown pad and let go, from the demos' release pose
    (same idea as the teacher's Scheme 1 transport). Used when the model's carry plan
    fails the safety checks after a code grasp."""
    import duplo_aim
    pos, eul = arm.get_ee_pose_euler()
    here = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3)]
    above = np.r_[duplo_aim.RELEASE_XY, duplo_aim.CARRY_Z_M, duplo_aim.RELEASE_RPY]
    dist = float(np.linalg.norm(above[:3] - here[:3]))
    move_cartesian(arm, args, np.r_[here[:2], duplo_aim.CARRY_Z_M, here[3:6]], 0.000, 0.8, "up to carry height")
    move_cartesian(arm, args, above, 0.000, max(1.5, dist / 0.08), "carry to the pad")
    move_cartesian(arm, args, np.r_[above[:2], duplo_aim.RELEASE_Z_M, above[3:6]], 0.000, 1.2, "set down")
    move_cartesian(arm, args, np.r_[above[:2], duplo_aim.RELEASE_Z_M, above[3:6]], 0.080, 0.8, "open")
    move_cartesian(arm, args, np.r_[above[:2], duplo_aim.RELEASE_Z_M + RELEASE_LIFT_M, above[3:6]],
                   0.080, 1.2, "lift straight up after release")


def ask(prompt, allowed):
    while True:
        answer = input(prompt).strip().lower()
        if answer in allowed:
            return answer


def safe_finish(robot, finished_ok, confirm_exit_home=False, disconnect=True):
    """Never drop the arm silently. Home by itself only under the teacher's exit-Home rule,
    otherwise only after the operator types 'home'. disconnect=False: the dashboard bridge
    keeps the robot for the next pick."""
    if robot is None:
        return
    arm = getattr(robot, f"{ACTIVE_ARM}_arm")
    pos, _ = arm.get_ee_pose_euler()
    grip = float(arm.get_gripper_distance())
    print(f"[END] xyz={np.round(np.asarray(pos), 3).tolist()} grip={grip:.4f} clean_finish={finished_ok}", flush=True)
    decision = evaluate_exit_home_safety(
        policy="normal_if_safe_and_confirmed",
        exit_reason="normal_completion" if finished_ok else "stopped",
        confirm_exit_home=confirm_exit_home,
        holding_object=grip < 0.045,
        ee_z_m=float(np.asarray(pos).reshape(3)[2]))
    if decision["home_permitted"]:
        print("[HOME] clean finish, gripper empty, hand high: both arms go Home", flush=True)
        robot.go_home()
        time.sleep(4.0)
    else:
        if confirm_exit_home:
            print("[HOME NOT AUTOMATIC] " + ", ".join(decision["suppress_reasons"]), flush=True)
        if finished_ok:
            prompt = "Piece placed. Type 'home' to send BOTH arms Home, or 'off' to turn motors off: "
        else:
            prompt = ("Stopped early. If the arm holds a piece, take it out first. "
                      "Type 'home' (both arms go Home) or 'off' (motors off: SUPPORT THE ARM first): ")
        if ask(prompt, {"home", "off"}) == "home":
            robot.go_home()
            time.sleep(4.0)
    if not disconnect:
        return
    for fn in (getattr(robot, "disconnect", None), getattr(robot, "cleanup", None)):
        if callable(fn):
            fn()
            break


def teacher_placement(arm, actions):
    """Teacher's condition_placement_actions on this chunk. Raises ValueError when it finds no
    valid release in the chunk (then the code does a plain straight set-down)."""
    from build_grasp_replay_cases import condition_placement_actions
    pos, eul = arm.get_ee_pose_euler()
    held = float(arm.get_gripper_distance())
    start = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3), min(held, 0.080)]
    raw = np.asarray(actions, dtype=float).copy()
    raw[:, 6] = np.clip(raw[:, 6], 0.0, 0.080)
    gap = float(np.linalg.norm(raw[0, :3] - start[:3]))
    rot0 = float(np.max(np.abs((raw[0, 3:6] - start[3:6] + np.pi) % (2 * np.pi) - np.pi)))
    if gap > 0.030 or rot0 > math.radians(8):          # his envelope: 50 mm and 12 deg from the hand
        # his placement only takes a chunk that starts within 5 cm of the hand; after his carry arc
        # the model's chunk can start further away. Glide its first points from the hand (like his
        # --initial-bridge-steps); the model's release spot later in the chunk is kept.
        k = min(8, len(raw) - 1)
        d_rot = (raw[k, 3:6] - start[3:6] + np.pi) % (2 * np.pi) - np.pi
        for j in range(k):
            w = 0.5 - 0.5 * math.cos(math.pi * (j + 1) / (k + 1))
            raw[j, :3] = start[:3] + w * (raw[k, :3] - start[:3])
            raw[j, 3:6] = start[3:6] + w * d_rot
        print(f"[PLACE] model's chunk started {1000 * gap:.0f} mm / {math.degrees(rot0):.0f} deg from the hand: "
              f"glided in over {k} points", flush=True)
    cand, _, _ = condition_placement_actions(start, raw, held_grip=held, trim_release_tail=True)
    if float(np.max(cand[:, 6])) < GRIP_OPEN_M:
        raise ValueError("no release in the model's chunk")
    print(f"[PLACE] teacher's placement: straight set-down + gradual open, {len(cand)} points", flush=True)
    return cand


def finish_with_code_set_down(arm, args):
    import duplo_aim
    pos, eul = arm.get_ee_pose_euler()
    here = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3)]
    try:
        move_cartesian(arm, args, np.r_[here[:2], ARM_RELEASE_Z_M, here[3:6]], 0.000, 1.2, "set down")
        move_cartesian(arm, args, np.r_[here[:2], ARM_RELEASE_Z_M, here[3:6]], 0.080, 0.8, "open")
        move_cartesian(arm, args, np.r_[here[:2], ARM_RELEASE_Z_M + RELEASE_LIFT_M, here[3:6]],
                       0.080, 1.2, "lift straight up after release")
    except (RuntimeError, ValueError) as exc:
        print(f"[SET DOWN STOP] {exc}", flush=True)
        return 1
    print("[DONE] set down by the code and lifted clear", flush=True)
    raise _Finished()


class _Finished(Exception):
    """Raised inside run_motion when the code placed the piece; ends the run as a clean finish."""


def _code_place_lifted(arm, args, hook, lifted_sent):
    """The code carries a held piece: tell the dashboard it is lifted first (25 Nov: without this
    event his LIFTING_CHECK stopped the batch although the piece was placed)."""
    if not lifted_sent:
        _emit(hook, "lifted", width=float(arm.get_gripper_distance()))
    return finish_with_code_place(arm, args)


def finish_with_code_place(arm, args):
    print("[CODE PLACE] model's carry plan was rejected -> the code carries and places the piece", flush=True)
    try:
        code_place(arm, args)
    except (RuntimeError, ValueError) as exc:
        print(f"[CODE PLACE STOP] {exc}", flush=True)
        return 1
    print("[DONE] placed by the code and lifted clear", flush=True)
    raise _Finished()


# ---- VLA-led mode (--vla-led) ----------------------------------------------------------------
# Same split as the teacher's live_robot_runner.py: the model approaches and decides when to grip;
# code only checks with the wrist camera and shifts the hand by the measured offset before closing.
# His limits (condition_grasp_actions, hold_pose): ~5-6 px deadband, at most 15 mm sideways at
# grasp height, 25 mm at hover; past that he lifts to hover before moving sideways.
VLA_DEADBAND_M = 0.003          # ~6 wrist px at grip height (1.9 px/mm): smaller = grip as the model is
VLA_SLIDE_MAX_M = 0.015         # slide sideways at grip height up to this (teacher's 15 mm at grasp height;
                                #   long-side/square grips: open 80 mm fingers clear a 31.8 mm piece by ~24 mm a side)
VLA_SLIDE_MAX_SHORT_END_M = 0.006   # short-end (90 deg) grip: the 63.5 mm length leaves only ~8 mm a side
VLA_LIFT_SHIFT_MAX_M = 0.030    # 8-30 mm: up to the last-look height, shift, look again, down
VLA_HOP_M = 0.020              # height of the hop when the grip point must move more than a slide
VLA_TURN_FIX_DEG = 8.0         # model's wrist angle within this of the grip rule: keep the model's angle
VLA_TURN_MAX_DEG = 25.0         # more than this off: the model is clearly wrong -> code aim
VLA_MAX_OFF_CELL_M = 0.050      # model starts the grip this far from the head-camera cell = some other piece
                                #   (99 demos: 13 mm median, 35 mm 95%, 40 mm max; teacher uses 45 mm)
VLA_MAX_APPROACH_CHUNKS = 8     # model has not started the grip after this many chunks -> code aim
VLA_CLOSE_START_M = 0.070       # a chunk point below this gripper opening = the model has started closing


class _NeedCodeAim(Exception):
    """The model's grasp is clearly off: hand over to the code aiming (aim_and_grasp)."""


def _pose_now(arm):
    pos, eul = arm.get_ee_pose_euler()
    return np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3)]


def send_model_segment(arm, args, segment, label):
    """Run (part of) a model chunk with the same checks + teacher's smoothing as the main loop."""
    seg = np.asarray(segment, dtype=float).copy()
    bridge_chunk_start(seg, arm)
    pos, _ = arm.get_ee_pose_euler()
    midline_clamp(seg, f"{label}: ")
    problems = workspace_problems(seg, pos)
    if problems:
        raise RuntimeError(f"{label}: " + "; ".join(problems))
    waypoints, grippers = check_right_targets(arm, seg, args.margin, solve_with_retreat, JOINT_LOW, JOINT_UP,
                                              GRIPPER_MAX_M, max_soft_clip_rad=args.max_soft_clip_rad)
    if args.smooth_passes > 0:
        raw_wp = np.asarray(waypoints, dtype=float)
        waypoints = smooth_joint_waypoints(waypoints, alpha=0.20, passes=args.smooth_passes)
        validate_post_smoothing_waypoints(waypoints, raw_waypoints=raw_wp, margin=args.margin,
                                          max_soft_clip_rad=args.max_soft_clip_rad, max_joint_step_rad=0.25)
    seg_time = len(seg) / RATE_HZ / args.speed
    print(f"[SEND {label}] {len(seg)} model pts {seg_time:.2f}s xyz_end={np.round(seg[-1, :3], 3).tolist()}",
          flush=True)
    send_chunk(arm, waypoints, grippers, time_sec=seg_time, switch_delay_sec=0.05)
    time.sleep(seg_time + 0.15)


def plan_vla_grip_fix(pose6, obb, grasp_z, trim_mm):
    """Pure maths (testable offline): from the hand pose where the MODEL wants to grip and the wrist
    outline, return how the code adjusts it. Keeps the model's hand angle unless it is more than
    VLA_TURN_FIX_DEG from the grip rule. Raises _NeedCodeAim when the model is clearly off."""
    import duplo_aim
    try:
        ideal = duplo_aim.solve_aim(pose6, obb, short_end_trim_mm=trim_mm)
    except ValueError as exc:
        raise _NeedCodeAim(f"wrist geometry: {exc}") from exc
    turn = float(ideal["turn_deg"])
    if abs(turn) > VLA_TURN_MAX_DEG:
        raise _NeedCodeAim(f"model's wrist angle {turn:.0f} deg off the {ideal['mode']} grip")
    fix_turn = abs(turn) > VLA_TURN_FIX_DEG
    s = ideal if fix_turn else duplo_aim.solve_aim(pose6, obb, short_end_trim_mm=trim_mm, turn_override_deg=0.0)
    shift = float(np.hypot(s["dx"], s["dy"]))
    if shift > VLA_LIFT_SHIFT_MAX_M:
        raise _NeedCodeAim(f"model's grip point {1000 * shift:.0f} mm from the piece centre")
    goal = np.asarray(pose6, dtype=float).copy()
    if shift > VLA_DEADBAND_M:
        goal[0] += s["dx"]
        goal[1] += s["dy"]
    if fix_turn:
        goal[5] = (goal[5] + math.radians(turn) + np.pi) % (2 * np.pi) - np.pi
    goal[2] = grasp_z if goal[2] > grasp_z + 0.008 else goal[2]     # never lower than the model chose
    slide_max = VLA_SLIDE_MAX_SHORT_END_M if ideal["mode"] == "short_ends" else VLA_SLIDE_MAX_M
    how = ("as the model" if shift <= VLA_DEADBAND_M and not fix_turn else
           "slide" if shift <= slide_max and not fix_turn else "lift-shift-down")
    return {"goal": goal, "shift_m": shift, "turn_deg": turn, "turn_fixed": fix_turn, "how": how,
            "mode": ideal["mode"], "square": ideal["square"]}


def vla_grasp(arm, image_client, args):
    """The model has started to close: check the piece in the wrist camera, shift the hand by the
    offset (if any), then close. Raises _NeedCodeAim / RuntimeError like aim_and_grasp."""
    import duplo_aim
    grasp_z = args.grasp_z if args.grasp_z is not None else duplo_aim.DEMO_GRASP_Z_M
    pose = _pose_now(arm)
    frame = wait_frame(wrist_getter(image_client))
    if args.log_dir:
        try:
            Path(args.log_dir).mkdir(parents=True, exist_ok=True)
            out = Path(args.log_dir) / "vla_grip_wrist.jpg"
            if isinstance(frame, (bytes, bytearray, memoryview)):     # camera gave JPEG bytes
                out.write_bytes(bytes(frame))
            else:
                import base64
                out.write_bytes(base64.b64decode(enc_jpeg_b64(frame)))   # same encoder the server gets
            print(f"[VLA GRASP] wrist picture saved: {out}", flush=True)
        except Exception as exc:          # a log picture must never stop the arm
            print(f"[VLA GRASP] could not save the wrist picture: {exc}", flush=True)
    obb = duplo_aim.detect_piece(frame, args.target_color)
    if obb is None:
        raise _NeedCodeAim(f"wrist camera sees no {args.target_color} piece where the model wants to grip")
    if getattr(args, "finger_check", True):
        # second look, at grip height (the hover check can miss a brick hidden behind the hand)
        fc = duplo_aim.finger_path_blocked(frame, obb, args.target_color, duplo_aim.PX_PER_MM_AT_GRIP, 0.0)
        if fc["blocked"]:
            print(f"[FINGER CHECK] at the grip: {'/'.join(fc['colours']) or 'another'} brick in a finger's path "
                  f"({fc['sides']} mm2): not closing; up, the neighbour goes first", flush=True)
            RUN_RESULT["finger_check"] = {"where": "grip", "blocked": True, "sides": fc["sides"],
                                          "colours": fc["colours"], "action": "skip"}
            move_cartesian(arm, args, np.r_[pose[:2], AIM_HOVER_Z_M, pose[3:6]], 0.080, 1.2,
                           "straight up, gripper open (finger path blocked)")
            raise _Crowded()
    fix = plan_vla_grip_fix(pose, obb, grasp_z, trim90(args))
    print(f"[VLA GRASP] model grips at xyz={np.round(pose[:3], 3).tolist()}: piece {1000 * fix['shift_m']:.1f} mm "
          f"off, wrist {fix['turn_deg']:.1f} deg off the {fix['mode']} grip -> {fix['how']}"
          f"{' + turn' if fix['turn_fixed'] else ''}", flush=True)
    RUN_RESULT["vla_grasp"] = {"model_xyz": np.round(pose[:3], 4).tolist(),
                               "offset_mm": round(1000 * fix["shift_m"], 1),
                               "turn_off_deg": round(fix["turn_deg"], 1), "fix": fix["how"],
                               "turn_fixed": fix["turn_fixed"], "grip_mode": fix["mode"]}
    goal = fix["goal"]
    if fix["how"] == "slide":
        move_cartesian(arm, args, goal, 0.080, 0.8, "centre before the grip")
    elif fix["how"] == "lift-shift-down":
        # Teacher (_plan_aligned_hover_descent / severe offset near the table): never slide far at the
        # table. One continuous hop: up ~2 cm while moving over, down to grip height. 25 Nov robot run:
        # four separate stop-start moves (up, over, look, down) were slow and jerky.
        move_cartesian(arm, args, goal, 0.080, 1.5, "hop over to the piece centre", hop_m=VLA_HOP_M)
        # One look at grip height (the target pixel was measured from the demos at this height).
        here = _pose_now(arm)
        obb2 = duplo_aim.detect_piece(wait_frame(wrist_getter(image_client)), args.target_color)
        if obb2 is None:
            raise _NeedCodeAim("lost the piece after the hop")
        s = duplo_aim.solve_aim(here, obb2, force_square=fix["square"], short_end_trim_mm=trim90(args),
                                turn_override_deg=0.0)
        d = float(np.hypot(s["dx"], s["dy"]))
        print(f"[VLA GRASP check] {1000 * d:.1f} mm after the hop", flush=True)
        slide_max = VLA_SLIDE_MAX_SHORT_END_M if fix["mode"] == "short_ends" else VLA_SLIDE_MAX_M
        if d > min(slide_max, AIM_FINAL_MAX_XY_M):
            raise _NeedCodeAim(f"still {1000 * d:.0f} mm off after the hop")
        goal = np.r_[here[:2], goal[2], here[3:6]]
        if d > VLA_DEADBAND_M:
            goal[:2] += (s["dx"], s["dy"])
            move_cartesian(arm, args, goal, 0.080, 0.6, "small slide to centre")
    elif abs(goal[2] - pose[2]) > 0.002:
        move_cartesian(arm, args, goal, 0.080, 0.8, "down to grip height")
    if args.target_color == "red" and fix["square"]:
        red = duplo_aim.detect_piece(wait_frame(wrist_getter(image_client)), "red")
        if red is not None:
            kind, size, close = duplo_aim.red_square_kind(red)
            print(f"[RED CHECK] {kind} (outline sum {size:.0f}){'  CLOSE CALL' if close else ''}", flush=True)
            RUN_RESULT["red_square"] = {"kind": kind, "outline_sum_px": round(size, 1), "close_call": close}
    if getattr(args, "model_close", False):
        print("[VLA GRASP] centred and turned: the model closes from here", flush=True)
        return goal
    move_cartesian(arm, args, goal, 0.000, 1.0, "close")
    time.sleep(0.5)
    held = float(arm.get_gripper_distance())
    print(f"[VLA GRASP] gripper after squeeze {held:.4f} m", flush=True)
    if held <= GRIP_EMPTY_M:
        move_cartesian(arm, args, goal, 0.080, 0.8, "open (empty)")
        move_cartesian(arm, args, np.r_[goal[:2], AIM_LIFT_Z_M, goal[3:6]], 0.080, 1.2, "lift (empty)")
        if getattr(args, "empty_retry", True):
            raise _EmptyGrip("VLA grasp: gripper closed on nothing")
        raise RuntimeError("VLA grasp: gripper closed on nothing")
    # the model lifts and carries from here (it sees the closed gripper, as in the demos)


def vla_fallback_to_code_aim(arm, image_client, args, cell, reason):
    """Teacher-style recovery: straight up first, then the code aiming does the grip."""
    print(f"[VLA FALLBACK] {reason} -> code aiming does this grip", flush=True)
    RUN_RESULT["vla_fallback"] = reason
    pose = _pose_now(arm)
    if pose[2] < AIM_FINAL_Z_M - 0.002:
        move_cartesian(arm, args, np.r_[pose[:2], AIM_HOVER_Z_M, pose[3:6]], 0.080, 1.2, "straight up")
    aim_and_grasp(arm, image_client, args, cell=cell)


# ---- teacher's approach smoothing (--vla-led, on unless --no-teacher-approach) -------------------
# His v070 runner (live_robot_runner._run_descending_contact) never sends the model's approach chunk
# as it is: (1) piece not in the wrist camera and the hand far from the cell -> his
# condition_approach_actions(grid_hover_pose=...) = one straight line to the cell's hover pose;
# (2) piece in the wrist camera at hover height -> his _plan_aligned_hover_descent = one curved move
# that centres over the piece and goes down in the same motion (cosine ease); (3) at grip height the
# model only decides WHEN to close (his closure rule), and his refine_joint_steps splits big steps.
# DUPLO numbers instead of his cube ones: our hover 0.23 m (user 24 Nov), our grip height, our
# wrist-camera target pixel (duplo_aim.solve_aim), our grip-rule wrist turn.
TEACHER_HOVER_FAR_M = 0.045      # his rule: coarse grid hover only when > 45 mm from the cell and no wrist outline
TEACHER_DESCENT_MIN_Z_M = 0.020  # his descent only from at least this far above the grip height
TEACHER_DESCENT_MAX_XY_M = 0.060  # his descent cap was +-42 mm; 26 Nov a brick 42-44 mm off its cell missed it -> 60 mm
TEACHER_DESCENT_MAX_TURN_DEG = 60.0  # his descent turns the wrist up to this (his own cap 105 deg); 25 Nov
                                    # robot: a 135 deg piece was 35-38 deg off, so the model wandered instead
TEACHER_CLOSE_WAIT_CHUNKS = 2
CARRY_FLOOR_Z_M = 0.230          # holding a piece: hand never lower than this away from the pad (demos carried ~0.227)
CARRY_FLOOR_FULL_M = 0.045      # farther than this from the release spot: full carry floor
CARRY_FLOOR_NONE_M = 0.012      # nearer than this: no floor (set the piece down); in between it slopes down    # at grip height: model chunks to wait for its close before the code closes


def teacher_hover_descent(pose6, grip_m, goal6, straight_down=False):
    """Copy of the teacher's _plan_aligned_hover_descent shape: XY ease-in over 8 or 14 points,
    Z ease from point 1 or 3, 20 or 26 points; the wrist turns along with the XY part."""
    start = np.asarray(pose6, dtype=float)
    corr = float(np.hypot(goal6[0] - start[0], goal6[1] - start[1]))
    n_total, horiz, z0 = (26, 14, 3) if corr > 0.015 else (20, 8, 1)
    if straight_down:                       # --straight-down: all of the sideways part + turn before the first mm down
        horiz = 14 if corr > 0.015 else 10
        z0, n_total = horiz, horiz + 19
    z_span = max(1, n_total - z0)
    seg = np.empty((n_total, 7))
    w_xy = np.array([0.5 * (1 - math.cos(math.pi * min(1.0, (i + 1) / horiz))) for i in range(n_total)])
    seg[:, :2] = start[:2] + w_xy[:, None] * (np.asarray(goal6[:2]) - start[:2])
    seg[:, 3:6] = slerp_euler(start[3:6], goal6[3:6], w_xy)
    for i in range(n_total):
        u = 0.0 if i + 1 <= z0 else min(1.0, (i + 1 - z0) / z_span)
        seg[i, 2] = start[2] + 0.5 * (1 - math.cos(math.pi * u)) * (goal6[2] - start[2])
    seg[:, 6] = min(max(float(grip_m), 0.072), 0.080)          # his open grip during the descent
    return seg


def _px_per_mm_here(pose, obb):
    """Wrist-image pixels per mm on the table at this hand pose (from the camera calibration)."""
    import duplo_aim
    a = duplo_aim.raycast_wrist_pixel_to_table(pose, float(obb["cx"]), float(obb["cy"]))
    b = duplo_aim.raycast_wrist_pixel_to_table(pose, float(obb["cx"]) + 20.0, float(obb["cy"]))
    if a is None or b is None:
        return None
    d_mm = 1000.0 * float(np.hypot(b[0] - a[0], b[1] - a[1]))
    return 20.0 / d_mm if d_mm > 1e-6 else None


def _closing_axis_before_turn(s, obb, fix_turn):
    """Direction (image deg) the fingers will close along, in THIS picture. After the grip turn they close
    left-right in the wrist image (0 deg), so before the turn it is that direction rotated back."""
    import duplo_aim
    if not fix_turn:
        return 0.0
    long_deg = float(obb["long_axis_deg"])
    if s["mode"] == "square_flat_side":
        r = duplo_aim.wrap_deg(duplo_aim.SQUARE_FACE_DEG - long_deg, 90.0)
    elif s["mode"] == "short_ends":
        r = duplo_aim.wrap_deg(duplo_aim.SHORT_END_AXIS_DEG - long_deg, 180.0)
    else:
        r = duplo_aim.wrap_deg(duplo_aim.LONG_SIDE_AXIS_DEG - long_deg, 180.0)
    return -r


def teacher_approach_segment(arm, image_client, args, cell, actions):
    """One approach chunk the teacher's way. Returns (segment, kind); segment None = use the model's."""
    import duplo_aim
    pose = _pose_now(arm)
    grip = min(float(arm.get_gripper_distance()), 0.080)
    grasp_z = args.grasp_z if args.grasp_z is not None else duplo_aim.DEMO_GRASP_Z_M
    frame = wait_frame(wrist_getter(image_client))
    _save_wrist_photo(args, f"approach_{RUN_RESULT.setdefault('_approach_n', 0):02d}_wrist.jpg", frame)   # logging
    RUN_RESULT["_approach_n"] += 1
    obb = duplo_aim.detect_piece(frame, args.target_color)
    hover = np.r_[duplo_aim.CELL_GRASP_XY[cell], AIM_HOVER_Z_M, duplo_aim.HOVER_RPY]
    dist = float(np.linalg.norm(pose[:2] - hover[:2]))
    if dist > TEACHER_HOVER_FAR_M:
        # far from the cell: always his straight line to the cell hover (his rule also needs "no wrist
        # outline"; ours drops that, because over the pad the wrist sees the piece just placed there)
        try:
            seg, _, _ = condition_approach_actions(
                np.r_[pose, grip], np.asarray(actions, dtype=float), max_position_m=0.040,
                wrist_obb=None, hover_z_m=AIM_HOVER_Z_M, grid_hover_pose=hover, adaptive_steps=True)
        except ValueError as exc:
            print(f"[TEACHER APPROACH] grid hover not used ({exc}); model's chunk", flush=True)
            return None, "model"
        seg, _ = trim_segment_idle_tail(seg, keep_tail_hold=2, min_points=12)
        print(f"[TEACHER APPROACH] no piece in the wrist camera, {1000 * dist:.0f} mm from {cell}: "
              f"straight line to its hover ({len(seg)} pts)", flush=True)
        return seg, "grid hover"
    if obb is not None and pose[2] >= grasp_z + TEACHER_DESCENT_MIN_Z_M:
        try:
            ideal = duplo_aim.solve_aim(pose, obb, short_end_trim_mm=trim90(args))
        except ValueError as exc:
            print(f"[TEACHER APPROACH] wrist geometry ({exc}); model's chunk", flush=True)
            return None, "model"
        turn = float(ideal["turn_deg"])
        fix_turn = abs(turn) > VLA_TURN_FIX_DEG          # same grip-rule turn rule as vla_grasp
        s = ideal if fix_turn else duplo_aim.solve_aim(pose, obb, short_end_trim_mm=trim90(args),
                                                        turn_override_deg=0.0)
        shift = float(np.hypot(s["dx"], s["dy"]))
        if (shift > MOVED_AWAY_M and getattr(args, "wrist_first", True) and shift <= WRIST_FIRST_MAX_M
                and "wrist_first" not in RUN_RESULT):        # once per try: still off after the slide -> head camera
            # 2 Dec (user: "wrist first, then the pad"): the wrist sees exactly one whole brick of this colour ->
            # it is the one; slide over it at hover height (this pick's cell position becomes that spot), and the
            # next look does the usual centre + descent. Two of that colour or one cut off -> the head camera.
            n_same, cut = wrist_same_colour_bricks(frame, args.target_color)
            if n_same == 1 and not cut:
                seen = np.r_[pose[0] + s["dx"], pose[1] + s["dy"]]
                duplo_aim.CELL_GRASP_XY[cell] = (float(seen[0]), float(seen[1]))
                RUN_RESULT["wrist_first"] = {"shift_mm": round(1000 * shift, 1), "cell": cell,
                                             "seen_xy": [round(float(v), 4) for v in seen]}
                print(f"[WRIST FIRST] the {args.target_color} brick is {1000 * shift:.0f} mm from {cell}, the wrist "
                      f"sees just this one: going straight over it", flush=True)
                goal = np.r_[seen, max(float(pose[2]), AIM_HOVER_Z_M), pose[3:6]]
                n = max(12, int(math.ceil(shift / 0.006)))
                w = 0.5 - 0.5 * np.cos(np.pi * np.linspace(1.0 / n, 1.0, n))
                seg = np.empty((n, 7))
                seg[:, :6] = pose + w[:, None] * (goal - pose)
                seg[:, 6] = max(grip, VLA_CLOSE_START_M + 0.005)
                return seg, "wrist first"
            print(f"[WRIST FIRST] not used: the wrist sees {n_same} {args.target_color} brick(s)"
                  f"{', one cut off by the edge' if cut else ''}; asking the head camera", flush=True)
        if shift > MOVED_AWAY_M and getattr(args, "repick_moved", True):
            print(f"[MOVED] the {args.target_color} brick is {1000 * shift:.0f} mm from where the head camera "
                  f"saw it: not going down; up, look again, pick it at its new place", flush=True)
            RUN_RESULT["moved"] = {"shift_mm": round(1000 * shift, 1), "cell": cell,
                                   # 2 Dec: hand xy that would centre on the brick the wrist sees (same meaning as
                                   # a cell's grasp xy), so the dashboard can go there if the head camera keeps
                                   # giving the same cell while the wrist keeps seeing the brick elsewhere
                                   "seen_xy": [round(float(pose[0] + s["dx"]), 4), round(float(pose[1] + s["dy"]), 4)]}
            raise _Moved()
        if shift > TEACHER_DESCENT_MAX_XY_M or abs(turn) > TEACHER_DESCENT_MAX_TURN_DEG:
            print(f"[TEACHER APPROACH] piece {1000 * shift:.0f} mm / {turn:.0f} deg off: too far for his "
                  f"descent; model's chunk", flush=True)
            return None, "model"
        if getattr(args, "finger_check", True):
            ppm = _px_per_mm_here(pose, obb)
            if ppm is not None:
                closing = _closing_axis_before_turn(s, obb, fix_turn)
                fc = duplo_aim.finger_path_blocked(frame, obb, args.target_color, ppm, closing)
                if fc["blocked"]:
                    alt = None
                    if s["mode"] == "square_flat_side" and fc["turned_free"]:
                        # a 2x2 / plate can be held on its other two faces: turn the grip a quarter more
                        options = [t for t in (turn + 90.0, turn - 90.0) if abs(t) <= TEACHER_DESCENT_MAX_TURN_DEG]
                        alt = min(options, key=abs) if options else None
                    if alt is None:
                        print(f"[FINGER CHECK] {'/'.join(fc['colours']) or 'another'} brick in a finger's path "
                              f"({fc['sides']} mm2): not going down; the neighbour goes first", flush=True)
                        RUN_RESULT["finger_check"] = {"where": "hover", "blocked": True, "sides": fc["sides"],
                                                      "colours": fc["colours"], "action": "skip"}
                        raise _Crowded()
                    print(f"[FINGER CHECK] {'/'.join(fc['colours'])} brick in a finger's path: square piece, "
                          f"gripping its other two faces (wrist turn {turn:.0f} -> {alt:.0f} deg)", flush=True)
                    RUN_RESULT["finger_check"] = {"where": "hover", "blocked": True, "sides": fc["sides"],
                                                  "colours": fc["colours"], "action": "turn", "turn_deg": round(alt, 1)}
                    turn, fix_turn = alt, True
                    s = duplo_aim.solve_aim(pose, obb, short_end_trim_mm=trim90(args), turn_override_deg=alt)
        goal = pose.copy()
        goal[0] += s["dx"]
        goal[1] += s["dy"]
        goal[2] = grasp_z
        if fix_turn:
            goal[5] = (goal[5] + math.radians(turn) + np.pi) % (2 * np.pi) - np.pi
        print(f"[TEACHER APPROACH] piece in the wrist camera {1000 * shift:.0f} mm off"
              f"{f', wrist turn {turn:.0f} deg' if fix_turn else ''}: {'centre first, then straight down' if getattr(args, 'straight_down', False) else 'his curved centre + descent'} "
              f"{pose[2]:.3f} -> {grasp_z:.3f} m", flush=True)
        RUN_RESULT.setdefault("teacher_approach", []).append(
            {"kind": "descent", "shift_mm": round(1000 * shift, 1), "turn_deg": round(turn, 1),
             "turn_fixed": fix_turn, "from_z": round(float(pose[2]), 3)})
        return teacher_hover_descent(pose, grip, goal, getattr(args, "straight_down", False)), "descent"
    return None, "model"


PREFETCH_SEND_EARLY_S = 0.03     # hand over the next chunk this long before the current one ends
PREFETCH_MAX_SKIP = 15           # more steps out of date than this = too stale, observe again
PREFETCH_MAX_GAP_M = 0.020       # first used target this far from the measured hand = observe again
PREFETCH_WAIT_S = 3.0            # server slower than this = observe again


def blend_chunks(old_tail, new, n):
    """Cross-fade: point j of the result = old plan's point j and new plan's point j mixed with
    weight (j+1)/(n+1) on the new one, for j < n; the rest is the new plan. Both are the MODEL's
    predictions for the same moments (old_tail starts where the last chunk stopped being sent),
    so nothing is invented: at the handover the arm keeps following the old plan and slides over."""
    out = np.asarray(new, dtype=float).copy()
    old_tail = np.asarray(old_tail, dtype=float)
    n = int(min(n, len(old_tail), len(out)))
    if n <= 0:
        return out
    w = (np.arange(1, n + 1) / (n + 1.0))[:, None]
    a, b = old_tail[:n], out[:n]
    d = b - a
    d[:, 3:6] = (d[:, 3:6] + np.pi) % (2 * np.pi) - np.pi        # angles: shortest way round
    out[:n] = a + w * d
    return out


def take_prefetch(pending, arm, args, index):
    """Use the chunk asked for while the last one was still moving (teacher's AsyncPredictClient.poll).
    The model planned it from where the arm was at the observation; the arm has moved on since, so
    the steps it has already passed are dropped (the latency compensation RTC / ABC use) and the
    chunk is padded back to 50 with its last point; then its first --blend-overlap steps are
    cross-faded from the old chunk's plan (blend_chunks). Returns (actions, payload) or (None, None)."""
    future, payload, t_obs, old_tail = pending
    try:
        raw = np.asarray(future.result(timeout=PREFETCH_WAIT_S), dtype=float)
    except Exception as exc:          # timeout or server error: just observe again
        future.cancel()
        print(f"[PREFETCH {index}] miss ({type(exc).__name__}); observing again", flush=True)
        return None, None
    step_s = 1.0 / (RATE_HZ * args.speed)
    k = int(round((time.monotonic() - t_obs) / step_s))
    if k > PREFETCH_MAX_SKIP:
        print(f"[PREFETCH {index}] miss ({k} steps out of date); observing again", flush=True)
        return None, None
    actions = np.vstack([raw[k:], np.repeat(raw[-1:], k, axis=0)]) if k else raw
    jump_mm = 1000 * float(np.linalg.norm(actions[0, :3] - old_tail[0, :3])) if old_tail is not None else 0.0
    if old_tail is not None and args.blend_overlap > 0:
        actions = blend_chunks(old_tail, actions, args.blend_overlap)
    pos, _ = arm.get_ee_pose_euler()
    gap = float(np.linalg.norm(actions[0, :3] - np.asarray(pos, dtype=float).reshape(3)))
    if gap > PREFETCH_MAX_GAP_M:
        print(f"[PREFETCH {index}] miss (starts {1000 * gap:.0f} mm from the hand); observing again", flush=True)
        return None, None
    print(f"[PREFETCH {index}] hit: planned {1000 * (time.monotonic() - t_obs):.0f} ms ago, "
          f"skipped {k} passed steps, starts {1000 * gap:.0f} mm from the hand"
          f"{f', old/new plans {jump_mm:.0f} mm apart -> blended over {args.blend_overlap}' if old_tail is not None and args.blend_overlap else ''}",
          flush=True)
    return actions, payload


class _HoldRequested(Exception):
    """The dashboard asked to hold (pause/cancel): stop at the next safe point."""


class _Preempted(Exception):
    """The dashboard switched to another brick before the grip (his pre-grasp preemption):
    lift the open gripper straight up and end the pick; the arm stays up for the new brick."""


# 8 Dec (run 104030): a 2x4 held by its short ends keeps the fingers 52-54 mm apart (open = 69), so 'lifted' was never sent
# and the dashboard ended the batch although the brick went into its box. Other grips: GRIP_CLOSED_M, as before.
LIFTED_SHORT_ENDS_MAX_M = 0.062
LIFTED_ABOVE_GRASP_M = 0.030     # after the grip, the hand this much higher = 'lifted' (dashboard's lift check)


def _emit(hook, event, **info):
    """Tell the dashboard bridge how far the pick is. Returns its answer: False (go on), True
    (hold), or "preempt" (switch to another brick, only ever before the gripper closes)."""
    if hook is None:
        return False
    return hook(event, **info)


def _gate(hook, event, **info):
    """A point where the dashboard may stop the pick: before the takeoff ends, every chunk before
    the grip, and right before the gripper closes ('pre_close', even when already lined up)."""
    answer = _emit(hook, event, **info)
    if answer == "preempt":
        raise _Preempted()
    if answer:
        raise _HoldRequested()


PICK_PREEMPTED = 3     # run_motion's return code when the dashboard switched brick before the grip
PICK_CROWDED = 4       # ... when another brick is in a finger's path: not picked now, the neighbour goes first


class _Crowded(Exception):
    """Another brick is in a finger's path (finger-path check): leave this brick for later."""


PICK_MOVED = 5         # 30 Nov: at the hover the brick is much further from its cell than the head camera said
MOVED_AWAY_M = 0.060   # = the teacher's descent limit (TEACHER_DESCENT_MAX_XY_M)
WRIST_FIRST_MAX_M = 0.150     # wrist first: go straight over a brick at most this far away (it is in the wrist view)
WRIST_EDGE_PX = 6             # a brick outline this close to the wrist view's work box edge is cut off: not trusted


def wrist_same_colour_bricks(frame, colour):
    """2 Dec, wrist first: how many bricks of this colour the wrist camera sees in its whole work box, and
    whether any of them is cut off by the edge (same colour mask and size limits as duplo_aim.detect_piece)."""
    import cv2
    import duplo_aim
    bgr = (cv2.imdecode(np.frombuffer(bytes(frame), dtype=np.uint8), cv2.IMREAD_COLOR)
           if isinstance(frame, (bytes, bytearray, memoryview)) else np.asarray(frame))
    if bgr is None or bgr.ndim != 3:
        return 0, True
    mask = duplo_aim.wrist_mask(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), colour)
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]
    x0, y0, x1, y1 = duplo_aim.WRIST_WORK_BOX
    n, cut = 0, False
    for c in contours:
        if float(cv2.contourArea(c)) < duplo_aim.WRIST_MIN_AREA_PX:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bx + bw < x0 or bx > x1 or by + bh < y0 or by > y1:
            continue                          # outside the work box: not on the grid under the hand
        n += 1
        if bx <= x0 + WRIST_EDGE_PX or by <= y0 + WRIST_EDGE_PX or bx + bw >= x1 - WRIST_EDGE_PX                 or by + bh >= y1 - WRIST_EDGE_PX:
            cut = True
    return n, cut


class _Moved(Exception):
    """30 Nov (runs 105417, 141050: the user moved the brick while the arm flew to it): at the hover the wrist sees
    the brick more than MOVED_AWAY_M from where the head camera put it. Not going down: straight up, the head
    camera looks again (his empty-grasp retry path) and the arm goes to the brick's new cell. --no-repick-moved =
    go on with the model's chunk as before."""


def _step_aside(arm, args, why):
    """2 Dec: up, then over this arm's pad (where it waits after a place anyway), so the arm does not hide the grid
    from the head camera's next look (runs 141155 / 152039: a hovering arm hid the brick or its neighbour).
    --no-moved-aside = only straight up, as before."""
    here = _pose_now(arm)
    if getattr(args, "model_drop", False) and getattr(args, "moved_aside", True):
        # 8 Dec, container mode: the container stands where the pad was, and the hover height is too low to cross its
        # wall. Only straight up here; nothing was dropped, so the run then ends with Home, which clears the view.
        for z in (OVER_BOX_CLEAR_Z_M, AIM_HOVER_Z_M):
            if here[2] >= z - 0.003:
                return
            try:
                move_cartesian(arm, args, np.r_[here[:2], z, here[3:6]], 0.080, 1.2, f"straight up ({why}), then Home")
                return
            except (RuntimeError, ValueError):
                if z == AIM_HOVER_Z_M:
                    raise
    if here[2] < AIM_HOVER_Z_M - 0.003:
        move_cartesian(arm, args, np.r_[here[:2], AIM_HOVER_Z_M, here[3:6]], 0.080, 1.2, f"straight up ({why})")
    if getattr(args, "moved_aside", True):
        import duplo_aim
        here = _pose_now(arm)
        aside = np.r_[duplo_aim.RELEASE_XY, max(AIM_HOVER_Z_M, here[2]), duplo_aim.RELEASE_RPY]
        dist = float(np.linalg.norm(aside[:2] - here[:2]))
        if dist > 0.02:
            move_cartesian(arm, args, aside, 0.080, max(1.5, dist / 0.08), f"aside over the pad ({why})")


def fly_from_box(arm, args, cell):
    """7 Dec, skip Home: the empty hand leaves the container for the next brick: up, across level (so it never drags
    through a box wall), down to the usual hover over the cell. From there the pick is the normal one."""
    import duplo_aim
    here = _pose_now(arm)
    if here[2] < OVER_BOX_CLEAR_Z_M - 0.003:
        move_cartesian(arm, args, np.r_[here[:2], OVER_BOX_CLEAR_Z_M, here[3:6]], 0.080, 0.6, "up, clear of the container")
        here = _pose_now(arm)
    over = np.r_[duplo_aim.CELL_GRASP_XY[cell], max(OVER_BOX_CLEAR_Z_M, float(here[2])), duplo_aim.HOVER_RPY]
    dist = float(np.linalg.norm(over[:2] - here[:2]))
    move_cartesian(arm, args, over, 0.080, max(1.2, dist / 0.12), f"across to {cell} (no Home in between)")
    move_cartesian(arm, args, np.r_[over[:2], AIM_HOVER_Z_M, over[3:6]], 0.080, 0.8, f"down to the hover over {cell}")


def wait_beside(arm, args):
    """7 Dec, skip Home: the head camera misses a brick while the hand is over the container: the hand goes back over
    the box nearest its own side (teal for the right arm, red for the left), where it hides the least. Raises if the
    move is not possible (the caller goes Home)."""
    here = _pose_now(arm)
    if here[2] < OVER_BOX_CLEAR_Z_M - 0.003:
        move_cartesian(arm, args, np.r_[here[:2], OVER_BOX_CLEAR_Z_M, here[3:6]], 0.080, 0.6, "up, clear of the container")
        here = _pose_now(arm)
    spot = np.asarray(WAIT_BESIDE[args.arm], dtype=float)
    xy = spot[:2]
    dist = float(np.linalg.norm(xy - here[:2]))
    if dist > 0.02:
        move_cartesian(arm, args, np.r_[xy, OVER_BOX_CLEAR_Z_M, spot[2:]], 0.080,
                       max(1.0, dist / 0.12), "aside, so the head camera sees the grid")


def _aim_lost(arm, args, exc):
    """2 Dec (run 131523: the user shifted the brick during the last approach; the model went down where it was,
    code aiming then saw no brick / a 78 mm shift and the pick STOPPED, so it was never tried again). Gripper
    still empty -> the moved-brick path: up, the dashboard looks again and retries. Holding something, or
    --no-aim-lost-retry -> the old stop (return 1)."""
    if getattr(args, "aim_lost_retry", True) and float(arm.get_gripper_distance()) >= GRIP_HELD_MAX_M:
        print(f"[AIM LOST] {exc}; gripper empty: up, look again, try again", flush=True)
        RUN_RESULT["moved"] = {"aim_lost": str(exc)}
        raise _Moved()
    return 1


PICK_EMPTY = 6         # 30 Nov: the gripper closed on nothing (brick moved / missed); arm already open and lifted


class _EmptyGrip(Exception):
    """30 Nov (run 111214, user testing recovery: the brick was moved during the last descent): the gripper
    closed on nothing. Before, the pick stopped and waited for the operator. Now it goes the teacher's way:
    his session's empty-grasp path (EMPTY_GRASP_CONFIRMED -> retry, his 2 attempts per brick) looks again
    and picks the brick where it is now. --no-empty-retry = stop as before."""


def run_motion(args, server, health, *, robot=None, image_client=None, target=None, hook=None,
               from_home=True, stay_up=False, ask_terminal=True):
    """One pick. Stand-alone (robot=None): creates the robot (both arms home), finds the piece with
    the head camera, and disconnects at the end. From the dashboard bridge (duplo_bridge.py):
    robot / image_client / target are given and kept, and hook(event, **info) hears 'approach',
    'grasped', 'lifted'; its True answer means hold.
    from_home=False: the arm is already up after the last pick (no unfold, no takeoff; the teacher's
    straight line to the cell's hover does the move). stay_up=True: after a clean place the arm stays
    lifted over the pad for the next pick (teacher's runner: Home only when the batch ends).
    stay_up = a function (7 Dec, container mode): asked at the end, and only after a clean drop; True = stay up."""
    own_robot = robot is None
    finished_ok = False
    import concurrent.futures
    prefetcher = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="duplo-predict")
    try:
        if own_robot:
            from teleimager.image_client import ImageClient
            from xr_teleoperate2.robot_control.robot_dual_touch import DualTouchRobot
            print("[ROBOT] DualTouchRobot starts and homes BOTH arms", flush=True)
            robot = DualTouchRobot()
            time.sleep(2.0)
            image_client = ImageClient(host=args.img_host, auto_subscribe=False)
            image_client.start_subscriptions()
        arm = getattr(robot, f"{args.arm}_arm")
        if target is not None and target.get("xy") is not None:
            # 2 Dec: the dashboard says "go where the wrist saw it" (the head camera's cell was wrong twice):
            # this pick's cell position is the wrist's spot (every cell lookup below uses it); the next
            # apply_arm_config puts the taught cell table back
            import duplo_aim
            duplo_aim.CELL_GRASP_XY[target["cell"]] = (float(target["xy"][0]), float(target["xy"][1]))
            print(f"[WRIST SPOT] {target['cell']}: going to where the wrist saw the brick "
                  f"{np.round(target['xy'], 3).tolist()} (not the cell centre)", flush=True)
        if target is None:
            target = head_camera_check(image_client, args.target_color, args.arm) if args.target_color else None
        if args.target_color and target is None:
            print("[STOP] head camera found no target piece; check the table and the colour word", flush=True)
            return 1
        if not from_home and float(_pose_now(arm)[2]) < DONE_MIN_Z_M:
            from_home = True                       # not up after all: start the normal way
        if from_home:
            unfold_from_home(arm, args.unfold_s)

        session = "duplo-" + uuid.uuid4().hex[:8]
        took_off = not from_home
        if not from_home:
            print(f"[START] arm already up at {np.round(_pose_now(arm)[:3], 3).tolist()}: "
                  f"straight to {target['cell']} (no Home in between)", flush=True)
            if getattr(args, "model_drop", False):
                try:
                    fly_from_box(arm, args, target["cell"])
                    RUN_RESULT["skipped_home"] = True
                except (RuntimeError, ValueError) as exc:
                    print(f"[SKIP HOME] not possible ({exc}): Home first, as before", flush=True)
                    robot.go_home()
                    time.sleep(4.0)
                    from_home, took_off = True, False
                    unfold_from_home(arm, args.unfold_s)
        if from_home and (args.aim or args.vla_led) and args.code_takeoff:
            try:
                code_takeoff(arm, args, target["cell"])
                took_off = True
            except (RuntimeError, ValueError) as exc:
                print(f"[TAKEOFF FALLBACK] {exc}; the model does the rise instead", flush=True)
        _gate(hook, "approach")
        lifted_sent = False
        grasped_sent = False                 # 4 Dec: --model-close tells the dashboard 'grasped' when it lifts
        lift_first = bool(getattr(args, "lift_first", True))
        lifted_xy = None                     # where that lift was done
        lifted_high = False                  # --model-drop --model-close: code lift to LIFT_FIRST_Z_M done
        chunk_time = args.exec_steps / RATE_HZ / args.speed
        was_closed = False
        released = False
        been_high = False
        aimed = False
        transported = False
        teacher_placed = False
        approach_chunks = 0
        descended = False                    # teacher's curved descent done: at grip height, gripper open
        close_waits = 0
        model_drop = bool(getattr(args, "model_drop", False))   # the dashboard's args have no such switch
        max_approach = getattr(args, "max_approach_chunks", None) or VLA_MAX_APPROACH_CHUNKS
        model_close = bool(getattr(args, "model_close", False))
        hold_pose = None                     # --model-close: the centred grip pose the hand stays on until closed
        risen = False                        # --model-close: hand back up at the carry floor after the model's own lift
        close_wait = 0
        drop_z = None
        drop_blocked = 0                     # --hold-still: chunks in a row that wanted to open away from the container
        seq = 0
        pending = None                       # (future, payload, observation time) of a prefetched chunk
        for index in range(args.max_chunks):
            if not was_closed:                              # hold / switch only before the grip
                _gate(hook, "tick")
            actions = None
            if pending is not None:
                actions, payload = take_prefetch(pending, arm, args, index)
                pending = None
            if actions is None:
                payload = observe(arm, image_client, session, seq, args)
                seq += 1
                actions = predict(server, payload, health)
            segment = actions[:args.exec_steps].copy()
            segment[:, 6] = np.clip(segment[:, 6], 0.0, 0.080)   # same clip as the training converter
            hold_tail = None                     # --hold-still: the plan after the closing chunk, moved to the held spot
            conditioned = False                  # segment replaced by the teacher's approach path
            pos, _ = arm.get_ee_pose_euler()
            if float(np.asarray(pos).reshape(3)[2]) >= AIM_BEEN_HIGH_Z_M:
                been_high = True
            if args.vla_led and not was_closed and hold_pose is None:
                # VLA-led approach (teacher's _run_descending_contact / _run_grasping split): the model
                # moves; when its chunk starts to close the gripper, the code checks + centres + closes.
                import duplo_aim
                approach_chunks += 1
                reason = None
                closing = np.flatnonzero(segment[:, 6] < VLA_CLOSE_START_M)
                starts_grip = bool(len(closing) and np.any(segment[:, 6] < GRIP_CLOSED_M))
                k = int(closing[0]) if len(closing) else 0
                if args.teacher_approach and not descended and starts_grip:
                    # teacher: the model's close counts only near the piece AND low (his z <= 0.168 rule);
                    # earlier, his approach path (hover line / curved descent) moves the hand first
                    here = _pose_now(arm)
                    far = float(np.linalg.norm(here[:2] - np.asarray(duplo_aim.CELL_GRASP_XY[target["cell"]])))
                    gz = args.grasp_z if args.grasp_z is not None else duplo_aim.DEMO_GRASP_Z_M
                    if far > TEACHER_HOVER_FAR_M or here[2] >= gz + TEACHER_DESCENT_MIN_Z_M:
                        print(f"[TEACHER APPROACH] model starts closing {1000 * far:.0f} mm from "
                              f"{target['cell']} at z={here[2]:.3f}: ignored, his approach first", flush=True)
                        starts_grip = False
                if descended:
                    # Teacher: after his descent the hand is centred at grip height; the model only
                    # decides WHEN to close (anywhere in its chunk). It does not close within
                    # TEACHER_CLOSE_WAIT_CHUNKS -> the code closes (his closure fallback).
                    model_closes = bool(np.any(actions[:, 6] < GRIP_CLOSED_M))
                    if not model_closes and close_waits < TEACHER_CLOSE_WAIT_CHUNKS:
                        close_waits += 1
                        print(f"[TEACHER GRASP] chunk {index}: at grip height, model not closing yet "
                              f"({close_waits}/{TEACHER_CLOSE_WAIT_CHUNKS}); holding still", flush=True)
                        RUN_RESULT["teacher_close_waits"] = close_waits
                        continue
                    print(f"[TEACHER GRASP] chunk {index}: "
                          f"{'model closes' if model_closes else 'model did not close -> code closes'}", flush=True)
                    RUN_RESULT["teacher_close_by"] = "model" if model_closes else "code"
                    starts_grip, k = True, 0
                elif starts_grip:
                    grip_xy = segment[int(closing[0]), :2]
                    off_cell = float(np.linalg.norm(grip_xy - np.asarray(duplo_aim.CELL_GRASP_XY[target["cell"]])))
                    if off_cell > VLA_MAX_OFF_CELL_M:
                        reason = (f"model wants to grip {1000 * off_cell:.0f} mm from {target['cell']} "
                                  f"(where the head camera saw the {args.target_color} piece)")
                elif approach_chunks > max_approach:
                    reason = f"model has not started the grip after {max_approach} chunks"
                try:
                    if reason is None and starts_grip:
                        save_chunk(args.log_dir, index, payload["state"], actions, np.zeros(0))
                        print(f"[VLA] chunk {index}: model starts closing at point {k}", flush=True)
                        if k >= 4:      # keep the model's own last approach moves up to the grip
                            pre = segment[:k].copy()
                            pre[:, 6] = 0.080
                            send_model_segment(arm, args, pre, f"{index} approach")
                        _gate(hook, "pre_close")         # last chance to switch brick (teacher: before GRASPING)
                        aligned = vla_grasp(arm, image_client, args)
                        if model_close:
                            hold_pose = np.asarray(aligned, dtype=float)
                            aimed = True
                            continue                 # next look: the model closes and lifts itself
                        aimed = was_closed = True
                        _emit(hook, "grasped", width=float(arm.get_gripper_distance()))
                        # Straight up to the carry floor first (teacher: his code does the lift +
                        # carry), so the held piece never sweeps sideways through the other bricks.
                        here = _pose_now(arm)
                        if here[2] < CARRY_FLOOR_Z_M - 0.003:
                            move_cartesian(arm, args, np.r_[here[:2], CARRY_FLOOR_Z_M, here[3:6]], 0.000, 1.2,
                                           "lift straight up to the carry height")
                        lifted_sent = True
                        _emit(hook, "lifted", width=float(arm.get_gripper_distance()))
                        if args.code_transport:
                            # teacher's runner: after the grip HIS code carries (plan_post_grasp_slot_transport);
                            # the model's next chunk only decides where over the pad to let go
                            try:
                                code_transport(arm, args)
                                transported = True
                            except (RuntimeError, ValueError) as exc:
                                print(f"[TRANSPORT FALLBACK] {exc}; the model carries instead", flush=True)
                        continue
                    if reason is not None:
                        save_chunk(args.log_dir, index, payload["state"], actions, np.zeros(0))
                        _gate(hook, "pre_close")
                        vla_fallback_to_code_aim(arm, image_client, args, target["cell"], reason)
                        aimed = was_closed = lifted_sent = True       # code aim ends lifted
                        _emit(hook, "grasped", width=float(arm.get_gripper_distance()))
                        _emit(hook, "lifted", width=float(arm.get_gripper_distance()))
                        continue
                except _NeedCodeAim as exc:
                    _gate(hook, "pre_close")
                    try:
                        vla_fallback_to_code_aim(arm, image_client, args, target["cell"], str(exc))
                    except (RuntimeError, ValueError) as exc2:
                        print(f"[AIM STOP] {exc2}", flush=True)
                        return _aim_lost(arm, args, exc2)
                    aimed = was_closed = lifted_sent = True
                    _emit(hook, "grasped", width=float(arm.get_gripper_distance()))
                    _emit(hook, "lifted", width=float(arm.get_gripper_distance()))
                    continue
                except (RuntimeError, ValueError) as exc:
                    print(f"[VLA STOP] {exc}", flush=True)
                    return _aim_lost(arm, args, exc)
                if args.teacher_approach:
                    try:
                        t_seg, kind = teacher_approach_segment(arm, image_client, args, target["cell"], actions)
                    except (_Crowded, _Moved):
                        raise                         # finger-path check / moved brick: handled in run_motion
                    except Exception as exc:          # his path is an add-on: never stop on it
                        print(f"[TEACHER APPROACH] skipped ({exc}); model's chunk", flush=True)
                        t_seg, kind = None, "model"
                    if t_seg is not None:
                        segment, conditioned = t_seg, True
                        descended = descended or kind == "descent"
                segment[:, 6] = np.maximum(segment[:, 6], VLA_CLOSE_START_M + 0.005)   # teacher: open during approach
            if hold_pose is not None and not was_closed:
                # --model-close: the model's own chunk, but the hand stays on the centred, turned spot
                # (x, y, wrist angle; never lower than it) until its fingers have closed; then it lifts freely
                # --hold-still: a close anywhere in the model's 50 steps counts (the waiting before it is skipped)
                closed_at = np.flatnonzero((actions if getattr(args, "hold_still", False) else segment)[:, 6] < GRIP_CLOSED_M)
                n_hold = int(closed_at[0]) + 1 if len(closed_at) else len(segment)
                segment[:n_hold, 0:2] = hold_pose[0:2]
                segment[:n_hold, 3:6] = hold_pose[3:6]
                segment[:n_hold, 2] = np.maximum(segment[:n_hold, 2], hold_pose[2] - 0.003)
                if getattr(args, "hold_still", False):
                    if len(closed_at):
                        segment, hold_tail, n_hold = hold_while_closing(actions, hold_pose, args.exec_steps, args.speed)
                        off = 1000 * float(np.linalg.norm(actions[int(closed_at[0]), :2] - hold_pose[:2]))
                        RUN_RESULT["hold_still"] = {"points": n_hold, "model_off_mm": round(off, 1)}
                        print(f"[HOLD STILL] hand kept still for {n_hold} points while the fingers close "
                              f"(the model's plan was {off:.0f} mm away)", flush=True)
                    else:
                        segment[:, 2] = np.minimum(segment[:, 2], hold_pose[2])
                if len(closed_at):
                    print(f"[MODEL CLOSE] chunk {index}: model closes at point {int(closed_at[0])}, "
                          f"then lifts itself", flush=True)
                    RUN_RESULT["close_by"] = "model"
                else:
                    close_wait += 1
                    print(f"[MODEL CLOSE] chunk {index}: model not closing yet ({close_wait}/"
                          f"{MODEL_CLOSE_WAIT_CHUNKS}); hand held on the centred spot", flush=True)
                    if close_wait >= MODEL_CLOSE_WAIT_CHUNKS:
                        print("[MODEL CLOSE] model did not close: code closes", flush=True)
                        RUN_RESULT["close_by"] = "code"
                        move_cartesian(arm, args, hold_pose, 0.000, 1.0, "close")
                        time.sleep(0.5)
                        was_closed = True
                        continue
            if (args.aim and not aimed and not was_closed
                    and (took_off or been_high or index >= AIM_TAKEOVER_BY_CHUNK)):
                # The model has lifted the arm clear of Home; from here the code goes to the piece
                # the head camera found (the model alone cannot tell which colour was asked for).
                print(f"[AIM] chunk {index}: code takes over -> fly to {target['cell']}, "
                      f"aim with the wrist camera, grasp", flush=True)
                save_chunk(args.log_dir, index, payload["state"], actions, np.zeros(0))
                _gate(hook, "pre_close")
                try:
                    aim_and_grasp(arm, image_client, args, cell=target["cell"])
                except (RuntimeError, ValueError) as exc:
                    print(f"[AIM STOP] {exc}", flush=True)
                    return _aim_lost(arm, args, exc)
                aimed = True
                was_closed = lifted_sent = True
                _emit(hook, "grasped", width=float(arm.get_gripper_distance()))
                _emit(hook, "lifted", width=float(arm.get_gripper_distance()))
                if args.code_transport:
                    try:
                        code_transport(arm, args)
                        transported = True
                    except (RuntimeError, ValueError) as exc:
                        print(f"[TRANSPORT FALLBACK] {exc}; the model carries instead", flush=True)
                continue                                       # model sets down (or carries) from here
            if transported and was_closed and not released and ACTIVE_ARM == "left":
                transported = False          # left: the model's own release below (his placement is right-only)
            if transported and was_closed and not released:
                # Set-down with the TEACHER'S placement conditioning (condition_placement_actions,
                # his 'Scheme 3', trim_release_tail=True): the model's chunk is used only to find
                # where/when it lets go; the motion becomes a 6-step bridge + straight ramp to that
                # release pose, then a gradual open. Replaces the model's wiggly path (user 25 Nov:
                # "it jerks when reaching the brown pad").
                transported = False
                if ACTIVE_ARM == "left":
                    # the teacher's placement function has the RIGHT arm's pad area built in
                    # (release only at x >= 0.285, y >= 0.165); the left pad is at y ~ -0.28
                    return finish_with_code_set_down(arm, args)
                try:
                    segment = teacher_placement(arm, actions)
                    teacher_placed = True
                except ValueError as exc:
                    print(f"[PLACE FALLBACK] {exc}; code sets the piece down", flush=True)
                    return finish_with_code_set_down(arm, args)
            elif (args.vla_led and was_closed and not released and not teacher_placed
                  and not model_drop         # 7 Dec: into a box the model lets go itself (this is the cork-pad set-down)
                  and ACTIVE_ARM == "right" and float(np.max(actions[:, 6])) > GRIP_OPEN_M):
                # The model carried the piece and wants to let go somewhere in this chunk: the
                # teacher's _run_placing step (condition_placement_actions): it keeps the model's
                # release spot and time, but goes there in a straight line and opens gradually.
                try:
                    segment = teacher_placement(arm, actions)
                    teacher_placed = True
                    # Same rule as the model's own release: never press below the demos' release
                    # height (median 0.171 m; the 25 Nov run 1 chunk would have opened at 0.163).
                    floor_z = ARM_RELEASE_Z_M - 0.004
                    if float(segment[:, 2].min()) < floor_z:
                        print(f"[PLACE] model's set-down goes to z={segment[:, 2].min():.3f}; "
                              f"kept at {floor_z:.3f} (demos' release height)", flush=True)
                        segment[:, 2] = np.maximum(segment[:, 2], floor_z)
                except ValueError as exc:
                    print(f"[PLACE] teacher's placement not used ({exc}); the model's own release", flush=True)
                    bridge_chunk_start(segment, arm)
            else:
                bridge_chunk_start(segment, arm)
            if was_closed and model_close and not risen:
                # --model-close: the model lifts from grip height itself; the carry floor starts once the
                # hand has reached it (otherwise the floor bends its first lift points up and the jump stops it)
                risen = float(_pose_now(arm)[2]) >= CARRY_FLOOR_Z_M - 0.005
            if was_closed and not released and (not model_close or risen):
                # Carry floor: while holding a piece, no point lower than CARRY_FLOOR_Z_M unless it is
                # over the pad (25 Nov: the model carried at +25 mm and knocked another brick).
                import duplo_aim
                centre = np.asarray(duplo_aim.RELEASE_XY, dtype=float)
                opens = np.flatnonzero(segment[:, 6] > GRIP_OPEN_M)
                if len(opens) and np.linalg.norm(segment[opens[0], :2] - centre) <= 0.050:
                    centre = segment[opens[0], :2].copy()      # the model's own release spot on the pad
                d = np.linalg.norm(segment[:, :2] - centre, axis=1)
                w = np.clip((d - CARRY_FLOOR_NONE_M) / (CARRY_FLOOR_FULL_M - CARRY_FLOOR_NONE_M), 0.0, 1.0)
                floor = duplo_aim.RELEASE_Z_M + w * (CARRY_FLOOR_Z_M - duplo_aim.RELEASE_Z_M)
                low = segment[:, 2] < floor - 1e-4
                if np.any(low):
                    print(f"[CARRY FLOOR] {int(low.sum())} point(s) too low for their distance from the pad "
                          f"(lowest {segment[low, 2].min():.3f} m): raised", flush=True)
                    segment[low, 2] = floor[low]
            if (was_closed and model_drop and model_close and risen and lift_first and not released):
                if not lifted_high:
                    here = _pose_now(arm)
                    if here[2] < LIFT_FIRST_Z_M - 0.003:
                        move_cartesian(arm, args, np.r_[here[:2], LIFT_FIRST_Z_M, here[3:6]], 0.000, 1.0,
                                       "lift first (clear of the box walls)")
                        RUN_RESULT["lift_first_from_z"] = round(float(here[2]), 3)
                    lifted_high = True
                    lifted_xy = np.asarray(here[:2], dtype=float).copy()
                opens = np.flatnonzero(segment[:, 6] > GRIP_OPEN_M)
                if len(opens):
                    d = np.linalg.norm(segment[:, :2] - segment[opens[0], :2], axis=1)
                    w = np.clip((d - LIFT_FIRST_NONE_M) / (LIFT_FIRST_FULL_M - LIFT_FIRST_NONE_M), 0.0, 1.0)
                    w[opens[0]:] = 0.0               # from the let-go on: the model's own heights
                else:
                    w = np.ones(len(segment))
                    travel = float(np.linalg.norm(segment[:, :2] - segment[0, :2], axis=1).max())
                    away = float(np.linalg.norm(segment[-1, :2] - lifted_xy))
                    if travel < LIFT_FIRST_OVER_BOX_M and away > LIFT_FIRST_AWAY_M:
                        w[:] = 0.0
                        print(f"[LIFT FIRST] over its box (chunk moves {1000 * travel:.0f} mm sideways): "
                              f"the model may come down to z={segment[:, 2].min():.3f}", flush=True)
                floor = segment[:, 2] + w * np.maximum(LIFT_FIRST_Z_M - segment[:, 2], 0.0)
                low = segment[:, 2] < floor - 1e-4
                if np.any(low):
                    print(f"[LIFT FIRST] {int(low.sum())} carry point(s) under {LIFT_FIRST_Z_M:.2f} m "
                          f"(lowest {segment[low, 2].min():.3f}): raised", flush=True)
                    segment[:, 2] = floor
            if (getattr(args, "hold_still", False) and model_drop and (was_closed or hold_tail is not None) and not released):
                wrong = np.array([p[6] > DROP_LOOSE_M and not opens_over_container(p) for p in segment])
                if hold_tail is not None:
                    wrong[:] = False                 # the closing chunk itself starts open
                if np.any(wrong) and drop_blocked < DROP_BLOCKED_MAX:
                    drop_blocked += 1
                    print(f"[KEEP CLOSED] the plan opens the fingers at {np.round(segment[int(np.flatnonzero(wrong)[0]), :3], 3).tolist()}, "
                          f"not over the container: kept closed ({drop_blocked}/{DROP_BLOCKED_MAX})", flush=True)
                    segment[wrong, 6] = 0.0
                elif not np.any(wrong):
                    drop_blocked = 0
            release_at = None
            rising = False                       # --rise-after-drop: this chunk ends with the open gripper
            if was_closed and teacher_placed:
                # teacher's placement already ends with his gradual open + short hold: keep it as is
                import duplo_aim
                opening = np.flatnonzero(segment[:, 6] > GRIP_OPEN_M)
                release_at = int(opening[0]) if len(opening) else None
                if release_at is not None and float(segment[release_at, 2]) > duplo_aim.RELEASE_Z_M + RELEASE_TOO_HIGH_M:
                    print(f"[RELEASE] placement would let go at z={segment[release_at, 2]:.3f} m, too high; "
                          f"code sets the piece down", flush=True)
                    return finish_with_code_set_down(arm, args)
            elif was_closed and model_drop:
                # --model-drop: the model lets go where and when it decides (over the box, high up);
                # nothing is held back or lifted by code, the guards below still check every point
                opening = np.flatnonzero(segment[:, 6] > GRIP_OPEN_M)
                if len(opening) and drop_z is None:
                    drop_z = float(segment[int(opening[0]), 2])
                    RUN_RESULT["model_drop_xyz"] = np.round(segment[int(opening[0]), :3], 3).tolist()
                    print(f"[MODEL DROP] model lets go at {RUN_RESULT['model_drop_xyz']}", flush=True)
                if len(opening) and getattr(args, "rise_after_drop", False):
                    # 7 Dec: the rest of this chunk is the model waiting over the box: open, short hold, then the rise
                    k = int(opening[0])
                    segment = np.concatenate([segment[:k + 1], np.repeat(segment[k:k + 1], RELEASE_HOLD_STEPS, axis=0)])
                    segment[k:, 6] = 0.080
                    rising = True
            elif was_closed:
                opening = np.flatnonzero(segment[:, 6] > GRIP_OPEN_M)
                import duplo_aim
                if len(opening) and float(segment[int(opening[0]), 2]) > ARM_RELEASE_Z_M + RELEASE_TOO_HIGH_M:
                    # The model wants to let go while still high above the pad (would drop the piece):
                    # the code sets it down at the demos' release height, opens, and lifts instead.
                    print(f"[RELEASE] model opens at z={segment[int(opening[0]), 2]:.3f} m, too high; "
                          f"code sets the piece down first", flush=True)
                    pos, eul = arm.get_ee_pose_euler()
                    here = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3)]
                    try:
                        move_cartesian(arm, args, np.r_[here[:2], ARM_RELEASE_Z_M, here[3:6]], 0.000, 1.0, "set down")
                        move_cartesian(arm, args, np.r_[here[:2], ARM_RELEASE_Z_M, here[3:6]], 0.080, 0.8, "open")
                        move_cartesian(arm, args, np.r_[here[:2], ARM_RELEASE_Z_M + RELEASE_LIFT_M, here[3:6]],
                                       0.080, 1.2, "lift straight up after release")
                    except (RuntimeError, ValueError) as exc:
                        print(f"[RELEASE STOP] {exc}", flush=True)
                        return 1
                    print("[DONE] released and lifted clear", flush=True)
                    finished_ok = True
                    return 0
                if len(opening):
                    # The model opens the gripper here. Keep its moves up to that point, then
                    # hold still with the gripper open (never lower than the release height);
                    # the code lifts straight up afterwards instead of the model pressing on the pad.
                    release_at = int(opening[0])
                    hold = np.repeat(segment[release_at:release_at + 1], RELEASE_HOLD_STEPS, axis=0)
                    segment = np.concatenate([segment[:release_at + 1], hold], axis=0)
                    segment[release_at:, 6] = 0.080
                    print(f"[RELEASE] model opens the gripper at point {release_at}: "
                          f"open, hold, then lift straight up", flush=True)
            midline_clamp(segment, f"chunk {index}: ")
            pos, _ = arm.get_ee_pose_euler()
            problems = workspace_problems(segment, pos)
            if problems:
                for p in problems:
                    print(f"[WORKSPACE STOP] {p}", flush=True)
                save_chunk(args.log_dir, index, payload["state"], actions, np.zeros(0))
                if aimed and was_closed and not released:
                    return _code_place_lifted(arm, args, hook, lifted_sent)
                return 1
            n_sent = len(segment)                # model points used, before any refine split
            try:
                def plan(seg):
                    return check_right_targets(arm, seg, args.margin, solve_with_retreat, JOINT_LOW, JOINT_UP,
                                               GRIPPER_MAX_M, max_soft_clip_rad=args.max_soft_clip_rad)
                if args.vla_led and args.teacher_approach and index > 0:
                    # teacher's refine (his runner, refine=True, limit 0.07 rad): split any step over
                    # 15 mm or 0.07 rad in two, so no single step jumps
                    segment, waypoints, grippers, ins = refine_joint_steps(segment, plan, limit_rad=0.07)
                    if ins:
                        print(f"[REFINE] chunk {index}: {len(ins)} big step(s) split", flush=True)
                else:
                    waypoints, grippers = plan(segment)
            except ValueError as exc:
                print(f"[GUARD STOP] chunk {index}: {exc}", flush=True)
                save_chunk(args.log_dir, index, payload["state"], actions, np.zeros(0))
                if aimed and was_closed and not released:
                    return _code_place_lifted(arm, args, hook, lifted_sent)
                return 1
            if args.smooth_passes > 0:
                # Teacher's smoothing (his client, --smooth-waypoints, alpha 0.20, 1 pass): evens out
                # the model's small zig-zags; first and last point unchanged. His post-smoothing check
                # re-validates limits; step limit kept at the same 0.25 rad as check_right_targets.
                raw_wp = np.asarray(waypoints, dtype=float)
                waypoints = smooth_joint_waypoints(waypoints, alpha=0.20, passes=args.smooth_passes)
                try:
                    validate_post_smoothing_waypoints(waypoints, raw_waypoints=raw_wp, margin=args.margin,
                                                      max_soft_clip_rad=args.max_soft_clip_rad,
                                                      max_joint_step_rad=0.25)
                except ValueError as exc:
                    print(f"[SMOOTH GUARD STOP] chunk {index}: {exc}", flush=True)
                    if aimed and was_closed and not released:
                        return _code_place_lifted(arm, args, hook, lifted_sent)
                    return 1
            grip_min, grip_max = float(segment[:, 6].min()), float(segment[:, 6].max())
            moved_mm = 1000 * float(np.linalg.norm(segment[-1, :3] - segment[0, :3]))
            print(f"[SEND {index}] {len(waypoints)} pts {chunk_time:.2f}s xyz_end="
                  f"{np.round(segment[-1, :3], 3).tolist()} grip {grip_min:.3f}-{grip_max:.3f} "
                  f"moved {moved_mm:.0f} mm", flush=True)
            seg_time = len(segment) / RATE_HZ / args.speed
            send_chunk(arm, waypoints, grippers, time_sec=seg_time,
                                                         switch_delay_sec=0.05)
            save_chunk(args.log_dir, index, payload["state"], actions, np.asarray(waypoints))
            if args.prefetch and release_at is None and not rising and seg_time > args.prefetch_lead_s + 0.3:
                # Teacher's async prefetch (AsyncPredictClient), observed earlier so the reply is back
                # before this chunk ends: the arm goes straight into the next chunk, no stop.
                t_install = time.monotonic()
                time.sleep(seg_time - args.prefetch_lead_s)
                t_obs = time.monotonic()
                p_payload = observe(arm, image_client, session, seq, args)
                seq += 1
                # the old chunk's own plan after the part sent (only a plain model chunk has one)
                old_tail = (actions[n_sent:].copy()
                            if not teacher_placed and not conditioned and n_sent == args.exec_steps else None)
                if hold_tail is not None:
                    old_tail = hold_tail if len(hold_tail) else None
                pending = (prefetcher.submit(predict, server, p_payload, health), p_payload, t_obs, old_tail)
                rest = seg_time - (time.monotonic() - t_install) - PREFETCH_SEND_EARLY_S
                if rest > 0:
                    time.sleep(rest)
            else:
                time.sleep(seg_time + 0.15)
            if release_at is not None:
                pos, eul = arm.get_ee_pose_euler()
                here = np.r_[np.asarray(pos, dtype=float).reshape(3), np.asarray(eul, dtype=float).reshape(3)]
                lift_z = max(float(here[2]) + RELEASE_LIFT_M, DONE_MIN_Z_M + 0.02)
                try:
                    move_cartesian(arm, args, np.r_[here[:2], lift_z, here[3:6]], 0.080, 1.2,
                                   "lift straight up after release")
                except (RuntimeError, ValueError) as exc:
                    print(f"[RELEASE LIFT STOP] {exc}", flush=True)
                    return 1
                print("[DONE] released and lifted clear", flush=True)
                finished_ok = True
                return 0
            if was_closed and not lifted_sent:
                # dashboard's LIFTING_CHECK: the hand has risen with the gripper still closed
                import duplo_aim
                z_now = float(np.asarray(arm.get_ee_pose_euler()[0]).reshape(3)[2])
                mode = RUN_RESULT.get("aim_grip_mode") or (RUN_RESULT.get("vla_grasp") or {}).get("grip_mode")
                held_max = LIFTED_SHORT_ENDS_MAX_M if mode == "short_ends" and grip_max < GRIP_CLOSED_M else GRIP_CLOSED_M
                if z_now >= duplo_aim.DEMO_GRASP_Z_M + LIFTED_ABOVE_GRASP_M and arm.get_gripper_distance() < held_max:
                    lifted_sent = True
                    if model_close and not grasped_sent:
                        # 4 Dec: the model closed itself, so no code close told the dashboard (its GRASPING
                        # waits for 'grasped'); sent here, just before 'lifted'
                        grasped_sent = True
                        _emit(hook, "grasped", width=float(arm.get_gripper_distance()))
                    _emit(hook, "lifted", width=float(arm.get_gripper_distance()))
            if grip_min < GRIP_CLOSED_M:
                was_closed = True
            if was_closed and grip_max > GRIP_OPEN_M and float(segment[-1, 6]) > GRIP_OPEN_M:
                if not released:
                    print("[RELEASE] gripper opened after a grasp", flush=True)
                released = True
            # Finish as soon as the arm has lifted clear after the release. Waiting for the
            # model to go still is too late: on the robot (24 Nov) it went back toward the
            # grid for a second pick after placing.
            if released and model_drop and getattr(args, "hold_still", False)                     and not opens_over_container(RUN_RESULT.get("model_drop_xyz") or (1.0, 0.0, 1.0)):
                # opened on the grid: not a drop. Up, and the dashboard tries the brick again (its empty-grip retry)
                RUN_RESULT["empty_grip"] = f"let go at {RUN_RESULT['model_drop_xyz']}, not over the container"
                print(f"[EMPTY GRIP] {RUN_RESULT['empty_grip']}: up, then the brick is tried again", flush=True)
                _step_aside(arm, args, "let go on the grid")
                finished_ok = True
                return PICK_EMPTY
            if released and model_drop:
                z_now = float(np.asarray(arm.get_ee_pose_euler()[0]).reshape(3)[2])
                done_z = None if drop_z is None else drop_z + MODEL_DROP_RISE_M
                if done_z is not None and lifted_high:
                    done_z = min(done_z, LIFT_FIRST_DONE_Z_M)
                if done_z is not None and z_now >= done_z:
                    print(f"[DONE] the model let go and rose to z={z_now:.3f}", flush=True)
                    RUN_RESULT["drop_done"] = True
                    finished_ok = True
                    return 0
                if (getattr(args, "rise_after_drop", False) and drop_z is not None
                        and float(arm.get_gripper_distance()) >= 0.055):      # really open (same as the dashboard's check)
                    here = _pose_now(arm)
                    rose = None
                    for pull_m, up_m in rise_after_drop_tries():
                        xy = np.asarray(here[:2], dtype=float)
                        if pull_m > 0.0:          # 9 Dec: towards the arm's own base = back inside its reach
                            xy = xy * max(0.0, 1.0 - pull_m / max(float(np.hypot(*xy)), 1e-6))
                        label = "straight up after the drop" if pull_m == 0.0 else                             f"up {up_m * 100:.0f} cm + {pull_m * 100:.0f} cm back towards the arm after the drop"
                        try:
                            move_cartesian(arm, args, np.r_[xy, max(drop_z, here[2]) + up_m, here[3:6]],
                                           0.080, 0.8, label)
                            rose = label
                            break
                        except (RuntimeError, ValueError) as exc:
                            print(f"[RISE AFTER DROP] {label}: not possible ({exc})", flush=True)
                    if rose:
                        RUN_RESULT["rise_after_drop"] = RUN_RESULT["drop_done"] = True
                        RUN_RESULT["rise_after_drop_how"] = rose
                        print(f"[DONE] the model let go, the code rose ({rose})", flush=True)
                        finished_ok = True
                        return 0
                    print("[RISE AFTER DROP] no way up found; the model leaves by itself", flush=True)
            elif released and float(segment[-1, 2]) >= DONE_MIN_Z_M:
                print("[DONE] released and lifted clear", flush=True)
                finished_ok = True
                return 0
        print(f"[STOP] reached --max-chunks {args.max_chunks}", flush=True)
        return 1
    except _Finished:
        finished_ok = True
        return 0
    except KeyboardInterrupt:
        print("[STOP] Ctrl+C", flush=True)
        return 1
    except _HoldRequested:
        print("[STOP] the dashboard asked to hold", flush=True)
        return 1
    except _Moved:
        _emit(hook, "moved")      # 14 Dec: tells the dashboard map at once (display only; the arm does the same)
        try:
            _step_aside(arm, args, "brick moved")
            finished_ok = True
            return PICK_MOVED
        except (RuntimeError, ValueError) as exc:
            print(f"[MOVED STOP] {exc}", flush=True)
            return 1
    except _EmptyGrip as exc:
        # the arm is already open and lifted (the empty-close moves above)
        print(f"[EMPTY GRIP] {exc}: arm up and open; the dashboard looks again and retries (teacher's "
              f"empty-grasp path)", flush=True)
        RUN_RESULT["empty_grip"] = str(exc)
        finished_ok = True
        return PICK_EMPTY
    except _Crowded:
        try:
            _step_aside(arm, args, "finger path blocked")       # 2 Dec: the head camera must see the neighbour
            finished_ok = True
            return PICK_CROWDED
        except (RuntimeError, ValueError) as exc:
            print(f"[FINGER CHECK STOP] {exc}", flush=True)
            return 1
    except _Preempted:
        # teacher's preempt_to_safe_hover: open gripper, straight up to the hover height, stay up
        print("[SWITCH] the dashboard picked another brick: lifting straight up, gripper open", flush=True)
        try:
            here = _pose_now(arm)
            if here[2] < AIM_HOVER_Z_M - 0.003:
                move_cartesian(arm, args, np.r_[here[:2], AIM_HOVER_Z_M, here[3:6]], 0.080, 1.2,
                               "straight up before switching brick")
            finished_ok = True                     # clean: empty and up, the next pick starts from here
            return PICK_PREEMPTED
        except (RuntimeError, ValueError) as exc:
            print(f"[SWITCH STOP] {exc}", flush=True)
            return 1
    finally:
        prefetcher.shutdown(wait=False, cancel_futures=True)
        if callable(stay_up):
            try:
                stay_up = bool(finished_ok and RUN_RESULT.get("drop_done") and stay_up())
            except Exception as exc:             # never leave the arm out because of this question
                print(f"[SKIP HOME] {type(exc).__name__}: {exc}; going Home", flush=True)
                stay_up = False
        if args.log_dir and RUN_RESULT:
            import json as _json
            Path(args.log_dir).mkdir(parents=True, exist_ok=True)
            (Path(args.log_dir) / "result.json").write_text(_json.dumps(RUN_RESULT, indent=2))
        try:
            if stay_up and finished_ok and robot is not None and \
                    float(getattr(robot, f"{ACTIVE_ARM}_arm").get_gripper_distance()) >= 0.045:
                print("[END] not picked (brick moved); arm stays up, looking again" if RUN_RESULT.get("moved")
                      else "[END] not picked (closed on nothing); arm stays up for the retry" if RUN_RESULT.get("empty_grip")
                      else "[END] placed; arm stays up for the next piece", flush=True)
            else:
                if not finished_ok and not ask_terminal:
                    # from the dashboard: never wait for 'home' in the robot terminal (that blocked the
                    # dashboard's Home button, 26 Nov); the arm stays where it is and the page's Home
                    # button (his RETURN_HOME, empty gripper only) brings both arms back
                    print("[END] stopped: the arm stays where it is. If it holds a brick, take it out; "
                          "then press Home on the dashboard.", flush=True)
                else:
                    safe_finish(robot, finished_ok, args.confirm_exit_home, disconnect=own_robot)
        finally:
            if own_robot and image_client is not None and hasattr(image_client, "close"):
                image_client.close()


def main(argv=None):
    args = parse_args(argv)
    apply_arm_config(args.arm)
    if args.model_drop:
        apply_model_drop_box(args.arm, colours=args.colour_sentence, right_centre=not args.old_right_centre)
    print(f"[ARM] {args.arm}: unfold {np.round(READY_Q, 3).tolist()}, release z {ARM_RELEASE_Z_M}", flush=True)
    server = args.server.rstrip("/")
    health = validate_right7_health(server, args.expected_checkpoint)
    if health.get("task") != args.task:
        print(f"[WARN] --task differs from the server's training task: {health.get('task')!r}", flush=True)
    print(f"[MODEL] {health['checkpoint']} on {health.get('gpu')}", flush=True)
    return run_check(args, server, health) if args.check else run_motion(args, server, health)


if __name__ == "__main__":
    raise SystemExit(main())
