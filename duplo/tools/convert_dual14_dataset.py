#!/usr/bin/env python3
"""Two-arm (14 numbers) LeRobot view of the container recordings, for ONE model that drives both arms (9 Dec).

The brick converters (convert_left_only_dataset.py, the teacher's convert_right_only_dataset.py) keep one arm and
two cameras. This one keeps BOTH arms and all THREE cameras, so it matches rtc/duplo_server_dual.py:
  observation.state (14) = left 6 joints + left gripper, right 6 joints + right gripper (same gripper scale as theirs)
  action (14)            = left pose (x y z rx ry rz) + gripper, right pose + gripper (gripper clipped 0-0.08, as theirs)
  images                 = cam_high, cam_left_wrist, cam_right_wrist (training renames them camera1, camera2, camera3)
  task                   = each take's own sentence (data.json text.goal), so several container jobs share one model

Every take is checked first (also alone, on the laptop, no LeRobot needed: --check-only):
  FAIL = left out: unreadable, too short, a photo missing, both hands never held the container together (> 1 s)
  WARN = kept, look at it: arms not still at the start/end, a hand pressed or pulled hard against the container
         while holding (the command ran > 3 cm ahead of the real wrist), a gripper closed on nothing (dropped?)

    laptop:  python convert_dual14_dataset.py --raw "C:\\intern\\Lego Sorting\\container_demos" --check-only
    VM:      python convert_dual14_dataset.py --raw ~/dual/raw --out ~/smolvla/data/container_dual/train --repo-id local/container_dual
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

CAMERAS = {"observation.images.cam_high": "head_camera",
           "observation.images.cam_left_wrist": "left_wrist_camera",
           "observation.images.cam_right_wrist": "right_wrist_camera"}
STATE_NAMES = ([f"left_joint_{i}" for i in range(1, 7)] + ["left_gripper"]
               + [f"right_joint_{i}" for i in range(1, 7)] + ["right_gripper"])
ACTION_NAMES = [f"{a}_{k}" for a in ("left", "right") for k in ("x", "y", "z", "rx", "ry", "rz", "gripper")]
GRIP_SCALE = 1.5 * (0.046 / 0.117)       # raw gripper reading -> metres (the teacher's converter)
BASE_Y = {"left": 0.3175, "right": -0.3175}  # arm bases in the world (URDF)
TIP_M = 0.173                            # wrist -> fingertips
FPS = 30
MIN_FRAMES = 90                          # 3 s
SHUT_M = 0.02                            # commanded gripper below this = closed
STILL_RAD = 0.03                         # joints move less than this in the first/last second = still
EMPTY_M = 0.003                          # measured gripper narrower than this = closed on nothing
HOLD_MAX_M = 0.030                       # ... and between EMPTY_M and this = a wall between the fingers (held)
STRAIN_WARN_M = 0.030                    # a command this much further from its real wrist while holding than while
                                         # moving freely = the operator pressed / pulled hard against the container


def _rot(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])     # duplo_client._rot / the teacher's _euler_xyz_to_matrix


def vectors(fr) -> tuple[np.ndarray, np.ndarray]:
    st, ac = [], []
    for a in ("left", "right"):
        st += [*map(float, fr["states"][f"{a}_joint"]["qpos"]), float(fr["states"][f"{a}_gripper"][0]) / GRIP_SCALE]
        pose = [float(x) for x in fr["actions"][f"{a}_arm"]["pose"]]
        ac += pose[:6] + [min(0.08, max(0.0, pose[6]))]
    return np.asarray(st, dtype=np.float32), np.asarray(ac, dtype=np.float32)


def find_takes(raw: Path) -> list[Path]:
    return sorted((p.parent for p in raw.rglob("data.json")), key=lambda p: p.name)


def check_take(take: Path) -> dict:
    """OK / WARN / FAIL with reasons (plain words)."""
    out = {"take": take.name, "path": str(take), "status": "OK", "why": [], "frames": 0, "task": ""}

    def bad(level, why):
        out["why"].append(why)
        if level == "FAIL" or out["status"] == "OK":
            out["status"] = level

    try:
        payload = json.loads((take / "data.json").read_text(encoding="utf-8"))
        frames = payload["data"]
    except (OSError, ValueError, KeyError) as exc:
        bad("FAIL", f"data.json unreadable ({exc})")
        return out
    out["frames"] = len(frames)
    out["task"] = payload.get("text", {}).get("goal", "").strip()
    if not out["task"]:
        bad("FAIL", "no task sentence (text.goal)")
    if len(frames) < MIN_FRAMES:
        bad("FAIL", f"only {len(frames)} frames (< {MIN_FRAMES})")
        return out
    try:
        S, A = map(np.array, zip(*(vectors(f) for f in frames)))
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        bad("FAIL", f"arm data missing ({exc})")
        return out
    if not (np.isfinite(S).all() and np.isfinite(A).all()):
        bad("FAIL", "NaN / inf in the arm data")
    missing = [f"{i}:{cam}" for i, f in enumerate(frames) for cam in CAMERAS.values()
               if not (take / f["colors"].get(cam, "__none__")).is_file()]
    if missing:
        bad("FAIL", f"{len(missing)} photos missing (first {missing[0]})")
    # 9 Dec: "holding" = what the grippers MEASURE (a wall between the fingers), not what was commanded: the command
    # says closed well before the fingers reach the wall. The commanded fingertip gap is no use either: while the box
    # is held the operator's VR hands drift 4-9 cm (squeezing / pulling) and the box stops the real arms. What that
    # costs is measured instead: how far each command runs ahead of its real wrist while holding ("strain").
    width = S[:, [6, 13]]
    held = np.all((width > EMPTY_M) & (width < HOLD_MAX_M), axis=1)
    out["held_s"] = round(float(held.sum()) / FPS, 1)
    if held.sum() < FPS:
        bad("FAIL", f"both hands held the container for only {out['held_s']} s (a two-hand carry needs > 1 s)")
    for name, part in (("start", S[:FPS]), ("end", S[-FPS:])):
        moved = float(np.max(np.ptp(part[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]], axis=0)))
        if moved > STILL_RAD:
            bad("WARN", f"arms not still in the {name} second ({moved:.2f} rad)")
    if held.sum() >= FPS:
        strain = {}
        for k, a in ((0, "left"), (7, "right")):
            meas = np.array([f["states"][f"{a}_arm"]["qpos"][:3] for f in frames], dtype=float)
            err = np.linalg.norm(A[:, k:k + 3] - meas, axis=1)
            strain[a] = float(np.percentile(err[held], 90) - np.median(err[~held])) if (~held).any() else 0.0
        out["strain_mm"] = round(1000 * max(strain.values()), 1)
        if max(strain.values()) > STRAIN_WARN_M:
            a = max(strain, key=strain.get)
            bad("WARN", f"{a} hand pressed/pulled {out['strain_mm']:.0f} mm against the container while holding")
    shut = (A[:, [6, 13]] < SHUT_M) & (width < EMPTY_M)
    for a, n in zip(("left", "right"), shut.sum(axis=0)):
        if n > FPS and held.any() and n > 0:
            last_held = np.flatnonzero(held)[-1]
            if shut[: last_held + 1, 0 if a == "left" else 1].sum() > FPS // 2:
                bad("WARN", f"{a} gripper closed on nothing for {n / FPS:.1f} s during the carry (dropped / missed?)")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="folder with the take folders (searched for data.json)")
    ap.add_argument("--out", type=Path, help="new dataset folder (must not exist)")
    ap.add_argument("--repo-id", default="local/container_dual")
    ap.add_argument("--check-only", action="store_true", help="only check the takes (no LeRobot needed)")
    ap.add_argument("--keep-warn", action=argparse.BooleanOptionalAction, default=True,
                    help="convert WARN takes too (default yes; FAIL takes are always left out)")
    ap.add_argument("--report", type=Path, help="write the check results here (JSON)")
    args = ap.parse_args(argv)

    takes = find_takes(args.raw)
    if not takes:
        ap.error(f"no takes (data.json) under {args.raw}")
    checks = [check_take(t) for t in takes]
    for c in checks:
        print(f"{c['status']:4s} {c['take'][10:25]}  {c['frames']:4d} fr  both held {c.get('held_s', 0):4.1f} s  "
              f"strain {c.get('strain_mm', float('nan')):4.0f} mm  | {c['task'][:36]}"
              + ("  <- " + "; ".join(c["why"]) if c["why"] else ""), flush=True)
    keep = [c for c in checks if c["status"] == "OK" or (c["status"] == "WARN" and args.keep_warn)]
    counts = {s: sum(c["status"] == s for c in checks) for s in ("OK", "WARN", "FAIL")}
    sentences = sorted({c["task"] for c in keep})
    print(f"\n{len(checks)} takes: {counts['OK']} OK, {counts['WARN']} WARN, {counts['FAIL']} FAIL -> {len(keep)} kept; "
          f"{len(sentences)} sentence(s): {sentences}", flush=True)
    if args.report:
        args.report.write_text(json.dumps(checks, indent=1))
    if args.check_only:
        return 1 if counts["FAIL"] else 0
    if args.out is None:
        ap.error("--out is needed to convert")
    if args.out.exists():
        ap.error(f"output already exists: {args.out}")
    if not keep:
        ap.error("nothing to convert")

    from PIL import Image
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    features = {"observation.state": {"dtype": "float32", "shape": (14,), "names": STATE_NAMES, "info": None},
                "action": {"dtype": "float32", "shape": (14,), "names": ACTION_NAMES, "info": None}}
    for key in CAMERAS:
        features[key] = {"dtype": "image", "shape": (480, 640, 3), "names": ["height", "width", "channel"], "info": None}
    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=FPS, features=features, root=args.out.resolve(),
                               robot_type="station_lite_dual_arm", use_videos=False, image_writer_threads=8)
    total = 0
    for c in keep:
        take = Path(c["path"])
        frames = json.loads((take / "data.json").read_text(encoding="utf-8"))["data"]
        for fr in frames:
            st, ac = vectors(fr)
            sample = {"observation.state": st, "action": ac, "task": c["task"]}
            for key, cam in CAMERAS.items():
                with Image.open(take / fr["colors"][cam]) as image:
                    if image.size != (640, 480):
                        raise ValueError(f"unexpected photo size {image.size}: {take / fr['colors'][cam]}")
                    sample[key] = np.asarray(image.convert("RGB")).copy()
            ds.add_frame(sample)
        ds.save_episode()
        total += len(frames)
        print(f"{c['take']}: {len(frames)} frames", flush=True)
    ds.finalize()
    provenance = {
        "view_version": "station_lite_duplo_dual14_v1", "repo_id": args.repo_id,
        "episode_ids": [c["take"] for c in keep], "episodes": len(keep), "frames": total,
        "left_out": [{"take": c["take"], "why": c["why"]} for c in checks if c not in keep],
        "warnings": [{"take": c["take"], "why": c["why"]} for c in keep if c["why"]],
        "checks_sha256": hashlib.sha256(json.dumps(checks, sort_keys=True).encode()).hexdigest(),
        "cameras": list(CAMERAS), "task_text": sentences, "state_names": STATE_NAMES, "action_names": ACTION_NAMES,
        "purpose": "Two-arm container view (both arms, 3 cameras); the original recordings stay unchanged.",
    }
    (args.out / "station_lite_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Converted {len(keep)} episodes / {total} frames to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
