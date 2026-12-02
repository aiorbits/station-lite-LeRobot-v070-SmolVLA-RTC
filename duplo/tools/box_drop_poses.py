"""Measure the 6 box drop poses (2 arms x 3 boxes) from short teleop takes (2 Dec 2026).

Why takes and not a live pose reader: teleop (`collect`) holds the arms, and only one program may
talk to them, so the hand position is read from the recording afterwards instead.

Each take = one real drop: brick in the gripper, carry over the box, open, back Home. The drop pose
is the commanded hand pose at the frame where the gripper re-opens after having been closed (the
same "release" rule used for the slice demos). Takes are matched to boxes by recording ORDER:

    left arm : left box x3, middle box x3, right box x3
    right arm: left box x3, middle box x3, right box x3

The arm of each take is also checked from the data (the arm whose gripper closed and re-opened).
Output: per take, then the median per (arm, box) - the numbers that go into the sorting code.

Usage:
    python box_drop_poses.py <task folder with the zc0_touch_* takes> [--per-box 3]
"""
import argparse
import json
from pathlib import Path

import numpy as np

CLOSE_BELOW_M = 0.04
OPEN_ABOVE_M = 0.06
ORDER = [(arm, box) for arm in ("left", "right") for box in ("left", "middle", "right")]


def take_time(folder):
    parts = folder.name.split("_")
    return f"{parts[2]}_{parts[3]}"


def release(frames, arm):
    """(pose7 at the re-open, frame index) or None for this arm."""
    P = np.array([f["actions"][f"{arm}_arm"]["pose"] for f in frames], float)
    g = P[:, 6]
    closed = np.where(g < CLOSE_BELOW_M)[0]
    if not len(closed):
        return None
    after = np.where(g[closed[0]:] > OPEN_ABOVE_M)[0]
    if not len(after):
        return None
    i = int(closed[0] + after[0])
    return P[i], i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir", type=Path)
    ap.add_argument("--per-box", type=int, default=3)
    args = ap.parse_args()
    takes = sorted((p for p in args.task_dir.glob("zc0_touch_*") if p.is_dir()), key=take_time)
    plan = [ab for ab in ORDER for _ in range(args.per_box)]
    print(f"found {len(takes)} takes, plan expects {len(plan)}")
    if len(takes) != len(plan):
        raise SystemExit("take count does not match the plan order; tell Claude which takes to drop")
    groups, problems = {}, []
    print(f"{'take':>4} {'arm':>5} {'box':>6}  x      y      z      roll   pitch  yaw    frame")
    for n, (take, (arm, box)) in enumerate(zip(takes, plan), start=1):
        frames = json.loads((take / "data.json").read_text(encoding="utf-8"))["data"]
        rel = {a: release(frames, a) for a in ("left", "right")}
        used = [a for a in rel if rel[a] is not None]
        if used != [arm]:
            problems.append(f"take {n} {take.name}: expected the {arm} arm to close+open, data shows {used or 'none'}")
        if rel[arm] is None:
            continue
        pose, i = rel[arm]
        groups.setdefault((arm, box), []).append(pose[:6])
        print(f"{n:>4} {arm:>5} {box:>6}  " + " ".join(f"{v:6.3f}" for v in pose[:6]) + f"  {i}")
    print("\nmedian drop pose per (arm, box)  [x, y, z, roll, pitch, yaw]  + spread (max distance, mm)")
    for (arm, box) in ORDER:
        rows = np.array(groups.get((arm, box), []))
        if not len(rows):
            print(f"  {arm:>5} {box:>6}: none")
            continue
        med = np.median(rows, axis=0)
        spread = 1000 * max(float(np.linalg.norm(r[:3] - med[:3])) for r in rows)
        print(f"  {arm:>5} {box:>6}: {np.round(med, 3).tolist()}  n={len(rows)} spread {spread:.0f} mm")
    for p in problems:
        print("PROBLEM:", p)


if __name__ == "__main__":
    main()
