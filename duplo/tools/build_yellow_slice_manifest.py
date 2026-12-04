"""Build the manifest for the LEFT yellow slice (task 15, recorded 1 Dec 2026).

Rows follow the "Yellow Sorting Slice: Left Arm, Full VLA" doc table in TAKE order
(# = take number): old rows 4 (M1 2x4 0) and 14 (M3 2x4 90) were skipped while
recording and done last as takes 29 and 30.

Checks every take: left-arm data present, both pictures per frame, the left gripper
closes, and the hand position where the gripper first closes is nearest to the row's
cell (cell positions = duplo_aim.LEFT_PROFILE, measured from the old left demos).
A cell mismatch means the take order and the table do not line up.

Usage:
    python build_yellow_slice_manifest.py <raw_root> [--out yellow_slice_left_manifest.csv]

<raw_root> holds <YYYYMMDD>/task_duplo_yellow_middle_left/zc0_touch_<date>_<time>_.../
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path



def _left_cells():
    """LEFT_PROFILE["cell_grasp_xy"] read from duplo_aim.py's source, so the teacher's modules
    (imported by duplo_aim) are not needed on the laptop."""
    import ast
    tree = ast.parse((Path(__file__).resolve().parent / "duplo_aim.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "LEFT_PROFILE" for t in node.targets):
            prof = node.value
            for k, v in zip(prof.keys, prof.values):
                if getattr(k, "value", None) == "cell_grasp_xy":
                    return ast.literal_eval(v)
    raise SystemExit("LEFT_PROFILE cell_grasp_xy not found in duplo_aim.py")


LEFT_CELLS = _left_cells()

TASK_DIR = "task_duplo_yellow_middle_left"
CAMERAS = ("head_camera", "left_wrist_camera")
CLOSE_BELOW_M = 0.04          # gripper command under this = closing (same test as the left manifest)

# (piece, cell, angle, grip) in take order 1-30, from the doc table
PLAN = (
    [("yellow_2x4", c, "0", "long sides") for c in ("L1", "L5", "L9", "L7")]
    + [("yellow_2x4", c, "45", "long sides") for c in ("L2", "L6", "L7", "M2", "L4")]
    + [("yellow_2x4", c, "90", "short ends") for c in ("L3", "L4", "L8", "L5")]
    + [("yellow_2x4", c, "135", "long sides") for c in ("L1", "L5", "L9", "M2", "L3")]
    + [("yellow_2x2", c, "straight", "flat side") for c in ("L2", "L4", "L6", "L8", "M1", "M3")]
    + [("yellow_2x2", c, "diamond", "flat side") for c in ("L1", "L5", "L9", "M2")]
    + [("yellow_2x4", "M1", "0", "long sides"), ("yellow_2x4", "M3", "90", "short ends")]
)
assert len(PLAN) == 30


def take_time(folder):
    parts = folder.name.split("_")
    return f"{parts[2]}_{parts[3]}"


def first_close_xy(frames):
    grip = [float(fr["actions"]["left_arm"]["pose"][6]) for fr in frames]
    for i in range(1, len(grip)):
        if grip[i] < CLOSE_BELOW_M <= grip[i - 1]:
            pose = frames[i]["actions"]["left_arm"]["pose"]
            return float(pose[0]), float(pose[1]), min(grip)
    return None, None, min(grip)


def nearest_cell(x, y):
    cells = LEFT_CELLS
    name = min(cells, key=lambda c: math.hypot(cells[c][0] - x, cells[c][1] - y))
    return name, 1000.0 * math.hypot(cells[name][0] - x, cells[name][1] - y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_root", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.raw_root / "yellow_slice_left_manifest.csv"
    takes = sorted((p for p in args.raw_root.glob(f"*/{TASK_DIR}/zc0_touch_*") if p.is_dir()), key=take_time)
    print(f"found {len(takes)} takes")
    if len(takes) != len(PLAN):
        raise SystemExit(f"expected {len(PLAN)} takes, found {len(takes)}")

    fields = ["episode_id", "relative_path", "split", "active_arm", "task_outcome", "quality_pass",
              "action_schema_version", "nominal_fps", "frame_count", "task_text",
              "checklist_row", "piece", "cell", "direction_deg", "grip"]
    problems, rows = [], []
    print(f"{'take':>4} {'cell':>4} {'seen':>4} {'mm':>5} frames  piece / angle")
    for i, (take, (piece, cell, direction, grip)) in enumerate(zip(takes, PLAN), start=1):
        payload = json.loads((take / "data.json").read_text(encoding="utf-8"))
        frames = payload["data"]
        f0 = frames[0]
        if "left_joint" not in f0["states"] or "left_arm" not in f0["actions"]:
            problems.append(f"take {i} {take.name}: no left-arm data")
        missing = [c for fr in frames for c in CAMERAS if not (take / fr["colors"][c]).is_file()]
        if missing:
            problems.append(f"take {i} {take.name}: {len(missing)} pictures missing")
        if len(frames) < 150:
            problems.append(f"take {i} {take.name}: only {len(frames)} frames (short take?)")
        x, y, gmin = first_close_xy(frames)
        if x is None:
            problems.append(f"take {i} {take.name}: left gripper never closed (min {gmin:.3f})")
            seen, dist = "-", float("nan")
        else:
            seen, dist = nearest_cell(x, y)
            if seen != cell:
                problems.append(f"take {i} {take.name}: closed nearest {seen} ({dist:.0f} mm), table says {cell}")
        print(f"{i:>4} {cell:>4} {seen:>4} {dist:>5.0f} {len(frames):>6}  {piece} {direction}")
        rows.append({
            "episode_id": f"yellow_left_{i:03d}",
            "relative_path": take.relative_to(args.raw_root).as_posix(),
            "split": "train", "active_arm": "left", "task_outcome": "success", "quality_pass": "true",
            "action_schema_version": "station_lite_pose14_v1", "nominal_fps": 30,
            "frame_count": len(frames), "task_text": payload.get("text", {}).get("goal", "").strip(),
            "checklist_row": i, "piece": piece, "cell": cell, "direction_deg": direction, "grip": grip,
        })
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}: {len(rows)} rows (all train)")
    print(f"task texts: {sorted({r['task_text'] for r in rows})}")
    for p in problems:
        print("PROBLEM:", p)
    if not problems:
        print("all takes complete, every grip lands nearest its table cell")


if __name__ == "__main__":
    main()
