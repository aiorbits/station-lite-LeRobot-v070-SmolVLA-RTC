"""Build the DUPLO LEFT-arm manifest (task 13) for convert_left_only_dataset.py.

The takes were recorded in checklist order (DUPLO Left Arm Recording Plan doc, rows 1-64),
no pilots (user, 24 Nov). The extra rows 65-84 (turned pieces) were not recorded.
All 64 go to "train": the left arm is tested on the robot, not on a held-out split
(agreed 23 Nov).

Usage:
    python build_duplo_left_manifest.py <raw_root> [--out duplo_left_manifest.csv]

<raw_root> holds the date folders (C:\\intern\\Lumos Stationlite\\duplo_demos) with
<YYYYMMDD>/task_duplo_pick_place_left/zc0_touch_<date>_<time>_.../ inside.
"""
import argparse
import csv
import json
from pathlib import Path

TASK_DIR = "task_duplo_pick_place_left"
CAMERAS = ("head_camera", "left_wrist_camera")      # the right wrist picture is not used
CELLS = [f"L{i}" for i in range(1, 10)]
ODD = ["L1", "L3", "L5", "L7", "L9"]


def checklist(square_piece):
    """Rows 1-64 of the left recording plan: (piece, cell, direction, grip)."""
    rows = []

    def add(piece, cells, direction):
        grip = {"90": "short ends", "0": "long sides", "45": "long sides"}.get(direction, "any side")
        rows.extend((piece, c, direction, grip) for c in cells)

    for d in ("0", "90"):
        add("yellow_2x4", CELLS, d)            # 1-18
    add("yellow_2x4", ODD, "45")               # 19-23
    for d in ("0", "90"):
        add("teal_1x2", CELLS, d)              # 24-41
    add("teal_1x2", ODD, "45")                 # 42-46
    add("red_plate", CELLS, "-")               # 47-55
    add(square_piece, CELLS, "-")              # 56-64
    assert len(rows) == 64
    return rows


def take_time(folder):
    parts = folder.name.split("_")
    return f"{parts[2]}_{parts[3]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_root", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--square-piece", default="yellow_2x2",
                    help="name for rows 56-64, yellow (user, 24 Nov)")
    args = ap.parse_args()
    out = args.out or args.raw_root / "duplo_left_manifest.csv"
    takes = sorted((p for p in args.raw_root.glob(f"*/{TASK_DIR}/zc0_touch_*") if p.is_dir()), key=take_time)
    plan = checklist(args.square_piece)
    print(f"found {len(takes)} takes")
    if len(takes) != len(plan):
        raise SystemExit(f"expected {len(plan)} takes, found {len(takes)}")

    fields = ["episode_id", "relative_path", "split", "active_arm", "task_outcome", "quality_pass",
              "action_schema_version", "nominal_fps", "frame_count", "task_text",
              "checklist_row", "piece", "cell", "direction_deg", "grip"]
    problems, rows = [], []
    for i, (take, (piece, cell, direction, grip)) in enumerate(zip(takes, plan), start=1):
        payload = json.loads((take / "data.json").read_text(encoding="utf-8"))
        frames = payload["data"]
        f0 = frames[0]
        if "left_joint" not in f0["states"] or "left_arm" not in f0["actions"]:
            problems.append(f"row {i} {take.name}: no left-arm data")
        missing = [c for fr in frames for c in CAMERAS if not (take / fr["colors"][c]).is_file()]
        if missing:
            problems.append(f"row {i} {take.name}: {len(missing)} pictures missing")
        if len(frames) < 150:
            problems.append(f"row {i} {take.name}: only {len(frames)} frames (short take?)")
        grip_cmd = [float(fr["actions"]["left_arm"]["pose"][6]) for fr in frames]
        if min(grip_cmd) > 0.04:
            problems.append(f"row {i} {take.name}: left gripper never closed (wrong arm?)")
        rows.append({
            "episode_id": f"duplo_left_{i:03d}",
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
        print("all takes complete")


if __name__ == "__main__":
    main()
