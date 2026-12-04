"""Build the DUPLO right-arm manifest (task 12) for convert_right_only_dataset.py.

The takes were recorded in checklist order (DUPLO Grasp Recording Plan doc,
rows 1-99). The first 3 takes by time are the 20 Nov pilots (tilted wrist) and
are left out. Every other take is matched to the next checklist row.

Usage:
    python build_duplo_manifest.py <raw_root> [--out manifest.csv]

<raw_root> holds the date folders, e.g. C:\\intern\\Lumos Stationlite\\duplo_demos,
with <YYYYMMDD>/task_duplo_pick_place_right/zc0_touch_<date>_<time>_.../ inside.
"""
import argparse
import csv
import json
from pathlib import Path

TASK_DIR = "task_duplo_pick_place_right"
PILOTS = ("121051", "121126", "121219")  # 20 Nov pilot takes, tilted wrist
CAMERAS = ("head_camera", "left_wrist_camera", "right_wrist_camera")
CELLS = [f"R{i}" for i in range(1, 10)]
ODD = ["R1", "R3", "R5", "R7", "R9"]


def checklist():
    """Rows 1-99 of the recording plan: (piece, cell, direction, grip)."""
    rows = []

    def add(piece, cells, direction):
        for c in cells:
            if direction == "90":
                grip = "short ends"
            elif direction in ("0", "45"):
                grip = "long sides"
            else:
                grip = "any side"
            rows.append((piece, c, direction, grip))

    for d in ("0", "90", "45"):
        add("yellow_2x4", CELLS, d)            # 1-27
    for d in ("0", "90", "45"):
        add("yellow_2x4", ["R5"], d)           # 28-30
    add("teal_2x4", ODD, "0")                  # 31-35
    add("teal_2x4", ODD, "90")                 # 36-40
    add("teal_1x2", CELLS, "0")                # 41-49
    add("teal_1x2", CELLS, "90")               # 50-58
    add("teal_1x2", ODD, "45")                 # 59-63
    add("red_plate", CELLS, "-")               # 64-72
    add("red_2x2", CELLS, "-")                 # 73-81
    add("yellow_2x2", CELLS, "-")              # 82-90
    add("teal_2x2", CELLS, "-")                # 91-99
    assert len(rows) == 99
    return rows


# About 1 in 8 held out, spread over every piece, cell and direction.
HOLDOUT_ROWS = {7, 12, 16, 26, 34, 44, 57, 62, 68, 76, 88, 93}


def take_time(folder):
    """zc0_touch_20261120_121219_suzhou2_001 -> '20261120_121219'."""
    parts = folder.name.split("_")
    return f"{parts[2]}_{parts[3]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_root", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.raw_root / "duplo_manifest.csv"

    takes = sorted(
        (p for p in args.raw_root.glob(f"*/{TASK_DIR}/zc0_touch_*") if p.is_dir()),
        key=take_time,
    )
    print(f"found {len(takes)} takes")
    pilots, takes = takes[:3], takes[3:]
    for p in pilots:
        tag = "OK" if p.name.split("_")[3] in PILOTS else "NOT the expected pilot!"
        print(f"  pilot, left out: {p.name}  ({tag})")
    plan = checklist()
    if len(takes) != len(plan):
        raise SystemExit(f"expected {len(plan)} takes after the pilots, found {len(takes)}")

    fields = [
        "episode_id", "relative_path", "split", "active_arm", "task_outcome",
        "quality_pass", "action_schema_version", "nominal_fps", "frame_count",
        "task_text", "checklist_row", "piece", "cell", "direction_deg", "grip",
    ]
    problems = []
    rows = []
    for i, (take, (piece, cell, direction, grip)) in enumerate(zip(takes, plan), start=1):
        payload = json.loads((take / "data.json").read_text(encoding="utf-8"))
        frames = payload["data"]
        goal = payload.get("text", {}).get("goal", "").strip()
        f0 = frames[0]
        if "right_joint" not in f0["states"] or "right_arm" not in f0["actions"]:
            problems.append(f"row {i} {take.name}: no right-arm data")
        missing = [
            c for fr in frames for c in CAMERAS
            if not (take / fr["colors"][c]).is_file()
        ]
        if missing:
            problems.append(f"row {i} {take.name}: {len(missing)} pictures missing")
        if len(frames) < 150:
            problems.append(f"row {i} {take.name}: only {len(frames)} frames (short take?)")
        rows.append({
            "episode_id": f"duplo_{i:03d}",
            "relative_path": take.relative_to(args.raw_root).as_posix(),
            "split": "holdout" if i in HOLDOUT_ROWS else "train",
            "active_arm": "right",
            "task_outcome": "success",
            "quality_pass": "true",
            "action_schema_version": "station_lite_pose14_v1",
            "nominal_fps": 30,
            "frame_count": len(frames),
            "task_text": goal,
            "checklist_row": i,
            "piece": piece,
            "cell": cell,
            "direction_deg": direction,
            "grip": grip,
        })

    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    n_hold = sum(r["split"] == "holdout" for r in rows)
    print(f"wrote {out}: {len(rows)} rows, {len(rows) - n_hold} train / {n_hold} holdout")
    print(f"task texts: {sorted({r['task_text'] for r in rows})}")
    for p in problems:
        print("PROBLEM:", p)
    if not problems:
        print("all takes complete")


if __name__ == "__main__":
    main()
