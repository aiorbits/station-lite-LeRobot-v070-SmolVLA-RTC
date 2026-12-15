"""Build the RIGHT-arm colour manifest (4 Dec 2026): tasks 21 yellow -> middle box, 22 teal -> right box,
23 red -> left box, 30 takes each, rows in take order from the "Right Arm Recording Checklist: Yellow, Teal, Red
into Their Boxes" doc. Every row keeps the sentence it was recorded with (task_text) for --own-sentence training.

Checks each take like build_left_colour_manifest.py, for the RIGHT arm: right-arm data, both pictures per frame,
the gripper closes, the hand where it first closes is nearest the row's cell (cells = duplo_aim CELL_GRASP_XY,
the right grid R1-R9), it lets go after the grip, and each colour's drops are near each other (a wrong-box
take shows up). Also prints each colour's drop area (for the right arm's box limits in duplo_client).

Usage:
    python build_right_colour_manifest.py <root> [--out right_colour_manifest.csv] [--only yellow]
      <root> holds 20261204/task_duplo_yellow_middle_right/..., .../task_duplo_teal_rightbox_right/...,
             .../task_duplo_red_leftbox_right/...
"""
import argparse
import ast
import csv
import json
import math
from pathlib import Path

import numpy as np

CAMERAS = ("head_camera", "right_wrist_camera")
CLOSE_BELOW_M = 0.04
OPEN_ABOVE_M = 0.06


def _right_cells():
    """duplo_aim.CELL_GRASP_XY (right grid) read from the source, so the teacher's modules are not needed."""
    tree = ast.parse((Path(__file__).resolve().parent / "duplo_aim.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "CELL_GRASP_XY" for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit("CELL_GRASP_XY not found in duplo_aim.py")


RIGHT_CELLS = _right_cells()


def _rows(piece, angle, grip, cells):
    return [(piece, c, angle, grip) for c in cells]


PLANS = {
    "yellow": {"task_dir": "task_duplo_yellow_middle_right", "box": "middle",
               "rows": _rows("yellow_2x4", "0", "long sides", ("R1", "R5", "R9", "R7"))
               + _rows("yellow_2x4", "45", "long sides", ("R2", "R6", "R4", "R8"))
               + _rows("yellow_2x4", "90", "short ends", ("R3", "R4", "R8", "R5"))
               + _rows("yellow_2x4", "135", "long sides", ("R1", "R5", "R9", "R3"))
               + _rows("yellow_2x2", "straight", "flat side", ("R2", "R4", "R6", "R8", "R5", "R7", "R3"))
               + _rows("yellow_2x2", "diamond", "flat side", ("R1", "R3", "R5", "R7", "R9", "R6", "R2"))},
    "teal": {"task_dir": "task_duplo_teal_rightbox_right", "box": "right",
             "rows": _rows("teal_2x4", "0", "long sides", ("R1", "R5", "R9"))
             + _rows("teal_2x4", "45", "long sides", ("R2", "R6", "R4"))
             + _rows("teal_2x4", "90", "short ends", ("R3", "R4", "R8"))
             + _rows("teal_2x4", "135", "long sides", ("R1", "R5", "R7"))
             + _rows("teal_2x2", "straight", "flat side", ("R2", "R4", "R6", "R8", "R3"))
             + _rows("teal_2x2", "diamond", "flat side", ("R3", "R5", "R9", "R7"))
             + _rows("teal_1x2", "0", "long sides", ("R1", "R6", "R8"))
             + _rows("teal_1x2", "90", "short ends", ("R4", "R8", "R3"))
             + _rows("teal_1x2", "45", "long sides", ("R5", "R7", "R9"))},
    "red": {"task_dir": "task_duplo_red_leftbox_right", "box": "left",
            "rows": _rows("red_2x2", "straight", "flat side", ("R1", "R3", "R5", "R7", "R9", "R2", "R8", "R6"))
            + _rows("red_2x2", "diamond", "flat side", ("R2", "R4", "R6", "R8", "R5", "R1", "R9"))
            + _rows("red_plate", "straight", "flat side", ("R2", "R4", "R6", "R8", "R1", "R9", "R3"))
            + _rows("red_plate", "diamond", "flat side", ("R1", "R3", "R5", "R7", "R9", "R4", "R6", "R8"))},
}
for _p in PLANS.values():
    assert len(_p["rows"]) == 30, len(_p["rows"])
FIELDS = ["episode_id", "relative_path", "split", "active_arm", "task_outcome", "quality_pass",
          "action_schema_version", "nominal_fps", "frame_count", "task_text",
          "checklist_row", "piece", "cell", "direction_deg", "grip", "colour", "box"]


def take_time(folder):
    parts = folder.name.split("_")
    return f"{parts[2]}_{parts[3]}"


def poses(frames):
    return np.array([f["actions"]["right_arm"]["pose"] for f in frames], float)


def first_close(P):
    for i in range(1, len(P)):
        if P[i, 6] < CLOSE_BELOW_M <= P[i - 1, 6]:
            return i
    return None


def nearest_cell(x, y):
    name = min(RIGHT_CELLS, key=lambda c: math.hypot(RIGHT_CELLS[c][0] - x, RIGHT_CELLS[c][1] - y))
    return name, 1000.0 * math.hypot(RIGHT_CELLS[name][0] - x, RIGHT_CELLS[name][1] - y)


def check_colour(root, colour, problems, drop_boxes):
    plan = PLANS[colour]
    takes = sorted((p for p in root.glob(f"*/{plan['task_dir']}/zc0_touch_*") if p.is_dir()), key=take_time)
    print(f"\n== {colour}: {len(takes)} takes (plan {len(plan['rows'])}) -> {plan['box']} box")
    if len(takes) != len(plan["rows"]):
        problems.append(f"{colour}: {len(takes)} takes, the checklist has {len(plan['rows'])}")
    rows, rel, carry = [], [], []
    print(f"{'take':>4} {'cell':>4} {'seen':>4} {'mm':>5} frames  piece / angle")
    for i, (take, (piece, cell, direction, grip)) in enumerate(zip(takes, plan["rows"]), start=1):
        payload = json.loads((take / "data.json").read_text(encoding="utf-8"))
        frames = payload["data"]
        if "right_joint" not in frames[0]["states"] or "right_arm" not in frames[0]["actions"]:
            problems.append(f"{colour} take {i} {take.name}: no right-arm data")
            continue
        missing = [c for fr in frames for c in CAMERAS if not (take / fr["colors"][c]).is_file()]
        if missing:
            problems.append(f"{colour} take {i} {take.name}: {len(missing)} pictures missing")
        if len(frames) < 150:
            problems.append(f"{colour} take {i} {take.name}: only {len(frames)} frames (short take?)")
        P = poses(frames)
        k = first_close(P)
        drop = None
        if k is None:
            problems.append(f"{colour} take {i} {take.name}: gripper never closed (min {P[:, 6].min():.3f})")
            seen, dist = "-", float("nan")
        else:
            seen, dist = nearest_cell(P[k, 0], P[k, 1])
            if seen != cell:
                problems.append(f"{colour} take {i} {take.name}: closed nearest {seen} ({dist:.0f} mm), checklist says {cell}")
            after = np.where(P[k:, 6] > OPEN_ABOVE_M)[0]
            if len(after):
                drop = P[k + after[0], :3]
                rel.append(drop)
                carry.append(P[k:k + after[0] + 1, :3])
            else:
                problems.append(f"{colour} take {i} {take.name}: never let go after the grip")
        print(f"{i:>4} {cell:>4} {seen:>4} {dist:>5.0f} {len(frames):>6}  {piece} {direction}"
              + (f"  drop {np.round(drop, 3).tolist()}" if drop is not None else ""))
        rows.append({"relative_path": take.relative_to(root).as_posix(), "split": "train", "active_arm": "right",
                     "task_outcome": "success", "quality_pass": "true", "action_schema_version": "station_lite_pose14_v1",
                     "nominal_fps": 30, "frame_count": len(frames),
                     "task_text": payload.get("text", {}).get("goal", "").strip(), "checklist_row": i, "piece": piece,
                     "cell": cell, "direction_deg": direction, "grip": grip, "colour": colour, "box": plan["box"]})
    if rel:
        R = np.array(rel)
        med = np.median(R, axis=0)
        far = [k + 1 for k, r in enumerate(rel) if np.linalg.norm(r[:2] - med[:2]) > 0.06]
        print(f"   {colour} drops: median {np.round(med, 3).tolist()}, y {R[:, 1].min():.3f}..{R[:, 1].max():.3f}, "
              f"z {R[:, 2].min():.3f}..{R[:, 2].max():.3f} ({plan['box']} box)"
              + (f"; takes far from the others (> 6 cm): {far}" if far else ""))
        if far:
            problems.append(f"{colour}: takes {far} let go > 6 cm from the other {colour} drops (wrong box?)")
        C = np.vstack(carry)
        drop_boxes.append(C)
    texts = sorted({r["task_text"] for r in rows})
    print(f"   sentence(s): {texts}")
    if len(texts) != 1:
        problems.append(f"{colour}: more than one sentence {texts}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only", choices=sorted(PLANS), default=None, help="check one colour, write nothing")
    args = ap.parse_args()
    problems, drop_boxes = [], []
    colours = [args.only] if args.only else ["yellow", "teal", "red"]
    found = {c: check_colour(args.root, c, problems, drop_boxes) for c in colours}
    if drop_boxes:
        C = np.vstack(drop_boxes)
        print(f"\ncarry + drop area (grip -> let go, all colours): xyz min {np.round(C.min(0), 3).tolist()}, "
              f"max {np.round(C.max(0), 3).tolist()}  (for MODEL_DROP_BOXES['right_colours'])")
    if args.only:
        for p in problems:
            print("PROBLEM:", p)
        print("checked only; nothing written" + ("" if problems else " - all takes complete"))
        return
    out_rows = []
    for c in colours:
        for k, r in enumerate(found[c], start=1):
            out_rows.append({**r, "episode_id": f"rightc_{c}_{k:03d}"})
    out = args.out or args.root / "right_colour_manifest.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nwrote {out}: {len(out_rows)} rows (paths relative to {args.root})")
    print("sentences:", sorted({r["task_text"] for r in out_rows}))
    for p in problems:
        print("PROBLEM:", p)
    if not problems:
        print("all takes complete")


if __name__ == "__main__":
    main()
