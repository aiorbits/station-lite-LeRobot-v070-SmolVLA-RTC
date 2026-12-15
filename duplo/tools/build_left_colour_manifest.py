"""Build the LEFT-arm colour manifest (3 Dec 2026): teal (task 19, right box) and red (task 20, left box), rows in
take order from the "Left Arm Recording: Teal and Red into Their Boxes" doc, plus the 30 yellow slice demos
(task 15, middle box) from yellow_slice_left_manifest.csv. Every row keeps the sentence it was recorded with
(task_text), so a model trained with the colour sentence can be told which brick and which box.

Checks each new take the same way as build_yellow_slice_manifest.py: left-arm data, both pictures per frame, the
gripper closes, the hand where it first closes is nearest the row's cell, and where it lets go (per colour, so a
take dropped into the wrong box shows up).

Usage:
    python build_left_colour_manifest.py <colour_root> <yellow_root> [--out left_colour_manifest.csv] [--only teal]
      <colour_root>  holds 20261203/task_duplo_teal_rightbox_left/... and .../task_duplo_red_leftbox_left/...
      <yellow_root>  holds yellow_slice_left_manifest.csv and its 20261201/... takes
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

import build_yellow_slice_manifest as ysm      # first_close_xy, nearest_cell, LEFT_CELLS, take_time, CAMERAS

PLANS = {
    "teal": {"task_dir": "task_duplo_teal_rightbox_left", "box": "right",
             "rows": [("teal_2x4", c, "0", "long sides") for c in ("L1", "L5", "L9")]
             + [("teal_2x4", c, "45", "long sides") for c in ("L2", "L6", "M2")]
             + [("teal_2x4", c, "90", "short ends") for c in ("L3", "L4", "L8")]
             + [("teal_2x4", c, "135", "long sides") for c in ("L1", "L5", "L7")]
             + [("teal_2x2", c, "straight", "flat side") for c in ("L2", "L4", "L6", "L8", "M1")]
             + [("teal_2x2", c, "diamond", "flat side") for c in ("L3", "L5", "L9", "M3")]
             + [("teal_1x2", c, "0", "long sides") for c in ("L1", "L6", "M2")]
             + [("teal_1x2", c, "90", "short ends") for c in ("L4", "L8", "L3")]
             + [("teal_1x2", c, "45", "long sides") for c in ("L5", "L7", "L9")]},
    "red": {"task_dir": "task_duplo_red_leftbox_left", "box": "left",
            "rows": [("red_2x2", c, "straight", "flat side") for c in ("L1", "L3", "L5", "L7", "L9", "M1", "M3", "L6")]
            + [("red_2x2", c, "diamond", "flat side") for c in ("L2", "L4", "L6", "L8", "M2", "L5", "L1")]
            + [("red_plate", c, "straight", "flat side") for c in ("L2", "L4", "L6", "L8", "M2", "L9", "L3")]
            + [("red_plate", c, "diamond", "flat side") for c in ("L1", "L3", "L5", "L7", "L9", "M1", "M3", "L8")]},
}
for _p in PLANS.values():
    assert len(_p["rows"]) == 30, len(_p["rows"])
FIELDS = ["episode_id", "relative_path", "split", "active_arm", "task_outcome", "quality_pass",
          "action_schema_version", "nominal_fps", "frame_count", "task_text",
          "checklist_row", "piece", "cell", "direction_deg", "grip", "colour", "box"]


def release_xyz(frames):
    P = np.array([f["actions"]["left_arm"]["pose"] for f in frames], float)
    closed = np.where(P[:, 6] < 0.04)[0]
    if not len(closed):
        return None
    after = np.where(P[closed[0]:, 6] > 0.06)[0]
    return P[closed[0] + after[0], :3] if len(after) else None


def check_colour(root, colour, problems):
    plan = PLANS[colour]
    takes = sorted((p for p in root.glob(f"*/{plan['task_dir']}/zc0_touch_*") if p.is_dir()), key=ysm.take_time)
    print(f"\n== {colour}: {len(takes)} takes (plan {len(plan['rows'])}) -> {plan['box']} box")
    if len(takes) != len(plan["rows"]):
        problems.append(f"{colour}: {len(takes)} takes, the checklist has {len(plan['rows'])}")
    rows, rel = [], []
    print(f"{'take':>4} {'cell':>4} {'seen':>4} {'mm':>5} frames  piece / angle")
    for i, (take, (piece, cell, direction, grip)) in enumerate(zip(takes, plan["rows"]), start=1):
        payload = json.loads((take / "data.json").read_text(encoding="utf-8"))
        frames = payload["data"]
        if "left_joint" not in frames[0]["states"] or "left_arm" not in frames[0]["actions"]:
            problems.append(f"{colour} take {i} {take.name}: no left-arm data")
        missing = [c for fr in frames for c in ysm.CAMERAS if not (take / fr["colors"][c]).is_file()]
        if missing:
            problems.append(f"{colour} take {i} {take.name}: {len(missing)} pictures missing")
        if len(frames) < 150:
            problems.append(f"{colour} take {i} {take.name}: only {len(frames)} frames (short take?)")
        x, y, gmin = ysm.first_close_xy(frames)
        if x is None:
            problems.append(f"{colour} take {i} {take.name}: gripper never closed (min {gmin:.3f})")
            seen, dist = "-", float("nan")
        else:
            seen, dist = ysm.nearest_cell(x, y)
            if seen != cell:
                problems.append(f"{colour} take {i} {take.name}: closed nearest {seen} ({dist:.0f} mm), checklist says {cell}")
        r = release_xyz(frames)
        if r is None:
            problems.append(f"{colour} take {i} {take.name}: never let go after the grip")
        else:
            rel.append(r)
        print(f"{i:>4} {cell:>4} {seen:>4} {dist:>5.0f} {len(frames):>6}  {piece} {direction}"
              + (f"  drop {np.round(r, 3).tolist()}" if r is not None else ""))
        rows.append({"relative_path": take.relative_to(root).as_posix(), "split": "train", "active_arm": "left",
                     "task_outcome": "success", "quality_pass": "true", "action_schema_version": "station_lite_pose14_v1",
                     "nominal_fps": 30, "frame_count": len(frames),
                     "task_text": payload.get("text", {}).get("goal", "").strip(), "checklist_row": i, "piece": piece,
                     "cell": cell, "direction_deg": direction, "grip": grip, "colour": colour, "box": plan["box"]})
    if rel:
        med = np.median(np.array(rel), axis=0)
        far = [k + 1 for k, r in enumerate(rel) if np.linalg.norm(r[:2] - med[:2]) > 0.06]
        print(f"   {colour} drops: median {np.round(med, 3).tolist()} ({plan['box']} box)"
              + (f"; takes far from the others (> 6 cm): {far}" if far else ""))
        if far:
            problems.append(f"{colour}: takes {far} let go > 6 cm from the other {colour} drops (wrong box?)")
    texts = sorted({r["task_text"] for r in rows})
    print(f"   sentence(s): {texts}")
    if len(texts) != 1:
        problems.append(f"{colour}: more than one sentence {texts}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("colour_root", type=Path)
    ap.add_argument("yellow_root", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only", choices=sorted(PLANS), default=None, help="check one colour, write nothing")
    args = ap.parse_args()
    problems = []
    colours = [args.only] if args.only else ["teal", "red"]
    new = {c: check_colour(args.colour_root, c, problems) for c in colours}
    if args.only:
        for p in problems:
            print("PROBLEM:", p)
        print("checked only; nothing written" + ("" if problems else " - all takes complete"))
        return
    with (args.yellow_root / "yellow_slice_left_manifest.csv").open(encoding="utf-8") as f:
        yellow = list(csv.DictReader(f))
    out_rows = []
    for k, r in enumerate(yellow, start=1):          # yellow paths are relative to yellow_root: prefix them
        out_rows.append({**{f: r.get(f, "") for f in FIELDS}, "episode_id": f"leftc_yellow_{k:03d}",
                         "relative_path": f"yellow/{r['relative_path']}", "colour": "yellow", "box": "middle"})
    for c in colours:
        for k, r in enumerate(new[c], start=1):
            out_rows.append({**r, "episode_id": f"leftc_{c}_{k:03d}", "relative_path": f"colour/{r['relative_path']}"})
    out = args.out or args.colour_root / "left_colour_manifest.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nwrote {out}: {len(out_rows)} rows; relative paths start with yellow/ or colour/ "
          f"(on the VM: raw/yellow -> the slice takes, raw/colour -> the 3 Dec takes)")
    print("sentences:", sorted({r["task_text"] for r in out_rows}))
    for p in problems:
        print("PROBLEM:", p)
    if not problems:
        print("all takes complete")


if __name__ == "__main__":
    main()
