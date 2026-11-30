"""Score duplo_recognize on the labelled data: 163 recordings (first frame) + the test photos.

    python test_recognize.py            (run from C:\\intern\\Lego Sorting\\tools)
Writes recog_scenes\\recog_results.csv with every expected vs found piece.
"""
import csv
import collections
import sys
from pathlib import Path

sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import duplo_recognize as R

ROOT = Path(r"C:\intern\Lumos Stationlite\duplo_demos")
SCENES = Path(r"C:\intern\Lego Sorting\recog_scenes")
COL = {"yellow": "yellow", "teal": "teal", "red": "red"}
RIGHT_REC_ANGLE = {"0": 0, "90": 90, "45": 135, "-": 0}   # right recordings call +45 "45"
LEFT_REC_ANGLE = {"0": 0, "90": 90, "45": 45, "-": 0}


def expected_from_label(piece, angle, rec_map=None):
    colour, shape = piece.split("_", 1)
    a = (rec_map or {"0": 0, "90": 90, "45": 45, "135": 135, "-": 0}).get(angle, int(angle) if angle.isdigit() else 0)
    if shape in ("2x2", "plate") and a == 135:
        a = 45
    return COL[colour], shape, a


def match(expected, found):
    """expected: list of (cell, colour, shape, angle, pose). Greedy match by cell+colour."""
    out, used = [], set()
    for cell, colour, shape, angle, pose in expected:
        cands = [i for i, f in enumerate(found) if i not in used and f["cell"] == cell and f["colour"] == colour]
        if not cands:
            out.append((cell, colour, shape, angle, pose, None))
            continue
        i = cands[0]
        used.add(i)
        out.append((cell, colour, shape, angle, pose, found[i]))
    extra = [f for i, f in enumerate(found) if i not in used]
    return out, extra


def main():
    rows = []
    false_alarms = []
    for man, rec_map in (("duplo_manifest.csv", RIGHT_REC_ANGLE), ("duplo_left_manifest.csv", LEFT_REC_ANGLE)):
        for r in csv.DictReader(open(ROOT / man, encoding="utf-8-sig")):
            img = ROOT / r["relative_path"] / "colors" / "000000_head_camera.jpg"
            exp = [(r["cell"], *expected_from_label(r["piece"], r["direction_deg"], rec_map), "upright")]
            m, extra = match(exp, R.recognize(str(img)))
            rows += [("recording", r["checklist_row"], *e, extra) for e in m]
            false_alarms.extend(("recording", r["checklist_row"], f) for f in extra)
    plan = collections.defaultdict(list)
    for p in csv.DictReader(open(SCENES / "recog_plan.csv", encoding="utf-8")):
        plan[p["scene"]].append(p)
    for sc, items in sorted(plan.items(), key=lambda kv: int(kv[0])):
        img = SCENES / f"scene_{int(sc):02d}_head.jpg"
        exp = [(p["cell"], *expected_from_label(p["piece"], p["angle_deg"]), p["pose"]) for p in items]
        m, extra = match(exp, R.recognize(str(img)))
        rows += [("photo", sc, *e, extra) for e in m]
        false_alarms.extend(("photo", sc, f) for f in extra)

    stats = collections.defaultdict(lambda: collections.Counter())
    with open(SCENES / "recog_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "id", "cell", "colour", "shape", "angle", "pose", "found_shape", "found_angle",
                    "found_note", "result"])
        for src, sid, cell, colour, shape, angle, pose, got, extra in rows:
            if pose != "upright":
                res = "lying (not judged)"
            elif got is None:
                res = "MISSED"
            elif got["shape"] != shape:
                res = "WRONG SHAPE" if got["confidence"] != "check" else "red guess wrong (wrist checks)"
            elif got["angle_deg"] != angle and cell != "PAD":
                res = "WRONG ANGLE"
            else:
                res = "ok"
            grp = "red plate/2x2" if colour == "red" else f"{colour} {shape}"
            if pose == "upright":
                stats[(src, grp)][res] += 1
            w.writerow([src, sid, cell, colour, shape, angle, pose, got and got["shape"], got and got["angle_deg"],
                        got and got["note"], res])
    for src in ("recording", "photo"):
        print(f"== {src}s")
        tot = collections.Counter()
        for (s, grp), c in sorted(stats.items()):
            if s != src:
                continue
            tot.update(c)
            n = sum(c.values())
            print(f"  {grp:14s} {c['ok']:3d}/{n:<3d} ok   " + ", ".join(f"{k} {v}" for k, v in c.items() if k != "ok"))
        n = sum(tot.values())
        print(f"  {'ALL':14s} {tot['ok']:3d}/{n:<3d} ok   " + ", ".join(f"{k} {v}" for k, v in tot.items() if k != "ok"))
        fa = [x for x in false_alarms if x[0] == src]
        print(f"  false alarms (found but not there): {len(fa)}")
        for _, sid, f in fa:
            print(f"     {src} {sid}: {f['cell']} {f['colour']} {f['shape']} {f['px']} px {f['note']}")


if __name__ == "__main__":
    main()
