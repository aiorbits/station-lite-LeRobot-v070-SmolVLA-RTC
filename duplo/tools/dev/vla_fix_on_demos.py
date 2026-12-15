"""On all 99 right demos: at the frame the operator starts closing, what would plan_vla_grip_fix do?
Good demos should mostly come out 'as the model'."""
import csv, json, sys, collections
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, r"C:\intern\station-lite\src"); sys.path.insert(0, r"C:\intern\Lego Sorting\tools")
import duplo_aim, duplo_client as dc
ROOT = Path(r"C:\intern\Lumos Stationlite\duplo_demos")
cmap = {"yellow": "yellow", "teal": "blue", "red": "red"}
rows = [r for r in csv.DictReader(open(ROOT / "duplo_manifest.csv", encoding="utf-8-sig")) if r["split"] == "train"]
res = []
for r in rows:
    ep = ROOT / r["relative_path"]; d = json.load(open(ep / "data.json"))["data"]
    A = np.array([f["actions"]["right_arm"]["pose"] for f in d])
    k = int(np.where(A[:, 6] < dc.VLA_CLOSE_START_M)[0][0])      # same trigger as the client
    pose = A[k, :6].copy()
    img = cv2.imread(str(ep / d[k]["colors"]["right_wrist_camera"]))
    obb = duplo_aim.detect_piece(img, cmap[r["piece"].split("_")[0]])
    key = (r["piece"].split("_", 1)[1], r["direction_deg"])
    if obb is None:
        res.append((key, "no piece", None, None)); continue
    try:
        f = dc.plan_vla_grip_fix(pose, obb, 0.180, 2.0)
        res.append((key, f["how"] + (" +turn" if f["turn_fixed"] else ""), f["shift_m"] * 1000, f["turn_deg"]))
    except dc._NeedCodeAim as e:
        res.append((key, "CODE AIM: " + str(e)[:40], None, None))
print("overall:", collections.Counter(x[1].split(":")[0] for x in res))
sh = np.array([x[2] for x in res if x[2] is not None]); tu = np.array([abs(x[3]) for x in res if x[3] is not None])
print(f"offset mm: median {np.median(sh):.1f}  90% {np.percentile(sh, 90):.1f}  max {sh.max():.1f}")
print(f"turn off deg: median {np.median(tu):.1f}  90% {np.percentile(tu, 90):.1f}  max {tu.max():.1f}")
g = collections.defaultdict(list)
for x in res: g[x[0]].append(x)
for k, v in sorted(g.items()):
    s = [x[2] for x in v if x[2] is not None]
    print(k, len(v), dict(collections.Counter(x[1] for x in v)), "offset med", round(float(np.median(s)), 1) if s else "-")
