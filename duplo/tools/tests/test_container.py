"""The container check (duplo_container.py) on every head photo we have. Offline, no robot.
    python tests/test_container.py        (run from tools)"""
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import duplo_container as dcn  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("  ok   " if cond else "  FAIL ") + name)


firsts = []
for take in sorted(glob.glob(str(ROOT / "*_colour_demos/*/*/zc0*"))):
    firsts.append(sorted(glob.glob(take + "/colors/*head*"))[0])
states = [dcn.judge([dcn.outline(cv2.imread(f))])["state"] for f in firsts]
check(f"on its mark: {states.count('in_place')}/{len(firsts)} recordings", len(firsts) and states.count("in_place") == len(firsts))
scenes = {Path(f).stem[6:8]: cv2.imread(f) for f in sorted(glob.glob(str(ROOT / "recog_scenes/scene_*_head.jpg")))}
away = [k for k in scenes if int(k) >= 41]
none = [k for k in scenes if int(k) < 41]
check(f"none on the table: {len(none)} photos", none and all(dcn.judge([dcn.outline(scenes[k])])["state"] == "missing" for k in none))
check(f"at the left end of the table: {len(away)} photos", away and all(dcn.judge([dcn.outline(scenes[k])])["state"] == "off" for k in away))
check("cork-pad mode allowed in all of those", all(not dcn.in_work_area([dcn.outline(v)]) for v in scenes.values()))
check("cork-pad mode refused with the container on the mark", all(dcn.in_work_area([dcn.outline(cv2.imread(f))]) for f in firsts[::10]))
# made-up shifts: cut the container out of a real photo, move it over a photo without one
src, table = cv2.imread(firsts[0]), scenes["01"]
hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
m = np.zeros(src.shape[:2], np.uint8)
m[130:202, 255:392] = 255
for dx, dy, deg, want in ((0, 0, 0, "in_place"), (3, 0, 0, "in_place"), (10, 0, 0, "off"), (-25, 6, 0, "off"), (0, 8, 0, "off"), (0, 0, 10, "off"), (-60, 40, -30, "off")):
    M = cv2.getRotationMatrix2D((dcn.HOME_U, dcn.HOME_V), -deg, 1.0)
    M[:, 2] += (dx, dy)
    size = (src.shape[1], src.shape[0])
    moved, mm = cv2.warpAffine(src, M, size), cv2.warpAffine(m, M, size)
    img = np.where(mm[..., None] > 127, moved, table)
    r = dcn.judge([dcn.outline(img)] * 3)
    check(f"moved {3 * dx} mm, {3 * dy} mm, turned {deg}: {r['state']} ({r['text']} measured {r.get('dx_mm')}, {r.get('dy_mm')}, {r.get('turn_deg')})", r["state"] == want)
print("CONTAINER OK" if ok else "CONTAINER FAILED")
sys.exit(0 if ok else 1)
