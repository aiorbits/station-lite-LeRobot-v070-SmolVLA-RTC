"""14 Dec: does the map stay still if only the part of the table by the arm is frozen during a pick?

Real head-camera recordings of the arms picking (left_colour_demos, right_colour_demos: 640x480, 30 fps, the hand's
xyz at every frame) have one brick each. To get many still bricks around a moving arm, the bricks of a real table
photo (recog_scenes, same camera) are pasted into every frame - only where the recording does not differ from its
own first frame, so the arm still covers them like on the robot. Those pasted bricks never move: every change the
map shows on them is a mistake. The map takes a look every 5 frames (= the robot at ~1/3 of recording speed, which
is about what the model runs at, so the arm stays longer in front of each brick).

Four ways the map can run while a pick runs (the arm is away from Home):
  old   = whole map frozen, only far new bricks added (10 Dec, what runs now)
  zone  = 14 Dec: frozen within 10 cm of the hand + 5 cm of the forearm line, live elsewhere
  hand  = zone without the forearm strip
  live  = never frozen

    python tests/test_zone_map_replay.py [n_recordings_per_arm]      (run from tools; ~1 s per recording)
"""
import collections
import csv
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
ROOT = TOOLS.parent
sys.path.insert(0, "C:/intern/station-lite/src")
sys.path.insert(0, str(TOOLS))
import duplo_bridge  # noqa: E402
import duplo_recognize as rec  # noqa: E402

STEP = 5
HOME = np.array(duplo_bridge.HOME_XYZ_M)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 15


def episodes(arm):
    eps = sorted(glob.glob(str(ROOT / f"{arm}_colour_demos" / "**" / "data.json"), recursive=True))
    return eps[:: max(1, len(eps) // N)][:N]


def scenes():
    return sorted(glob.glob(str(ROOT / "recog_scenes" / "scene_*_head.jpg")))


def brick_mask(img):
    m = np.zeros(img.shape[:2], np.uint8)
    for mk in rec._masks(img).values():
        m |= (mk > 0).astype(np.uint8)
    x0, y0, x1, y1 = rec.TABLE_ROI
    roi = np.zeros_like(m)
    roi[max(0, y0 - 15):y1 + 15, max(0, x0 - 15):x1 + 15] = 1
    return m & roi


class Arm:
    def __init__(self): self.xyz = HOME.copy()
    def get_ee_pose_euler(self): return (list(self.xyz), [0, 0, 0])


def bridge(mode):
    b = duplo_bridge.DuploBridge.__new__(duplo_bridge.DuploBridge)
    b.motion, b.arms, b.sort_boxes, b._boxes = True, {"left": 1, "right": 1}, False, []
    b._robot = type("R", (), {"left_arm": Arm(), "right_arm": Arm()})()
    b._display, b._busy_add, b._map_pending, b._display_seen_once = {}, {}, set(), False
    b._lost = []
    b._save_map_debug = lambda lost, look: b._lost.extend(s for s, _, _ in lost)
    import os
    if os.environ.get("ZONE"):                  # ZONE=hand_cm,arm_cm to try other sizes
        h, a = (float(v) / 100 for v in os.environ["ZONE"].split(","))
        b.MAP_ZONE_HAND_M, b.MAP_ZONE_ARM_M = h, a
    b.MAP_ZONE_ARM_M = 0.0 if mode == "hand" else b.MAP_ZONE_ARM_M
    b.mode = mode
    return b


def step_map(b, look, busy):
    if not busy or b.mode == "live":
        b._update_map(look)
    elif b.mode == "old":
        b._add_unhidden(look)
    else:
        b._update_map_zoned(look)


def shown(b):
    return {s: (d["piece"]["shape"], d["piece"].get("angle_deg")) for s, d in b._display.items()}


def run(data_json, scene_path, active):
    d = json.load(open(data_json))
    frames = d["data"]
    folder = Path(data_json).parent
    f0 = cv2.imread(str(folder / frames[0]["colors"]["head_camera"]))
    S = cv2.imread(scene_path)
    own0 = cv2.dilate(brick_mask(f0), np.ones((25, 25), np.uint8))
    paste = (brick_mask(S) > 0) & (own0 == 0)
    own_spots = {f"{p['colour']}_{p['cell']}" for p in rec.recognize(f0) if p["grid"] != "pad"}
    modes = {m: bridge(m) for m in ("old", "zone", "hand", "live")}
    first = f0.copy()
    first[paste] = S[paste]
    look0 = rec.recognize(first)
    for _ in range(3):                          # the still table, arms at Home: same starting map for every mode
        modes["live"]._update_map(look0)
    truth = shown(modes["live"])
    for b in modes.values():
        b._display = {k: dict(v, hist=list(v.get("hist", []))) for k, v in modes["live"]._display.items()}
        b._display_seen_once = True
    prev = {mname: dict(truth) for mname in modes}
    res = {m: collections.Counter() for m in modes}
    ghosts = {m: set() for m in modes}
    own_gone_at = {m: None for m in modes}
    left_home_at = None
    for i in range(0, len(frames), STEP):
        fr = frames[i]
        img = cv2.imread(str(folder / fr["colors"]["head_camera"]))
        moving = np.abs(img.astype(int) - f0.astype(int)).max(axis=2) > 40
        moving = cv2.dilate(moving.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        comp = img.copy()
        m = paste & ~moving
        comp[m] = S[m]
        look = rec.recognize(comp)
        xyz = {a: np.array(fr["states"][f"{a}_arm"]["qpos"][:3], float) for a in ("left", "right")}
        busy = np.linalg.norm(xyz[active] - HOME) > 0.04
        if busy and left_home_at is None:
            left_home_at = i
        for b in modes.values():
            b._robot.left_arm.xyz, b._robot.right_arm.xyz = xyz["left"], xyz["right"]
            step_map(b, look, busy)
        for mname, b in modes.items():
            now = shown(b)
            for s, v in truth.items():
                if s in own_spots:
                    continue
                if s not in now:
                    if s in prev[mname]:
                        res[mname]["still brick removed"] += 1
                elif s in prev[mname] and now[s] != prev[mname][s]:
                    res[mname]["still brick turned/changed"] += 1
            for s in now:
                if s not in truth:
                    ghosts[mname].add(s)
            if own_gone_at[mname] is None and own_spots and not (own_spots & set(now)):
                own_gone_at[mname] = i
            prev[mname] = now
    if truth is None:
        return None
    still = len([s for s in truth if s not in own_spots])
    for mname in modes:
        real_new = {s for s in ghosts[mname]}
        res[mname]["ghost bricks shown"] += len(real_new)
    return still, res, own_gone_at, len(frames), {m: sorted(ghosts[m]) for m in modes}


def main():
    sc = scenes()
    total = {m: collections.Counter() for m in ("old", "zone", "hand", "live")}
    gone = {m: [] for m in total}
    n_runs = n_still = 0
    examples = collections.defaultdict(list)
    k = 0
    for arm in ("left", "right"):
        for ep in episodes(arm):
            r = run(ep, sc[k % len(sc)], arm)
            k += 1
            if r is None:
                continue
            still, res, own_gone, nfr, gh = r
            n_runs += 1
            n_still += still
            for m in total:
                total[m].update(res[m])
                gone[m].append(own_gone[m] is not None)
                if gh[m] and len(examples[m]) < 4:
                    examples[m].append((Path(ep).parent.name[-26:], Path(sc[(k - 1) % len(sc)]).name, gh[m]))
            print(f"  {arm:5s} {Path(ep).parent.name[-30:]} + {Path(sc[(k - 1) % len(sc)]).name}: "
                  f"{still} still bricks | " + " | ".join(f"{m}: {sum(res[m].values())} wrong" for m in total), flush=True)
    print(f"\n{n_runs} recordings, {n_still} still bricks watched while an arm moved past them (look every {STEP} frames)")
    for m in total:
        t = total[m]
        print(f"  {m:5s} removed {t['still brick removed']:3d} | turned/changed {t['still brick turned/changed']:3d} | "
              f"ghosts {t['ghost bricks shown']:3d} | picked brick off the map by the end: {sum(gone[m])}/{len(gone[m])}")
    for m, ex in examples.items():
        for e in ex:
            print(f"    ghost example ({m}): {e}")


if __name__ == "__main__":
    main()
