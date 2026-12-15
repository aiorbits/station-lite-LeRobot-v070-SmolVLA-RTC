r"""Laptop test (9 Dec): convert_dual14_dataset.py writes 14-number state + action, 3 cameras and each take's sentence.
LeRobot is not on the laptop: a fake LeRobotDataset records what would be written. Uses 2 of the 9 Dec takes.

    python tests/test_convert_dual14.py      (run from tools)
"""
import json, shutil, sys, tempfile, types
from pathlib import Path
import numpy as np
sys.path.insert(0, r"C:\intern\Lego Sorting\tools")
import convert_dual14_dataset as cv

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


class FakeDS:
    made = None

    def __init__(self, **kw):
        self.kw, self.frames, self.episodes, self.root = kw, [], [], Path(kw["root"])
        self.root.mkdir(parents=True)
        FakeDS.made = self

    @classmethod
    def create(cls, **kw):
        return cls(**kw)

    def add_frame(self, f):
        self.frames.append(f)

    def save_episode(self):
        self.episodes.append(len(self.frames))

    def finalize(self):
        pass


for name in ("lerobot", "lerobot.datasets"):
    sys.modules[name] = types.ModuleType(name)
m = types.ModuleType("lerobot.datasets.lerobot_dataset"); m.LeRobotDataset = FakeDS
sys.modules["lerobot.datasets.lerobot_dataset"] = m

src = Path(r"C:\intern\Lego Sorting\container_demos\task_container_to_mark_left")
tmp = Path(tempfile.mkdtemp())
raw = tmp / "raw"
for t in ("zc0_touch_20261209_112150_suzhou2_001", "zc0_touch_20261209_112943_suzhou2_001"):
    shutil.copytree(src / t, raw / t)
# a third take with a photo removed -> FAIL, left out
shutil.copytree(src / "zc0_touch_20261209_113105_suzhou2_001", raw / "zc0_touch_broken")
next((raw / "zc0_touch_broken" / "colors").glob("000100_left_wrist*")).unlink()

r = cv.main(["--raw", str(raw), "--out", str(tmp / "out"), "--repo-id", "local/t"])
ds = FakeDS.made
f0 = ds.frames[0]
frames_expected = sum(len(json.loads((raw / t / "data.json").read_text())["data"])
                      for t in ("zc0_touch_20261209_112150_suzhou2_001", "zc0_touch_20261209_112943_suzhou2_001"))
check(f"converted -> 0, 2 episodes kept, broken take left out ({ds.episodes})", r == 0 and len(ds.episodes) == 2
      and ds.episodes[-1] == frames_expected)
check(f"state and action are 14 numbers ({f0['observation.state'].shape}, {f0['action'].shape})",
      f0["observation.state"].shape == (14,) and f0["action"].shape == (14,))
check(f"3 cameras, 480x640 ({sorted(k for k in f0 if 'images' in k)})",
      all(f0[k].shape == (480, 640, 3) for k in cv.CAMERAS) and len([k for k in f0 if "images" in k]) == 3)
check(f"task = the take's own sentence ('{f0['task']}')", f0["task"] == "Put the container back on the mark.")
fr = json.loads((raw / "zc0_touch_20261209_112150_suzhou2_001" / "data.json").read_text())["data"][0]
check("left half = left arm, right half = right arm (first frame)",
      np.allclose(f0["observation.state"][:6], fr["states"]["left_joint"]["qpos"], atol=1e-6)
      and np.allclose(f0["observation.state"][7:13], fr["states"]["right_joint"]["qpos"], atol=1e-6)
      and np.allclose(f0["action"][:6], fr["actions"]["left_arm"]["pose"][:6], atol=1e-6)
      and np.allclose(f0["action"][7:13], fr["actions"]["right_arm"]["pose"][:6], atol=1e-6))
check("gripper state uses the teacher's scale (open ~69 mm)", 0.06 < f0["observation.state"][6] < 0.075)
check(f"features: 14 / 14 / 3 images, robot {ds.kw['robot_type']}",
      ds.kw["features"]["observation.state"]["shape"] == (14,) and ds.kw["features"]["action"]["shape"] == (14,)
      and sum("images" in k for k in ds.kw["features"]) == 3)
prov = json.loads((tmp / "out" / "station_lite_provenance.json").read_text())
check(f"provenance: {prov['episodes']} episodes, left out {[x['take'] for x in prov['left_out']]}",
      prov["episodes"] == 2 and prov["left_out"][0]["take"] == "zc0_touch_broken"
      and "photos missing" in prov["left_out"][0]["why"][0])
shutil.rmtree(tmp, ignore_errors=True)
print("CONVERT DUAL14 OK" if ok else "CONVERT DUAL14 FAILED")
sys.exit(0 if ok else 1)
