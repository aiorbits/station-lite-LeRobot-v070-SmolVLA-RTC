r"""Laptop test (9 Dec): train_dual_duplo.py builds a 14-number, 3-camera training command that matches the two-arm
server (rtc/duplo_server_dual.py), and refuses a one-arm dataset or a wrong episode count. Dry runs only.

    python tests/test_train_dual.py      (run from tools)
"""
import contextlib, io, json, os, sys, tempfile
from pathlib import Path

tmp = Path(tempfile.mkdtemp())
os.environ["SMOLVLA_DATASET_ROOT"] = str(tmp / "ds")
os.environ["SMOLVLA_PROJECT_ROOT"] = str(tmp)
os.environ["SMOLVLA_SRC"] = r"C:\intern\station-lite\src"
sys.path.insert(0, r"C:\intern\Lego Sorting\tools")
sys.path.insert(0, r"C:\intern\Lego Sorting\rtc")
import train_dual_duplo as tr
import duplo_server_dual as server

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


def dataset(state=14, action=14, eps=17, cams=("cam_high", "cam_left_wrist", "cam_right_wrist"),
            view="station_lite_duplo_dual14_v1"):
    (tmp / "ds" / "meta").mkdir(parents=True, exist_ok=True)
    feats = {"observation.state": {"shape": [state]}, "action": {"shape": [action]}}
    feats.update({f"observation.images.{c}": {"shape": [480, 640, 3]} for c in cams})
    (tmp / "ds" / "meta" / "info.json").write_text(json.dumps({"total_episodes": eps, "features": feats}))
    (tmp / "ds" / "station_lite_provenance.json").write_text(json.dumps({"view_version": view}))


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = tr.main(list(argv))
    except SystemExit as exc:
        code = exc.code
    return code, out.getvalue(), err.getvalue()


dataset()
code, out, _ = run("--episodes", "17", "--steps", "20000", "--batch-size", "8", "--save-freq", "5000",
                   "--output-dir", str(tmp / "o"), "--dry-run")
cmd = json.loads(out)["command"] if code == 0 else []
arg = {c.split("=", 1)[0]: c.split("=", 1)[1] for c in cmd if "=" in c}
inp = json.loads(arg.get("--policy.input_features", "{}"))
ren = json.loads(arg.get("--rename_map", "{}"))
check(f"dry run -> {code}, state 14, action 14", code == 0 and inp["observation.state"]["shape"] == [14]
      and json.loads(arg["--policy.output_features"])["action"]["shape"] == [14])
check(f"cameras = what the two-arm server sends the model ({sorted(ren.values())})",
      sorted(ren.values()) == sorted(server.CAMERAS.values()) and all(ren[k] == server.CAMERAS[k] for k in ren)
      and all(v in inp for v in server.CAMERAS.values()))
check("starts from the plain SmolVLA base, saves every 5000, 20000 steps",
      arg["--policy.path"].endswith("smolvla_base") and arg["--save_freq"] == "5000" and arg["--steps"] == "20000")
for name, kw, eps in [("one-arm dataset (7)", dict(state=7, action=7, cams=("cam_high", "cam_left_wrist")), "17"),
                      ("wrong episode count", {}, "20"),
                      ("2 cameras", dict(cams=("cam_high", "cam_left_wrist")), "17"),
                      ("not from the two-arm converter", dict(view="station_lite_duplo_left7_v1"), "17")]:
    dataset(**kw)
    code, _, err = run("--episodes", eps, "--dry-run")
    check(f"{name} refused: {err.strip().splitlines()[-1][:110] if err.strip() else '?'}", code not in (0, None))
print("TRAIN DUAL OK" if ok else "TRAIN DUAL FAILED")
sys.exit(0 if ok else 1)
