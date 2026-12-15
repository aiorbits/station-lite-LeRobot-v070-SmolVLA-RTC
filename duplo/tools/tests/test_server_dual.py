r"""Laptop test (9 Dec): rtc/duplo_server_dual.py (two-arm, 14-number model server) without a GPU or a model.
A fake engine sits behind the real HTTP handler and request checks; check_model_config is fed fake model configs.

    python tests/test_server_dual.py      (run from tools)
"""
import base64, io, json, os, sys, threading, types, urllib.request, urllib.error
from http.server import ThreadingHTTPServer
import numpy as np
from PIL import Image

os.environ["SMOLVLA_SRC"] = r"C:\intern\station-lite\src"
sys.path.insert(0, r"C:\intern\Lego Sorting\rtc")
import duplo_server_dual as dual

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


class FakeEngine:
    checkpoint, device, seed, seed_mode, calm = "fake_ckpt", "cpu", 42, "fixed", True
    processor_identity = {"packages": {"lerobot": "0.7.0"}}
    seen = None

    def predict(self, payload):
        state, images, task, seq = dual.validate_and_decode_payload(payload)
        FakeEngine.seen = (state, sorted(images), {k: v.shape for k, v in images.items()}, task)
        out = np.zeros((50, 14)); out[:, :7] = state[:7].mean(); out[:, 7:] = state[7:].mean()
        return out, 1.0, 42

    def health_extra(self):
        return {"gpu": "none (test)"}


srv = ThreadingHTTPServer(("127.0.0.1", 0), dual.handler_for(FakeEngine(), 0))
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_address[1]}"


def jpg(w=640, h=480):
    b = io.BytesIO(); Image.new("RGB", (w, h), (200, 30, 30)).save(b, "JPEG"); return base64.b64encode(b.getvalue()).decode()


def post(payload):
    req = urllib.request.Request(url + "/predict", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


good = {"schema": dual.SOURCE_SCHEMA, "task": "Carry the red container back onto its marking.", "seq": 0,
        "session_id": "t", "state": list(np.r_[np.full(7, 0.1), np.full(7, 0.5)]),
        "images_jpeg_base64": {k: jpg() for k in dual.CAMERAS}}

h = json.load(urllib.request.urlopen(url + "/health", timeout=5))
check(f"/health: action_dim {h['action_dim']}, state_dim {h['state_dim']}, cameras {len(h['cameras'])}",
      h["action_dim"] == 14 and h["state_dim"] == 14 and len(h["cameras"]) == 3 and h["schema"] == dual.SCHEMA)
code, r = post(good)
a = np.array(r.get("actions", []))
check(f"good request -> {code}, actions {a.shape}, left half from the left state, right half from the right",
      code == 200 and a.shape == (50, 14) and np.allclose(a[:, :7], 0.1) and np.allclose(a[:, 7:], 0.5))
check(f"3 cameras reach the model as camera1-3 ({FakeEngine.seen[1]}), task passed through",
      FakeEngine.seen[1] == ["observation.images.camera1", "observation.images.camera2", "observation.images.camera3"]
      and FakeEngine.seen[3] == good["task"])
code, r = post({**good, "images_jpeg_base64": {k: jpg(1280, 960) for k in dual.CAMERAS}})
check(f"bigger photos are resized to 640x480 -> {code}", code == 200
      and all(s == (480, 640, 3) for s in FakeEngine.seen[2].values()))
for name, bad in [("one-arm state (7)", {**good, "state": [0.1] * 7}),
                  ("left wrist missing", {**good, "images_jpeg_base64": {k: jpg() for k in list(dual.CAMERAS)[::2]}}),
                  ("one-arm schema", {**good, "schema": "station_lite_smolvla_right7_request_v1"}),
                  ("NaN in state", {**good, "state": [0.1] * 13 + [float("nan")]})]:
    try:
        code, r = post(bad)
    except Exception as exc:                        # json.dumps writes NaN; the server must refuse it
        code, r = 0, {"error": str(exc)}
    check(f"{name} -> refused {code}: {r.get('error', '')[:60]}", code == 400)


def cfg(action=14, state=14, cams=("camera1", "camera2", "camera3"), chunk=50):
    feats = {"observation.state": types.SimpleNamespace(shape=(state,))}
    feats.update({f"observation.images.{c}": types.SimpleNamespace(shape=(3, 480, 640)) for c in cams})
    return types.SimpleNamespace(action_feature=types.SimpleNamespace(shape=(action,)), chunk_size=chunk,
                                 input_features=feats)


def refused(c):
    try:
        dual.check_model_config(c)
        return None
    except ValueError as exc:
        return str(exc)


check("two-arm model config accepted", refused(cfg()) is None)
for name, c in [("one-arm model (7 actions)", cfg(action=7, state=7, cams=("camera1", "camera2"))),
                ("14 actions but 2 cameras", cfg(cams=("camera1", "camera2"))),
                ("chunk 100", cfg(chunk=100))]:
    why = refused(c)
    check(f"{name} refused: {why}", why is not None)
srv.shutdown()
print("SERVER DUAL OK" if ok else "SERVER DUAL FAILED")
sys.exit(0 if ok else 1)
