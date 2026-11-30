"""Offline test of duplo_panel.py (mock = our recognition, no motion) through the TEACHER's own
dashboard HTTP API, the same calls his web page makes: start session, claim, start a
"clear the table" batch, heartbeat, poll the snapshot until the batch ends.

    python tests\\test_duplo_panel.py 28          (scene number from recog_scenes; run from tools\\)

The fake camera shows that scene's head photo every time; the mock bridge hides each piece it
has "picked", so the loop should walk through every piece on the table, one colour at a time.
"""
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, str(TOOLS))
SCENES = Path(r"C:\intern\Lego Sorting\recog_scenes")
scene = int(sys.argv[1]) if len(sys.argv) > 1 else 28
PHOTO = cv2.imread(str(SCENES / f"scene_{scene:02d}_head.jpg"))
assert PHOTO is not None, "scene photo missing"


class FakeImages:
    def __init__(self, **kw): pass
    def start_subscriptions(self): pass
    def get_head_frame(self): return PHOTO.copy(), 0
    def get_right_wrist_frame(self): return None, 0
    def get_left_wrist_frame(self): return None, 0
    def close(self): pass


import duplo_panel  # noqa: E402

PORT = 8196
t = threading.Thread(target=duplo_panel.main, kwargs={"argv": ["--mode", "mock", "--port", str(PORT),
                     "--run-dir", str(Path.home() / "AppData/Local/Temp/duplo_panel_test")],
                     "image_client_cls": FakeImages}, daemon=True)
t.start()
time.sleep(1.5)


def api(path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"},
                                 method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


cid = "test_client"
api("/api/session/start", {"client_id": cid, "scene_id": "scene_clear_table"})
snap = api(f"/api/snapshot?client_id={cid}")
epoch = snap.get("lease_epoch")
rec = api("/api/command", {"client_id": cid, "command_type": "START_BATCH", "raw_text": "Clear the table: continuously pick up any wooden blocks (red, yellow, or blue) from the white grid and place them on the brown target area until the white grid is empty.",
                           "scene_id": "scene_clear_table", "lease_epoch": epoch})
print("START_BATCH:", rec.get("status"), rec.get("reason"))
seen = set()
for _ in range(200):
    api("/api/heartbeat", {"client_id": cid, "lease_epoch": epoch})
    snap = api(f"/api/snapshot?client_id={cid}")
    for o in snap.get("objects") or []:
        key = (o["object_id"], o["status"])
        if key not in seen:
            seen.add(key)
            print(f"  {o['object_id']:<22} {o['color']:<7} cell {o.get('grid_cell')}: {o['status']} {o.get('rejection_reason') or ''}")
    if snap.get("session_state") in ("READY", "PAUSED", "FAULTED", "CLOSED") and snap.get("batch_id") and \
            snap.get("metrics", {}).get("batch_end_mono") is not None or \
            (snap.get("session_state") != "RUNNING" and len(seen) > 0 and _ > 5):
        break
    time.sleep(0.3)
print("end state:", snap.get("session_state"), "| reason:", (snap.get("last_batch_end_reason") or snap.get("batch_end_reason")))
placed = sorted({oid for oid, st in seen if st == "PLACED_CONFIRMED"})
print(f"placed {len(placed)}:", placed)
api("/api/command", {"client_id": cid, "command_type": "CLOSE_SESSION", "lease_epoch": epoch})
time.sleep(1.0)
