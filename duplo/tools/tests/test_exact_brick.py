"""Exact-brick queue test (mock, his real session): scene 28 has two reds, red plate R3 and red 2x2 R7.
Asking for red_2x2_R7 (not the first red in grid order) must make it the red that gets picked first.

    python tests\\test_exact_brick.py          (run from tools\\)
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
PHOTO = cv2.imread(r"C:\intern\Lego Sorting\recog_scenes\scene_28_head.jpg")


class FakeImages:
    def __init__(self, **kw): pass
    def start_subscriptions(self): pass
    def get_head_frame(self): return PHOTO.copy(), 0
    def get_right_wrist_frame(self): return None, 0
    def get_left_wrist_frame(self): return None, 0
    def close(self): pass


import duplo_panel  # noqa: E402

PORT = 8192
threading.Thread(target=duplo_panel.main, kwargs={"argv": ["--mode", "mock", "--port", str(PORT), "--run-dir",
                 str(Path.home() / "AppData/Local/Temp/duplo_exact_test")], "image_client_cls": FakeImages}, daemon=True).start()
time.sleep(1.5)


def api(path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


cid = "t"
print("table:", [p["id"] for p in api("/api/duplo/table")["pieces"]])
api("/api/session/start", {"client_id": cid, "scene_id": "scene_clear_table"})
epoch = api(f"/api/snapshot?client_id={cid}")["lease"]["lease_epoch"]
print("want:", api("/api/duplo/want", {"client_id": cid, "piece_id": "red_2x2_R7"}))
CLEAR = ("Clear the table: continuously pick up any wooden blocks (red, yellow, or blue) from the white grid "
         "and place them on the brown target area until the white grid is empty.")
print("start:", api("/api/command", {"client_id": cid, "command_type": "START_BATCH", "scene_id": "scene_clear_table",
                                     "lease_epoch": epoch, "raw_text": CLEAR}).get("status"))
order = []
for _ in range(60):
    api("/api/heartbeat", {"client_id": cid, "lease_epoch": epoch})
    s = api(f"/api/snapshot?client_id={cid}")
    for e in s.get("events") or []:
        if e["kind"] == "PLACED_CONFIRMED" and e["object_id"] not in order:
            order.append(e["object_id"])
    if s["session_state"] != "RUNNING" and len(order) > 0:
        break
    time.sleep(0.3)
reds = [o for o in order if o.startswith("red")]
print("placed in order:", order)
print("first red:", reds[0] if reds else None, "->", "OK" if reds and reds[0].startswith("red_2x2_R7") else "WRONG")
