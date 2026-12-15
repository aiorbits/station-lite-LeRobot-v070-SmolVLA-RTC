"""Run duplo_panel.py in MOCK mode on the laptop (no robot): his session + web API, our bridge and our
page, with a fake camera that shows one saved scene photo. For trying the dashboard by hand.

    python tests\\run_panel_mock_local.py 28        (scene number from recog_scenes; then open http://127.0.0.1:8197)
    python tests\run_panel_mock_local.py 28 --sort   (4 Dec: the box-sorting mode)
    python tests\\run_panel_mock_local.py 28 --switch (7 Dec: one dashboard, Cork pad | Container button)
    ... --slow                                       (7 Dec: real-robot pace, for trying the queue)
With --switch, the file photo.txt in the temp run folder may name another photo to show (e.g. the container in place).
"""
import sys
from pathlib import Path

import cv2

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, str(TOOLS))
SCENES = Path(r"C:\intern\Lego Sorting\recog_scenes")
scene = int(sys.argv[1]) if len(sys.argv) > 1 else 28
PHOTO = cv2.imread(str(SCENES / f"scene_{scene:02d}_head.jpg"))
assert PHOTO is not None, "scene photo missing"


RUN_DIR = Path.home() / "AppData/Local/Temp/duplo_panel_local"


class FakeImages:
    def __init__(self, **kw): pass
    def start_subscriptions(self): pass
    def get_head_frame(self):
        other = RUN_DIR / "photo.txt"
        img = cv2.imread(other.read_text().strip()) if other.exists() else None
        return (PHOTO if img is None else img).copy(), 0
    def get_right_wrist_frame(self): return None, 0
    def get_left_wrist_frame(self): return None, 0
    def close(self): pass


import time  # noqa: E402

import duplo_bridge  # noqa: E402
import duplo_panel  # noqa: E402

if "--slow" in sys.argv:
    # 7 Dec, queue test: every phase takes 2.5 s (like a real pick), and the fresh look reads the red 2x2 in R7 as a plate
    # (the map still says 2x2), as the real camera sometimes does
    sys.argv.remove("--slow")
    _step, _look = duplo_bridge.DuploBridge.run_phase_step, duplo_bridge.DuploBridge._head_pieces

    def slow_step(self, **kw):
        res = _step(self, **kw)
        time.sleep(2.5)
        return res

    def other_shape(self):
        return [dict(p, shape="plate") if (p["colour"], p["cell"]) == ("red", "R7") else p for p in _look(self)]

    duplo_bridge.DuploBridge.run_phase_step, duplo_bridge.DuploBridge._head_pieces = slow_step, other_shape

if "--fresh" in sys.argv:
    # 7 Dec, feature check: every Start finds all the bricks back on the table; each phase takes 0.5 s
    sys.argv.remove("--fresh")
    _step2, _want = duplo_bridge.DuploBridge.run_phase_step, duplo_bridge.DuploBridge.set_wanted

    def quick_step(self, **kw):
        res = _step2(self, **kw)
        time.sleep(0.5)
        return res

    def fresh_table(self, *a, **kw):                # the page sends only=... right before every Start
        if "only" in kw:
            self._placed.clear()
        return _want(self, *a, **kw)

    duplo_bridge.DuploBridge.run_phase_step, duplo_bridge.DuploBridge.set_wanted = quick_step, fresh_table

duplo_panel.main(["--mode", "mock", "--port", "8197", "--run-dir", str(RUN_DIR)] + sys.argv[2:], image_client_cls=FakeImages)
