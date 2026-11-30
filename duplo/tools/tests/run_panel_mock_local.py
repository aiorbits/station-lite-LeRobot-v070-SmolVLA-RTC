"""Run duplo_panel.py in MOCK mode on the laptop (no robot): his session + web API, our bridge and our
page, with a fake camera that shows one saved scene photo. For trying the dashboard by hand.

    python tests\\run_panel_mock_local.py 28        (scene number from recog_scenes; then open http://127.0.0.1:8197)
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


class FakeImages:
    def __init__(self, **kw): pass
    def start_subscriptions(self): pass
    def get_head_frame(self): return PHOTO.copy(), 0
    def get_right_wrist_frame(self): return None, 0
    def get_left_wrist_frame(self): return None, 0
    def close(self): pass


import duplo_panel  # noqa: E402

duplo_panel.main(["--mode", "mock", "--port", "8197", "--run-dir",
                  str(Path.home() / "AppData/Local/Temp/duplo_panel_local")], image_client_cls=FakeImages)
