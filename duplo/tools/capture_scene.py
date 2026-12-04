#!/usr/bin/env python3
"""Save one head-camera picture for the recognition test set (no arm motion, no VM needed).

Usage on the robot (from ~/smolvla, image server running, both arms at Home):
    python3 src/capture_scene.py 7          # saves ~/recog_scenes/scene_07_head.jpg

It also prints what the current right-grid detector sees, as a quick sanity check.
The true contents of each scene go in recog_plan.csv (laptop), not here.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from teleimager.image_client import ImageClient                    # noqa: E402
from station_lite_smolvla_single_chunk import wait_frame            # noqa: E402  (teacher's)
import duplo_detect                                                 # noqa: E402


def main():
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        raise SystemExit("usage: python3 src/capture_scene.py <scene number>")
    scene = int(sys.argv[1])
    out_dir = Path.home() / "recog_scenes"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"scene_{scene:02d}_head.jpg"
    ic = ImageClient(host="127.0.0.1", auto_subscribe=False)
    ic.start_subscriptions()
    try:
        frame = wait_frame(ic.get_head_frame)
    finally:
        if hasattr(ic, "close"):
            ic.close()
    img = (cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
           if isinstance(frame, (bytes, bytearray, memoryview)) else np.asarray(frame))
    if img is None or img.ndim != 3:
        raise SystemExit("no head-camera picture (is the image server running?)")
    if out.exists():
        print(f"note: overwriting {out.name}")
    cv2.imwrite(str(out), img)
    print(f"saved {out}  ({img.shape[1]}x{img.shape[0]})")
    for colour in ("yellow", "blue", "red"):
        found = duplo_detect.find_pieces(img, colour)
        if found:
            print(f"  right grid, {colour}: " + ", ".join(f"{d['cell']} ({d['area']} px)" for d in found))


if __name__ == "__main__":
    main()
