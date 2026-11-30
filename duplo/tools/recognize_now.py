#!/usr/bin/env python3
"""Look at the table once with the head camera and list every DUPLO piece (no arm motion, no VM).

Usage on the robot (from ~/smolvla, image server running, both arms at Home):
    python3 src/recognize_now.py            # prints the list
    python3 src/recognize_now.py --save     # also saves ~/recog_live/<time>_head.jpg
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from teleimager.image_client import ImageClient                    # noqa: E402
from station_lite_smolvla_single_chunk import wait_frame            # noqa: E402  (teacher's)
import duplo_recognize                                              # noqa: E402


def main():
    ic = ImageClient(host="127.0.0.1", auto_subscribe=False)
    ic.start_subscriptions()
    try:
        frame = wait_frame(ic.get_head_frame)
    finally:
        if hasattr(ic, "close"):
            ic.close()
    img = (cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
           if isinstance(frame, (bytes, bytearray, memoryview)) else np.asarray(frame))
    if "--save" in sys.argv:
        out = Path.home() / "recog_live"
        out.mkdir(exist_ok=True)
        path = out / time.strftime("%Y%m%d_%H%M%S_head.jpg")
        cv2.imwrite(str(path), img)
        print(f"saved {path}")
    pieces = duplo_recognize.recognize(img)
    print(f"{len(pieces)} piece(s):")
    print(duplo_recognize.describe(pieces))
    if any(p["confidence"] == "check" for p in pieces):
        print("red squares: plate vs 2x2 is a head-camera guess; the wrist camera confirms it at grip height")


if __name__ == "__main__":
    main()
