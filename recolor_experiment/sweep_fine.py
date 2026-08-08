import json
from pathlib import Path

import cv2
import numpy as np

from recolor import find_ball_mask, DEFAULT_LO, DEFAULT_HI

FRAMES = Path("frames")
manifest = json.load(open(FRAMES / "manifest.json"))
by_cam = {"wrist": [], "side": []}
for m in manifest:
    by_cam[m["camera"].split(".")[-1]].append(m)

for cam in ["wrist", "side"]:
    print(f"\n=== {cam}: fine S sweep, per-frame coverage % ===")
    entries = by_cam[cam]
    header = "phase/ep/f".ljust(22) + "".join(f"S{s:<5d}" for s in range(100, 171, 5))
    print(header)
    for m in entries:
        bgr = cv2.imread(m["path"])
        row = f"{m['phase']:9s}e{m['episode']:03d}f{m['frame_local']:04d} "
        cells = []
        for s in range(100, 171, 5):
            lo = (DEFAULT_LO[0], s, DEFAULT_LO[2])
            alpha = find_ball_mask(bgr, lo=lo, hi=DEFAULT_HI)
            frac = float((alpha > 0.5).sum()) / (bgr.shape[0] * bgr.shape[1])
            cells.append(f"{frac*100:5.1f}")
        print(row + " ".join(cells))
