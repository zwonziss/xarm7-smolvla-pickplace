"""
Generate contact sheets with tuned per-camera HSV bounds:
  wrist: lo=(5,145,90) hi=(22,255,255)
  side:  lo=(5,150,90) hi=(22,255,255)

1. mask-overlay sheet: all 24 frames per camera, green mask overlay + coverage%.
2. all-colors recolor sheet: 4 representative frames (1/phase) per camera.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from recolor import find_ball_mask, recolor_frame, mask_health, TARGET_HUES, label

FRAMES = Path("frames")
OUT = Path("sheets")
OUT.mkdir(exist_ok=True)

TUNED = {
    "wrist": {"lo": (5, 145, 90), "hi": (22, 255, 255)},
    "side": {"lo": (5, 150, 90), "hi": (22, 255, 255)},
}
REP_EPISODE = {"wrist": 25, "side": 25}  # representative episode, 1 frame per phase
PHASE_ORDER = ["approach", "grasp", "transport", "bowl"]


def overlay_panel(bgr, alpha, text):
    ov = bgr.copy()
    ov[:, :, 1] = np.clip(ov[:, :, 1].astype(np.float32) + 110 * alpha, 0, 255).astype(np.uint8)
    return label(ov, text)


def make_mask_sheet(cam, entries):
    lo, hi = TUNED[cam]["lo"], TUNED[cam]["hi"]
    panels = []
    for m in entries:
        bgr = cv2.imread(m["path"])
        alpha = find_ball_mask(bgr, lo=lo, hi=hi)
        frac = mask_health(alpha, bgr.shape)
        text = f"{m['phase']} ep{m['episode']} f{m['frame_local']} {frac*100:.1f}%"
        panels.append(overlay_panel(bgr, alpha, text))

    per_row = 4
    rows = []
    for i in range(0, len(panels), per_row):
        row = panels[i:i + per_row]
        while len(row) < per_row:
            row.append(np.zeros_like(panels[0]))
        rows.append(np.hstack(row))
    sheet = np.vstack(rows)
    out_path = OUT / f"mask_overlay_{cam}.png"
    cv2.imwrite(str(out_path), sheet)
    print(f"wrote {out_path}  ({sheet.shape[1]}x{sheet.shape[0]})")


def make_allcolors_sheet(cam, entries):
    lo, hi = TUNED[cam]["lo"], TUNED[cam]["hi"]
    ep = REP_EPISODE[cam]
    chosen = {m["phase"]: m for m in entries if m["episode"] == ep}
    missing = [p for p in PHASE_ORDER if p not in chosen]
    if missing:
        raise SystemExit(f"{cam}: episode {ep} missing phases {missing}")

    blocks = []
    for phase in PHASE_ORDER:
        m = chosen[phase]
        bgr = cv2.imread(m["path"])
        alpha = find_ball_mask(bgr, lo=lo, hi=hi)
        frac = mask_health(alpha, bgr.shape)
        panels = [label(bgr, f"{phase} orig ({frac*100:.1f}% mask)")]
        for name, hue in TARGET_HUES.items():
            out, _ = recolor_frame(bgr, hue, lo, hi, alpha=alpha)
            panels.append(label(out, name))
        per = 4
        rows = []
        for i in range(0, len(panels), per):
            row = panels[i:i + per]
            while len(row) < per:
                row.append(np.zeros_like(panels[0]))
            rows.append(np.hstack(row))
        blocks.append(np.vstack(rows))

    sheet = np.vstack(blocks)
    out_path = OUT / f"allcolors_{cam}.png"
    cv2.imwrite(str(out_path), sheet)
    print(f"wrote {out_path}  ({sheet.shape[1]}x{sheet.shape[0]}) episode {ep}")


def main():
    manifest = json.load(open(FRAMES / "manifest.json"))
    by_cam = {"wrist": [], "side": []}
    for m in manifest:
        by_cam[m["camera"].split(".")[-1]].append(m)

    for cam in ["wrist", "side"]:
        make_mask_sheet(cam, by_cam[cam])
        make_allcolors_sheet(cam, by_cam[cam])


if __name__ == "__main__":
    main()
