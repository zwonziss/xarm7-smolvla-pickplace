"""
Same demo layout as make_video.py ([original | mask overlay | recolored]),
but the mask comes from sam2_track_ball.py's precomputed SAM2 masks instead
of find_ball_mask -- no PositionTracker or post-drop cutoff needed, since
SAM2 has its own cross-frame memory and occlusion handling.

Requires: sam2_extract_episode.py + sam2_track_ball.py already run for this
episode/both cameras.

Usage:
    python make_video_sam2.py 25
"""
import sys
from pathlib import Path

import av
import cv2
import numpy as np

from recolor import recolor_frame, TARGET_HUES, label

FRAMES = Path("sam2_frames")
OUT = Path("videos")
OUT.mkdir(exist_ok=True)

EPISODE = int(sys.argv[1]) if len(sys.argv) > 1 else 25
TARGET = "green"
FEATHER = 5


def load_masks(cam_dir, cam):
    npz = np.load(cam_dir / f"{cam}_sam2_masks.npz")
    shape = tuple(npz["shape"])
    masks = np.unpackbits(npz["masks"])[: np.prod(shape)].reshape(shape).astype(bool)
    return masks


def feathered_alpha(mask):
    alpha = mask.astype(np.float32)
    ksz = FEATHER * 2 + 1
    return cv2.GaussianBlur(alpha, (ksz, ksz), 0)


def strip_for(bgr, cam, frame_no, total, mask):
    alpha = feathered_alpha(mask)
    frac = float(mask.mean())
    out, _ = recolor_frame(bgr, TARGET_HUES[TARGET], alpha=alpha)

    overlay = bgr.copy()
    overlay[:, :, 1] = np.clip(
        overlay[:, :, 1].astype(np.float32) + 110 * alpha, 0, 255).astype(np.uint8)

    tag = f"SAM2 mask {frac*100:.1f}%" if frac > 0 else "SAM2: no ball"
    panels = [
        label(bgr, f"{cam}  frame {frame_no}/{total}"),
        label(overlay, tag),
        label(out, f"recolor->{TARGET}"),
    ]
    return np.hstack(panels)


def main():
    ep_dir = FRAMES / f"ep{EPISODE:03d}"
    wrist_masks = load_masks(ep_dir, "wrist")
    side_masks = load_masks(ep_dir, "side")
    total = wrist_masks.shape[0]
    assert side_masks.shape[0] == total, "wrist/side frame count mismatch"

    wrist_w, side_w = 640 * 3, 640 * 3
    assert wrist_w == side_w
    height = 480 + 360
    out_path = OUT / f"recolor_demo_sam2_ep{EPISODE:03d}.mp4"

    container = av.open(str(out_path), mode="w")
    stream = container.add_stream("libx264", rate=30)
    stream.width = wrist_w
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "23", "preset": "medium"}

    for i in range(total):
        wrist_bgr = cv2.imread(str(ep_dir / "wrist" / f"{i:05d}.jpg"))
        side_bgr = cv2.imread(str(ep_dir / "side" / f"{i:05d}.jpg"))

        wrist_strip = strip_for(wrist_bgr, "wrist", i, total, wrist_masks[i])
        side_strip = strip_for(side_bgr, "side", i, total, side_masks[i])
        combined_bgr = np.vstack([wrist_strip, side_strip])
        combined_rgb = cv2.cvtColor(combined_bgr, cv2.COLOR_BGR2RGB)

        av_frame = av.VideoFrame.from_ndarray(combined_rgb, format="rgb24")
        for packet in stream.encode(av_frame):
            container.mux(packet)

        if i % 100 == 0:
            print(f"  {i}/{total}")

    for packet in stream.encode():
        container.mux(packet)
    container.close()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
