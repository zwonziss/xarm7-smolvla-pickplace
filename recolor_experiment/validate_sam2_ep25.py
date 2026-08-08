"""
Check SAM2's wrist-camera masks for episode 25 against frames known to be
broken under the old HSV pipeline:
  - frames 295/306: old pipeline locked onto a table blob instead of the ball
  - frame 353: last frame the old pipeline masked before its post-drop cutoff
  - grasp-phase frame: gripper partially occludes the ball
  - post-drop tail: check whether SAM2 naturally goes empty without a cutoff

Usage:
    python validate_sam2_ep25.py
"""
import json

import numpy as np

FRAME_DIR_MANIFEST = "sam2_frames/ep025/manifest.json"


def load_masks(cam):
    npz = np.load(f"sam2_frames/ep025/{cam}_sam2_masks.npz")
    shape = tuple(npz["shape"])
    return np.unpackbits(npz["masks"])[: np.prod(shape)].reshape(shape).astype(bool)


def centroid(mask):
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    return (float(xs.mean()), float(ys.mean()))


def report(cam, masks, frames, note_by_frame):
    print(f"\n=== {cam} ===")
    for f in frames:
        if f >= masks.shape[0]:
            continue
        m = masks[f]
        cov = m.mean() * 100
        c = centroid(m)
        note = note_by_frame.get(f, "")
        c_str = f"({c[0]:.0f},{c[1]:.0f})" if c else "EMPTY"
        print(f"  frame {f:4d}: coverage={cov:5.2f}%  centroid={c_str}  {note}")


def main():
    manifest = json.load(open(FRAME_DIR_MANIFEST))
    gripper = np.array(manifest["gripper"])
    n = len(gripper)

    open_level = np.median(gripper[: max(5, n // 20)])
    closed_level = gripper.min()
    mid = open_level - 0.5 * (open_level - closed_level)
    below = np.where(gripper < mid)[0]
    grasp_idx = int(below[0]) if len(below) else None
    above_again = np.where(gripper[grasp_idx:] > mid)[0] if grasp_idx is not None else []
    release_idx = grasp_idx + int(above_again[0]) if len(above_again) else n
    print(f"gripper: grasp_idx={grasp_idx}  release_idx={release_idx}  n={n}")

    key_frames = sorted(set(filter(None, [
        grasp_idx, 295, 306, 353, release_idx, release_idx + 3,
        release_idx + 50 if release_idx + 50 < n else None,
        n - 1,
    ])))
    notes = {
        295: "old bug: locked onto (65,238) table blob instead of ball",
        306: "old bug: same false-positive stretch",
        353: "last frame old pipeline masked pre-cutoff",
        grasp_idx: "grasp: gripper occluding ball",
        release_idx: "release/drop frame",
    }

    wrist_masks = load_masks("wrist")
    report("wrist", wrist_masks, key_frames, notes)

    cov = wrist_masks.reshape(n, -1).mean(axis=1)
    print(f"\nwrist full-episode coverage: min={cov.min()*100:.2f}% "
          f"median={np.median(cov)*100:.2f}% max={cov.max()*100:.2f}%")
    print(f"empty frames: {(cov == 0).sum()}/{n}")
    large = np.where(cov > 0.15)[0]
    print(f"large(>15%) frames: {len(large)}/{n}" + (f"  e.g. {large[:10].tolist()}" if len(large) else ""))


if __name__ == "__main__":
    main()
