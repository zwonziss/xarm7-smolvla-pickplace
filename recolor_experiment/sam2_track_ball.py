"""
Track the ball through a full episode with SAM2's video predictor instead of
frame-independent HSV thresholding.

Auto-seeds from the first frame with a plausible HSV blob (find_ball_mask
used only as a bounding-box locator), then lets SAM2 propagate forward and
backward using its own cross-frame memory, so each mask is conditioned on the
same tracked object instead of re-scored from scratch every frame.

Usage:
    python sam2_extract_episode.py --episode 25       # once per episode
    python sam2_track_ball.py --episode 25 --cam wrist
    python sam2_track_ball.py --episode 25 --cam side
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from recolor import find_ball_mask

SAM2_REPO = Path("sam2_repo")
CHECKPOINT = SAM2_REPO / "checkpoints" / "sam2.1_hiera_base_plus.pt"
CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"

TUNED = {
    "wrist": {"lo": (5, 145, 90), "hi": (22, 255, 255)},
    "side": {"lo": (5, 150, 90), "hi": (22, 255, 255)},
}


def find_seed_frame(frame_dir, lo, hi, max_scan=60, min_px=30):
    """First frame with a non-trivial HSV blob -> (frame_idx, box_xyxy).

    This is the ONLY place the old HSV pipeline still touches the result --
    it just needs one rough box to point SAM2 at the right object once.
    """
    frames = sorted(frame_dir.glob("*.jpg"), key=lambda p: int(p.stem))
    for idx, fp in enumerate(frames[:max_scan]):
        bgr = cv2.imread(str(fp))
        alpha = find_ball_mask(bgr, lo=lo, hi=hi)
        core = alpha > 0.5
        if core.sum() < min_px:
            continue
        ys, xs = np.where(core)
        box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        return idx, box
    return None, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episode", type=int, default=25)
    p.add_argument("--cam", choices=["wrist", "side"], required=True)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    frame_dir = Path("sam2_frames") / f"ep{a.episode:03d}" / a.cam
    if not frame_dir.exists():
        raise SystemExit(f"{frame_dir} missing -- run "
                         f"'python sam2_extract_episode.py --episode {a.episode}' first")

    lo, hi = TUNED[a.cam]["lo"], TUNED[a.cam]["hi"]
    seed_idx, box = find_seed_frame(frame_dir, lo, hi)
    if seed_idx is None:
        raise SystemExit("no usable HSV seed found in the first 60 frames -- "
                         "ball may not be visible early in this episode")
    print(f"{a.cam}: seeding from frame {seed_idx}, box={box}")

    from sam2.build_sam import build_sam2_video_predictor
    predictor = build_sam2_video_predictor(CONFIG, str(CHECKPOINT), device="cuda")

    state = predictor.init_state(video_path=str(frame_dir))
    predictor.add_new_points_or_box(
        state, frame_idx=seed_idx, obj_id=1, box=np.array(box, dtype=np.float32))

    n_frames = state["num_frames"]
    h, w = state["video_height"], state["video_width"]
    masks = np.zeros((n_frames, h, w), dtype=bool)

    for out_idx, out_obj_ids, out_logits in predictor.propagate_in_video(state):
        masks[out_idx] = (out_logits[:, 0] > 0.0).cpu().numpy()[0]
    if seed_idx > 0:
        for out_idx, out_obj_ids, out_logits in predictor.propagate_in_video(state, reverse=True):
            masks[out_idx] = (out_logits[:, 0] > 0.0).cpu().numpy()[0]

    out_path = Path(a.out) if a.out else frame_dir.parent / f"{a.cam}_sam2_masks.npz"
    np.savez_compressed(out_path, masks=np.packbits(masks, axis=None),
                        shape=masks.shape, seed_idx=seed_idx, box=box)

    coverage = masks.reshape(n_frames, -1).mean(axis=1)
    print(f"wrote {out_path}: {n_frames} frames, coverage min/median/max = "
          f"{coverage.min()*100:.2f}/{np.median(coverage)*100:.2f}/{coverage.max()*100:.2f}%")
    print(f"empty masks: {(coverage == 0).sum()}/{n_frames}")


if __name__ == "__main__":
    main()
