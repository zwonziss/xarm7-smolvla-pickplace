"""
Render a full-episode demo video of the tuned+shadow-fixed recolor pipeline.

Shows [original | mask overlay | recolored-to-green] per camera, wrist strip
stacked above side strip, at native 30 fps. Read-only w.r.t. the dataset;
writes only to videos/.

Masking is disabled from the ball's release onward (see find_release_idx):
once the gripper reopens over the bowl, the ball is small/shadowed and blob
selection can lock onto a stray reflection instead, so this cuts masking off
episode-level using the gripper channel rather than trying to detect that
case per frame.

A PositionTracker (see class below) rejects a detection that jumps
implausibly far from the last accepted one, to catch mask flicker between the
real ball and a false positive. It does not catch a false positive that stays
spatially stable over many frames -- that failure mode is still open.

Usage:
    python make_video.py 25
"""
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from recolor import find_ball_mask, recolor_frame, mask_health, TARGET_HUES, label

ROOT = Path("lerobot_recordings_high_quality")
OUT = Path("videos")
OUT.mkdir(exist_ok=True)

EPISODE = int(sys.argv[1]) if len(sys.argv) > 1 else 25
TARGET = "green"
TUNED = {
    "wrist": {"lo": (5, 145, 90), "hi": (22, 255, 255)},
    "side": {"lo": (5, 150, 90), "hi": (22, 255, 255)},
}


def tensor_to_bgr(t):
    arr = (t.numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def find_release_idx(gripper):
    """Local frame index where the gripper reopens after closing on the
    ball, i.e. the drop. Same signal used for phase-labeling in
    extract_frames.py. Returns len(gripper) (never triggers) if no clean
    close-then-reopen transition is found.
    """
    g = gripper.astype(np.float64)
    n = len(g)
    open_level = np.median(g[: max(5, n // 20)])
    closed_level = g.min()
    if open_level - closed_level < 100:
        return n
    mid = open_level - 0.5 * (open_level - closed_level)
    below = np.where(g < mid)[0]
    if len(below) == 0:
        return n
    grasp_idx = int(below[0])
    after = g[grasp_idx:]
    above_again = np.where(after > mid)[0]
    return grasp_idx + int(above_again[0]) if len(above_again) else n


class PositionTracker:
    """Reject a detection that jumps too far from the last accepted one.

    max_jump scales with the frame diagonal (works for both camera
    resolutions). reacquire_after lets the tracker recover after several
    rejects in a row instead of permanently distrusting everything.
    """

    def __init__(self, frame_shape, max_jump_frac=0.18, reacquire_after=10):
        diag = float(np.hypot(*frame_shape[:2]))
        self.max_jump = max_jump_frac * diag
        self.reacquire_after = reacquire_after
        self.last = None
        self.reject_streak = 0

    def filter(self, alpha):
        ys, xs = np.where(alpha > 0.5)
        if len(ys) == 0:
            self.reject_streak += 1
            return alpha, False
        center = (xs.mean(), ys.mean())
        if self.last is None or self.reject_streak >= self.reacquire_after:
            self.last, self.reject_streak = center, 0
            return alpha, True
        d = np.hypot(center[0] - self.last[0], center[1] - self.last[1])
        if d <= self.max_jump:
            self.last, self.reject_streak = center, 0
            return alpha, True
        self.reject_streak += 1
        return np.zeros_like(alpha), False


def strip_for(bgr, cam, frame_no, total, mask_enabled, tracker):
    lo, hi = TUNED[cam]["lo"], TUNED[cam]["hi"]
    if mask_enabled:
        alpha = find_ball_mask(bgr, lo=lo, hi=hi)
        alpha, accepted = tracker.filter(alpha)
    else:
        alpha, accepted = np.zeros(bgr.shape[:2], np.float32), False
    frac = mask_health(alpha, bgr.shape)
    out, _ = recolor_frame(bgr, TARGET_HUES[TARGET], lo, hi, alpha=alpha)

    overlay = bgr.copy()
    overlay[:, :, 1] = np.clip(
        overlay[:, :, 1].astype(np.float32) + 110 * alpha, 0, 255).astype(np.uint8)

    if not mask_enabled:
        tag = "mask disabled (post-drop)"
    elif not accepted:
        tag = "rejected (jumped/lost)"
    else:
        tag = f"mask {frac*100:.1f}%"
    panels = [
        label(bgr, f"{cam}  frame {frame_no}/{total}"),
        label(overlay, tag),
        label(out, f"recolor->{TARGET}"),
    ]
    return np.hstack(panels)


def main():
    ds = LeRobotDataset(repo_id="local/xarm7_hq", root=ROOT)
    episodes_meta = pd.read_parquet(ROOT / "meta/episodes/chunk-000/file-000.parquet")
    row = episodes_meta.set_index("episode_index").loc[EPISODE]
    start, end = int(row["dataset_from_index"]), int(row["dataset_to_index"])
    total = end - start

    gripper = np.stack([ds[i]["observation.state"].numpy() for i in range(start, end)])[:, 7]
    release_idx = find_release_idx(gripper)
    print(f"episode {EPISODE}: {total} frames ({start}:{end}), "
          f"masking disabled from frame {release_idx} onward (post-drop)")

    wrist_w, side_w = 640 * 3, 640 * 3
    assert wrist_w == side_w
    height = 480 + 360
    out_path = OUT / f"recolor_demo_ep{EPISODE:03d}.mp4"

    # cv2.VideoWriter's H.264 path is broken in this env (OpenH264 DLL
    # mismatch) and falls back to mp4v, which many standard players (Windows'
    # own video app included) won't open. PyAV's bundled libx264 doesn't have
    # that dependency, so use it directly for a widely-playable mp4.
    container = av.open(str(out_path), mode="w")
    stream = container.add_stream("libx264", rate=30)
    stream.width = wrist_w
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "23", "preset": "medium"}

    wrist_tracker = PositionTracker((480, 640))
    side_tracker = PositionTracker((360, 640))

    for i, gidx in enumerate(range(start, end)):
        frame = ds[gidx]
        wrist_bgr = tensor_to_bgr(frame["observation.images.wrist"])
        side_bgr = tensor_to_bgr(frame["observation.images.side"])
        mask_enabled = i < release_idx

        wrist_strip = strip_for(wrist_bgr, "wrist", i, total, mask_enabled, wrist_tracker)
        side_strip = strip_for(side_bgr, "side", i, total, mask_enabled, side_tracker)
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
