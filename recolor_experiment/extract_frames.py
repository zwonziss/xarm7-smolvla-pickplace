"""
Extract phase-labeled frames (approach/grasp/transport/bowl) from
lerobot_recordings_high_quality for the recolor.py validation task.
Read-only w.r.t. the dataset.

Phases are located from the real gripper channel (observation.state[:,7])
rather than guessed frame indices.

Saves frames/<camera_key>/ep<E>_f<F>_<phase>.png
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ROOT = Path("lerobot_recordings_high_quality")
OUT = Path("frames")
CAMS = ["observation.images.wrist", "observation.images.side"]
CANDIDATE_EPISODES = [3, 14, 25, 36, 47, 58, 9, 20, 31, 42, 53, 64]  # spread, with fallbacks
N_EPISODES_NEEDED = 6


def gripper_phases(gripper, episode_index):
    """Return dict phase->frame_idx (local to episode) or None if undetectable."""
    g = gripper.astype(np.float64)
    n = len(g)
    if n < 20:
        return None

    open_level = np.median(g[: max(5, n // 20)])
    closed_level = g.min()
    span = open_level - closed_level
    if span < 100:  # gripper channel barely moves -> can't find a real grasp event
        print(f"  ep{episode_index}: gripper span too small ({span:.0f}), skipping")
        return None

    mid = open_level - 0.5 * span

    # first descending crossing of mid = grasp transition
    below = np.where(g < mid)[0]
    if len(below) == 0:
        print(f"  ep{episode_index}: gripper never closes, skipping")
        return None
    grasp_idx = int(below[0])

    # first ascending crossing of mid AFTER grasp_idx = release transition
    after = g[grasp_idx:]
    above_again = np.where(after > mid)[0]
    if len(above_again) == 0:
        release_idx = int(n * 0.95)  # never clearly reopens; fall back near the end
        print(f"  ep{episode_index}: gripper never clearly reopens, using tail fallback")
    else:
        release_idx = grasp_idx + int(above_again[0])

    if grasp_idx < 5 or release_idx - grasp_idx < 3:
        print(f"  ep{episode_index}: degenerate phase spacing (grasp={grasp_idx}, "
              f"release={release_idx}), skipping")
        return None

    approach_idx = max(0, grasp_idx - int(0.5 * grasp_idx))
    transport_idx = grasp_idx + max(1, (release_idx - grasp_idx) // 2)
    bowl_idx = min(n - 1, release_idx + 3)

    return {
        "approach": approach_idx,
        "grasp": grasp_idx,
        "transport": transport_idx,
        "bowl": bowl_idx,
    }


def tensor_to_bgr(t):
    arr = (t.numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def main():
    ds = LeRobotDataset(repo_id="local/xarm7_hq", root=ROOT)
    episodes_meta = pd.read_parquet(ROOT / "meta/episodes/chunk-000/file-000.parquet")
    ep_lookup = episodes_meta.set_index("episode_index")

    for cam in CAMS:
        (OUT / cam.split(".")[-1]).mkdir(parents=True, exist_ok=True)

    manifest = []
    used_episodes = 0
    for ep in CANDIDATE_EPISODES:
        if used_episodes >= N_EPISODES_NEEDED:
            break
        row = ep_lookup.loc[ep]
        start, end = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        length = end - start

        state = np.stack([ds[i]["observation.state"].numpy() for i in range(start, end)])
        gripper = state[:, 7]

        phases = gripper_phases(gripper, ep)
        if phases is None:
            continue

        print(f"ep{ep}: length={length} phases(local idx)={phases} "
              f"gripper[open~{gripper[:5].mean():.0f}, min={gripper.min():.0f}]")

        for phase, local_idx in phases.items():
            global_idx = start + local_idx
            frame = ds[global_idx]
            for cam in CAMS:
                bgr = tensor_to_bgr(frame[cam])
                cam_short = cam.split(".")[-1]
                fname = f"ep{ep:03d}_f{local_idx:04d}_{phase}.png"
                path = OUT / cam_short / fname
                cv2.imwrite(str(path), bgr)
                manifest.append({
                    "camera": cam, "episode": ep, "frame_local": local_idx,
                    "frame_global": global_idx, "phase": phase, "path": str(path),
                })
        used_episodes += 1

    if used_episodes < N_EPISODES_NEEDED:
        raise SystemExit(f"only found usable gripper transitions in {used_episodes} "
                          f"episodes, need {N_EPISODES_NEEDED}")

    with open(OUT / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nExtracted {len(manifest)} frame-writes across {used_episodes} episodes "
          f"({len(manifest)//2} frame instants x {len(CAMS)} cameras)")
    for cam in CAMS:
        n = len(list((OUT / cam.split('.')[-1]).glob('*.png')))
        print(f"  {cam}: {n} frames saved")


if __name__ == "__main__":
    main()
