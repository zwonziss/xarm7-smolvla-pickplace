"""
Decode one episode's wrist+side videos to JPEG frame directories for SAM2's
video predictor (which wants a directory of numbered JPEGs, not a dataloader).

Reads the mp4s directly via OpenCV -- deliberately bypasses the `lerobot`
package (not importable in this environment right now) since nothing here
needs it: episode->file-index mapping and gripper state both come straight
from the dataset's parquet metadata, which pandas reads on its own.

Usage:
    python sam2_extract_episode.py --episode 25
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path("lerobot_recordings_high_quality")
OUT = Path("sam2_frames")
CAMS = ["wrist", "side"]


def episode_row(episode):
    meta = pd.read_parquet(ROOT / "meta/episodes/chunk-000/file-000.parquet")
    return meta.set_index("episode_index").loc[episode]


def extract(episode):
    row = episode_row(episode)
    ep_dir = OUT / f"ep{episode:03d}"

    manifest = {"episode": int(episode), "cams": {}}
    for cam in CAMS:
        chunk = int(row[f"videos/observation.images.{cam}/chunk_index"])
        file_idx = int(row[f"videos/observation.images.{cam}/file_index"])
        video_path = (ROOT / "videos" / f"observation.images.{cam}"
                      / f"chunk-{chunk:03d}" / f"file-{file_idx:03d}.mp4")

        cam_dir = ep_dir / cam
        cam_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise SystemExit(f"could not open {video_path}")
        n = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            cv2.imwrite(str(cam_dir / f"{n:05d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
        cap.release()
        manifest["cams"][cam] = {"video": str(video_path), "n_frames": n, "dir": str(cam_dir)}
        print(f"ep{episode:03d} {cam}: {n} frames -> {cam_dir}")

    n_frames = {manifest["cams"][c]["n_frames"] for c in CAMS}
    if len(n_frames) != 1:
        print(f"  WARNING: camera frame counts differ: "
              f"{ {c: manifest['cams'][c]['n_frames'] for c in CAMS} }")

    data = pd.read_parquet(ROOT / f"data/chunk-{int(row['data/chunk_index']):03d}"
                            / f"file-{int(row['data/file_index']):03d}.parquet")
    state = np.stack(data["observation.state"].to_numpy())
    manifest["gripper"] = state[:, 7].tolist()
    manifest["length"] = int(row["length"])

    with open(ep_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {ep_dir / 'manifest.json'}")
    return manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episode", type=int, default=25)
    a = p.parse_args()
    extract(a.episode)


if __name__ == "__main__":
    main()
