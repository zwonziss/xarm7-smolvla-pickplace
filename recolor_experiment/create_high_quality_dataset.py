"""
Split off a "high quality" subset of lerobot_recordings: episodes from index
55 onward, which were recorded more carefully. Writes a standalone
LeRobotDataset to lerobot_recordings_high_quality/, leaving the original
dataset untouched.

Run with the lerobot conda env:
    c:/Users/ulasa/miniforge3/envs/lerobot/python.exe create_high_quality_dataset.py
"""

from pathlib import Path

from lerobot.datasets.dataset_tools import split_dataset
from lerobot.datasets.lerobot_dataset import LeRobotDataset

SRC_ROOT = Path(r"c:\Users\ulasa\lerobot\lerobot_recordings")
OUTPUT_PARENT = Path(r"c:\Users\ulasa\lerobot")
SPLIT_NAME = "lerobot_recordings_high_quality"
FIRST_HIGH_QUALITY_EPISODE = 55  # 0-indexed: keep this episode and everything after it

dataset = LeRobotDataset(repo_id="local/xarm7_recordings", root=SRC_ROOT)
total_episodes = dataset.meta.total_episodes
high_quality_episodes = list(range(FIRST_HIGH_QUALITY_EPISODE, total_episodes))

print(f"Source dataset: {total_episodes} episodes, {dataset.meta.total_frames} frames")
print(f"Keeping episodes {high_quality_episodes[0]}-{high_quality_episodes[-1]} "
      f"({len(high_quality_episodes)} episodes) -> {OUTPUT_PARENT / SPLIT_NAME}")

result = split_dataset(
    dataset,
    splits={SPLIT_NAME: high_quality_episodes},
    output_dir=OUTPUT_PARENT,
)

new_dataset = result[SPLIT_NAME]
print(f"Done: {new_dataset.meta.total_episodes} episodes, "
      f"{new_dataset.meta.total_frames} frames written to {new_dataset.root}")
