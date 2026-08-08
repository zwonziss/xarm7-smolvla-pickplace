# xArm7 + SmolVLA pick-and-place

Scripts for teaching, recording, and running a SmolVLA policy on a real xArm7 arm, plus a
side experiment on recoloring the pick object for data augmentation. Built on top of
[LeRobot](https://github.com/huggingface/lerobot).

The task itself: pick up an orange ball (or a toy, depending on the checkpoint) and put it
in a cyan bowl. Two cameras (a wrist-mounted RealSense, a static side-view C922), the arm
read over the xArm Python SDK.

## Layout

- `xarm_pipeline/` -- teach a trajectory by hand, replay it autonomously while recording,
  then deploy a trained policy on the arm.
- `recolor_experiment/` -- recolors the ball in recorded episodes (HSV hue-shift, and
  separately SAM2 video segmentation) to test whether the policy generalizes to a
  different-colored object without retraining. Findings are in
  `recolor_experiment/findings.md`.

## The hardware pipeline

Three phases, meant to be run in order:

1. `teach_trajectory.py` -- puts the arm into gravity-compensated freedrive and logs the
   joint trajectory as you hand-guide it. No cameras, nothing written to a dataset yet.
2. `replay_record.py` -- loads a taught trajectory and has the arm re-drive it on its own,
   recording both cameras plus arm state/action into a LeRobot v3.0 dataset as it goes.
3. `deploy.py` -- runs a trained SmolVLA checkpoint on the arm, closed-loop. Rate limiting,
   gripper debounce, workspace bounds, joint-limit clamping, and per-tick logging are all
   built in, plus asynchronous inference so the ~500ms policy call overlaps with continued
   motion instead of freezing the arm between chunks.

A few supporting scripts: `check_arm_mode.py` and `probe_workspace.py` are standalone
diagnostics (mode-switch behavior, live TCP position) that don't need the full deploy
script running to use. `analyze_phase0.py` and `plot_phase0.py` read the per-tick logs
`deploy.py` writes out, for tuning rate limits and chunking strategy after the fact.
`record_kinesthetic.py` and `record_xarm_lerobot.py` are an earlier, single-phase
recording approach (hand-guide *and* record at the same time), replaced by the
teach-then-replay split above, but still functional. `xarm_slow_deploy.py` is a separate,
never-finished attempt at a slowed-down deployment bridge.

**This moves a real robot arm.** Keep a hand near the e-stop, especially the first time
you run a new trajectory or a new checkpoint. `deploy.py`'s safety nets (workspace box,
joint clamping, collision sensitivity) are configured for this arm's setup, not verified
for yours -- check them before trusting them on different hardware.

### Recommended checkpoint and dataset

- Model: [zwonzis/smolvla-xarm7-pick-orange-ball-large](https://huggingface.co/zwonzis/smolvla-xarm7-pick-orange-ball-large)
- Dataset: [zwonzis/xarm7-pick-orange-ball-large](https://huggingface.co/datasets/zwonzis/xarm7-pick-orange-ball-large)

These are the largest/most-trained checkpoint and dataset of the ones on the Hub under
this account (`-hq` and the unsuffixed versions are earlier, smaller runs) -- point
`deploy.py`'s `policy` config field at the model repo above to use it.

## The recolor experiment

Short version: does a policy trained on an orange ball still work if the ball is
green, or an apple, or whatever? `recolor.py` does an HSV hue-shift on the ball region of
each frame; `sam2_track_ball.py` / `sam2_extract_episode.py` do the same job with SAM2's
video segmentation instead of a color threshold, which handles occlusion and lighting
changes better. `replace_apple.py` goes further and pastes in a differently-shaped object
rather than just recoloring pixels. `generate_sheets.py` and `make_video.py` /
`make_video_sam2.py` are for eyeballing the results: contact sheets and side-by-side
demo videos. `analyze_hsv.py`, `extract_frames.py`, `create_high_quality_dataset.py`, and
`validate_sam2_ep25.py` are the supporting analysis/prep scripts referenced in
`findings.md`, which has the actual write-up: HSV bounds tried, coverage numbers, where
the color-threshold approach broke down and why SAM2 held up better.

This half depends on Meta's [SAM 2](https://github.com/facebookresearch/segment-anything-2)
being cloned locally (see setup below); it isn't a pip package.

## Setup

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync
```

This installs everything except `lerobot` and `sam2`, which are separate upstream
projects, not something to vendor into this repo. Clone them next to this folder and
install both editable, into the same environment `uv sync` just created:

```
git clone https://github.com/huggingface/lerobot
uv pip install -e ./lerobot

git clone https://github.com/facebookresearch/segment-anything-2 sam2_repo
uv pip install -e ./sam2_repo
```

`sam2_repo` also needs its checkpoint weights downloaded separately; see its own repo for
that. If you're not touching the recolor experiment, you can skip SAM2 entirely and just
install `lerobot`.

Camera capture (`record_xarm_lerobot.py`'s live sources) needs `pyrealsense2` for the
RealSense wrist camera, and on Windows, `pygrabber` if you want to select the side camera
by name instead of by index:

```
uv sync --extra cameras
```

Run everything from the repo root, not from inside `xarm_pipeline/` or
`recolor_experiment/`, some scripts assume that's the working directory for where
recordings, trajectories, and logs land.

## A couple of things that aren't obvious from the code

- Camera IPs and indices (`IP = "192.168.1.225"` and similar) are hardcoded per-script to
  whatever this arm's network setup actually is. Change them at the top of each file.
- `lerobot_recordings/`, `videos/`, `trajectories/`, `phase0_logs/`, and the other data
  folders these scripts write to are gitignored — they're recorded data, not something
  that belongs in version control here.
