# xArm7 + SmolVLA pick-and-place

A real-robot pick-and-place pipeline: teach a trajectory by hand, record demonstrations,
fine-tune a VLA policy, then run it closed-loop on a physical [UFACTORY xArm7](https://www.ufactory.cc/).
Built on top of [LeRobot](https://github.com/huggingface/lerobot).

**Task:** pick up an orange ball (or a toy, depending on the checkpoint) and place it in a
cyan bowl.

```mermaid
flowchart LR
    A["teach/\nhand-guide + log"] --> B["record/\nautonomous replay + dataset"]
    B --> C["lerobot-train\n(fine-tune SmolVLA / pi0.5)"]
    C --> D["deploy/\nclosed-loop on the real arm"]
```

## Hardware

| Part | Role | Link |
|---|---|---|
| UFACTORY xArm7 | 7-DoF arm | [ufactory.cc](https://www.ufactory.cc/) |
| UFACTORY xArm Gripper G2 | end effector | [product page](https://www.ufactory.cc/product-page/ufactory-xarm-gripper) |
| Intel RealSense D435i | wrist camera | [product page](https://www.intelrealsense.com/depth-camera-d435i/) |
| Logitech C922 Pro | side camera | [product page](https://www.logitech.com/en-us/shop/p/c922-pro-stream-webcam) |
| Camera stand | mounts the side camera | custom, 3D-printed — [OnShape CAD](https://cad.onshape.com/documents/08ddaa4503ade79ff56d761a/w/599179c41f8c3597267183df/e/d36d8a123203ec2ba4d51210) |
| GPU | policy training + inference | mobile RTX 3060, 6GB VRAM |

**Camera positioning:** the RealSense is arm-mounted at the wrist, so its view moves with
the end effector and stays close on the object during approach/grasp. The C922 is fixed on
the 3D-printed stand for a static third-person view of the whole workspace (arm, ball, and
bowl all in frame). Both streams are synchronized with arm joint state/action at 30 fps
into a single LeRobot dataset.

A fully rigged CAD model of the arm (see below) lives in the [OnShape document](https://cad.onshape.com/documents/08ddaa4503ade79ff56d761a/w/599179c41f8c3597267183df/e/d36d8a123203ec2ba4d51210)
linked above.

<!-- TODO: drop the rigged-CAD screenshot at docs/images/rigged_cad.png, then uncomment:
![Rigged xArm7 CAD model](docs/images/rigged_cad.png)
-->

## Repo layout

```
xarm_pipeline/
├── teach/            phase 1 — hand-guide the arm, log the trajectory
│   └── teach_trajectory.py
├── record/           phase 2 — autonomous replay + dataset recording
│   ├── replay_record.py
│   ├── record_xarm_lerobot.py   (camera/dataset plumbing, shared)
│   └── record_kinesthetic.py    (legacy: hand-guide + record in one pass)
├── deploy/           phase 3 — closed-loop policy on the real arm
│   ├── deploy.py                (SmolVLA)
│   ├── deploy_pi05.py           (pi0.5, sibling script)
│   └── xarm_slow_deploy.py      (experimental, unfinished)
├── analysis/         tuning: read back the per-tick deploy logs
│   ├── analyze_phase0.py
│   └── plot_phase0.py
└── diagnostics/      standalone hardware checks
    ├── check_arm_mode.py
    └── probe_workspace.py

recolor_experiment/   side project: does the policy survive a recolored object?
```

## The pipeline

1. **Teach** — `python xarm_pipeline/teach/teach_trajectory.py` puts the arm into
   gravity-compensated freedrive and logs the joint trajectory as you hand-guide it.
2. **Record** — `python xarm_pipeline/record/replay_record.py` replays the taught
   trajectory autonomously, recording both cameras and arm state/action into a LeRobot
   v3.0 dataset.
3. **Train** — fine-tune on the recorded dataset (see below).
4. **Deploy** — `python xarm_pipeline/deploy/deploy.py` runs the trained checkpoint
   closed-loop: rate limiting, gripper debounce, workspace bounds, joint-limit clamping,
   and async inference so the ~500ms policy call overlaps with continued motion.

**This moves a real robot arm.** Keep a hand near the e-stop, especially the first run of
a new trajectory or checkpoint. `deploy.py`'s safety nets (workspace box, joint clamping,
collision sensitivity) are tuned for this arm's setup — check them before trusting them on
different hardware.

## Trajectory & motion smoothing

Raw per-tick policy output is jittery — `deploy.py` reshapes it into a safe, smooth motion
before it ever reaches the arm controller:

- **Startup ramp** — the first `ramp_seconds` (5s default) scale the max step size from
  25% to 100%, so a bad first prediction can't produce a violent motion.
- **Per-tick step clamp** — every commanded joint delta is capped at `max_step_deg`,
  independent of anything else below.
- **Slew-rate limiter** (optional) — two-stage clamp on the commanded target stream:
  bounds velocity relative to the last target, then bounds how fast that velocity itself
  can change (acceleration), both as fractions of the arm's own reported joint limits.
- **Critically-damped reference filter** — a second-order (ζ=1.0) filter smooths the
  target stream with the fastest possible settling and no overshoot, at the cost of a
  small amount of added latency (~310ms at the default 2Hz cutoff).
- **Action chunking + temporal ensembling** — three selectable strategies
  (`open_loop_full_chunk`, `execute_k_replan`, `temporal_ensemble`) for consuming the
  policy's predicted action chunks; `temporal_ensemble` blends overlapping chunk
  predictions with exponentially-decaying weights (ACT-style, [arXiv:2304.13705](https://arxiv.org/abs/2304.13705))
  instead of switching chunks abruptly.
- **Async inference** (default on) — policy calls run on a background thread so the
  ~450-580ms inference cost overlaps with continued motion instead of freezing the arm
  between replans.
- **Gripper debounce + dither watchdog** — the gripper channel is debounced against
  noise, and a watchdog forces the gripper closed if the end effector stalls in place for
  too long near a grasp (catches the policy "getting stuck" mid-close).

## Training

The recommended checkpoint, [zwonzis/smolvla-xarm7-pick-orange-ball-large](https://huggingface.co/zwonzis/smolvla-xarm7-pick-orange-ball-large),
was fine-tuned from `lerobot/smolvla_base` on [zwonzis/xarm7-pick-orange-ball-v2](https://huggingface.co/datasets/zwonzis/xarm7-pick-orange-ball-v2)
(122 episodes, 84,520 frames @ 30fps):

```bash
lerobot-train \
  --dataset.repo_id=zwonzis/xarm7-pick-orange-ball-v2 \
  --policy.path=lerobot/smolvla_base \
  --policy.repo_id=zwonzis/smolvla-xarm7-pick-orange-ball-large \
  --output_dir=outputs/train/smolvla-xarm7-pick-orange-ball-large \
  --job_name=lerobot_training \
  --policy.device=cuda \
  --steps=40000 \
  --batch_size=64 \
  --optimizer.lr=1e-4 \
  --seed=1000 \
  --wandb.enable=true
```

Point `deploy.py`'s `policy` config field at this checkpoint to run it as-is.

## The recolor experiment

Does a policy trained on an orange ball still work if the ball is green, or an apple, or
something else entirely? `recolor_experiment/` tests this two ways: an HSV hue-shift on
the ball region (`recolor.py`), and SAM2 video segmentation for the same job
(`sam2_track_ball.py` / `sam2_extract_episode.py`), which holds up better under occlusion
and lighting changes. `replace_apple.py` goes further and swaps in a differently-shaped
object. Full write-up, HSV bounds, and coverage numbers: `recolor_experiment/findings.md`.

Needs Meta's [SAM 2](https://github.com/facebookresearch/segment-anything-2) cloned
locally — see setup below.

## Setup

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

`lerobot` and `sam2` are separate upstream projects, not vendored here — clone and install
both editable into the same environment:

```bash
git clone https://github.com/huggingface/lerobot
uv pip install -e ./lerobot

git clone https://github.com/facebookresearch/segment-anything-2 sam2_repo
uv pip install -e ./sam2_repo   # skip if you're not touching recolor_experiment
```

Live camera capture (`record_xarm_lerobot.py`) needs `pyrealsense2` for the RealSense, and
on Windows, `pygrabber` to select the side camera by name:

```bash
uv sync --extra cameras
```

Run everything from the repo root — scripts write recordings/trajectories/logs relative
to the current working directory.

## Notes

- Camera IPs (`ip = "192.168.1.225"`) are hardcoded per-script to this arm's network setup
  — change them at the top of the relevant file.
- Recorded data and run logs (`lerobot_recordings/`, `videos/`, `trajectories/`,
  `phase0_logs/`, `debug_frames/`, etc.) are gitignored — they're generated, not source.
