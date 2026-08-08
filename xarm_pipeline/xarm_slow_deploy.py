"""
xArm7 + SmolVLA slow-deployment bridge.

Two modes:
    python xarm_slow_deploy.py --preflight      # no robot motion, run this tonight
    python xarm_slow_deploy.py --check-robot    # connects, sets safety caps, no motion

The SafeXArmBridge class is what you wire into your robot wrapper's send_action().

Action layout (confirmed from meta/stats.json):
    a[0:7]  J1..J7 target angles, RADIANS, absolute
    a[7]    gripper, xArm units 0 (closed) .. 850 (open), effectively binary
"""

import argparse
import math
import time

import numpy as np

# ----------------------------------------------------------------------------
# Tuning. Read the comments before changing anything.
# ----------------------------------------------------------------------------

ROBOT_IP = "192.168.1.213"          # <-- yours

FPS = 10.0                           # control loop rate (demos were 30) -> 3x slower
SLOWDOWN = 30.0 / FPS

# Joint speed. NOTE: xArm SDK interprets `speed` as rad/s when is_radian=True
# and deg/s when is_radian=False. We command radians, so these are rad/s.
#
# Rather than a fixed cap, speed is computed per tick to exactly fill the
# control interval: speed = max|delta| / dt. A fixed cap either lags on fast
# moves (breaks state/action consistency) or finishes early and stutters.
# SPEED_MAX is the safety ceiling, from measured p99 (50.9 deg/s at 30 fps)
# divided by the slowdown factor, +30% headroom.
SPEED_MAX = 0.385                    # rad/s  (~22 deg/s)
SPEED_MIN = 0.02                     # rad/s  floor, avoids speed=0 commands
JOINT_MVACC = 2.0                    # rad/s^2

# Per-tick delta clamp, radians per joint. Catches a bad chunk asking for a
# huge jump. 4 deg is ~2.3x the p99 per-frame delta (1.7 deg) -- generous
# enough not to fight normal motion, tight enough to stop a bad chunk.
# Do NOT set this from percentile(d, 99.9): that percentile is contaminated
# by cross-episode diffs unless you mask episode boundaries.
MAX_DELTA = np.deg2rad(4.0)

# Gripper thresholding. Actions are bimodal {0, 850}; hysteresis stops chatter.
GRIP_OPEN, GRIP_CLOSED = 850, 0
GRIP_HI, GRIP_LO = 550, 300          # >HI -> open, <LO -> close, else hold

# Joint limits straight from your dataset, with a small margin. Anything the
# policy asks for outside this was never seen in training.
DATA_MIN = np.array([-5.024, -0.932, -2.241, -0.052, -0.946, -0.656, -1.490])
DATA_MAX = np.array([-1.247, 1.719, 1.366, 3.057, 1.802, 2.932, 0.473])
MARGIN = np.deg2rad(5.0)


# ----------------------------------------------------------------------------
# Observation sanitation -- fixes the -1.0 gripper sentinel in your dataset
# ----------------------------------------------------------------------------

def sanitize_state(joints_rad, grip_pos):
    """Clamp raw robot reads into the range the policy's normalizer expects."""
    j = np.clip(np.asarray(joints_rad, dtype=np.float32),
                DATA_MIN - MARGIN, DATA_MAX + MARGIN)
    # SDK returns -1 on a failed gripper read; that value IS in your training
    # data and normalizes to ~-8.5 sigma. Never forward it.
    g = float(grip_pos)
    if not (0.0 <= g <= 850.0) or math.isnan(g):
        g = sanitize_state.last_grip
    sanitize_state.last_grip = g
    return np.concatenate([j, [g]]).astype(np.float32)


sanitize_state.last_grip = 840.0     # median observed gripper state


# ----------------------------------------------------------------------------
# The bridge
# ----------------------------------------------------------------------------

class SafeXArmBridge:
    def __init__(self, ip=ROBOT_IP, dry_run=False):
        from xarm.wrapper import XArmAPI
        self.dry_run = dry_run
        self.arm = XArmAPI(ip)
        self.grip_state = GRIP_OPEN
        self.n_clamped = 0
        self._setup()

    def _setup(self):
        a = self.arm
        a.clean_error()
        a.clean_warn()
        a.motion_enable(enable=True)

        # Mode 0 = position mode with controller-side interpolation. This is the
        # correct mode for a 10 Hz command stream. Mode 1 (servoj) expects
        # 100-250 Hz and will fault or stutter badly at 10 Hz.
        a.set_mode(0)
        a.set_state(0)

        # --- firmware-enforced safety envelope; survives any bug in this file
        a.set_collision_sensitivity(4)          # 0..5, higher = trips sooner
        a.set_self_collision_detection(True)
        a.set_collision_rebound(True)
        a.set_reduced_max_joint_speed(15)       # deg/s here (reduced-mode API)
        a.set_reduced_max_tcp_speed(80)         # mm/s
        # [x_max, x_min, y_max, y_min, z_max, z_min] in mm -- MEASURE YOUR TABLE
        a.set_reduced_tcp_boundary([700, -700, 700, -700, 700, 10])
        a.set_reduced_mode(True)

        a.set_gripper_enable(True)
        a.set_gripper_mode(0)
        a.set_gripper_speed(2000)               # 1000..5000

        print(f"[bridge] ready. mode=0 reduced=ON fps={FPS:g} "
              f"speed<={SPEED_MAX} rad/s ({np.rad2deg(SPEED_MAX):.1f} deg/s) "
              f"delta<={np.rad2deg(MAX_DELTA):.1f} deg/tick")

    # ---- observation side -------------------------------------------------

    def read_state(self):
        code_j, joints = self.arm.get_servo_angle(is_radian=True)
        code_g, grip = self.arm.get_gripper_position()
        if code_j != 0:
            raise RuntimeError(f"get_servo_angle failed: {code_j}")
        if code_g != 0:
            grip = sanitize_state.last_grip
        return sanitize_state(joints[:7], grip)

    # ---- action side ------------------------------------------------------

    def send_action(self, action):
        """action: np.array shape (8,), joints in RADIANS, gripper 0..850."""
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        assert a.shape[0] == 8, f"expected 8 dims, got {a.shape[0]}"

        target = a[:7].copy()
        raw_grip = a[7]

        # 1. reject anything outside the training distribution
        clipped = np.clip(target, DATA_MIN - MARGIN, DATA_MAX + MARGIN)
        if not np.allclose(clipped, target, atol=1e-4):
            self.n_clamped += 1
            print(f"[warn] joint target outside data range, clamped "
                  f"(count={self.n_clamped})")
        target = clipped

        # 2. rate-limit relative to where the arm actually is
        cur = self.read_state()[:7].astype(np.float64)
        delta = np.clip(target - cur, -MAX_DELTA, MAX_DELTA)
        target = cur + delta

        # 3. joints -- radians, so `speed` is rad/s. Speed is sized to cover
        #    this tick's largest joint delta in exactly one control interval:
        #    fast moves don't lag, small moves don't sprint-and-wait.
        dt = 1.0 / FPS
        speed = float(np.clip(np.abs(delta).max() / dt, SPEED_MIN, SPEED_MAX))
        if not self.dry_run:
            code = self.arm.set_servo_angle(
                angle=target.tolist(), is_radian=True,
                speed=speed, mvacc=JOINT_MVACC, wait=False,
            )
            if code != 0:
                raise RuntimeError(f"set_servo_angle failed: {code}")

        # 4. gripper -- NOT interpolated, NOT rate-limited. Threshold with
        #    hysteresis. Interpolating this channel produces a half-grip that
        #    never holds the ball.
        want = self.grip_state
        if raw_grip > GRIP_HI:
            want = GRIP_OPEN
        elif raw_grip < GRIP_LO:
            want = GRIP_CLOSED
        if want != self.grip_state:
            self.grip_state = want
            if not self.dry_run:
                self.arm.set_gripper_position(want, wait=False)

        return np.concatenate([target, [self.grip_state]])

    def goto_start(self, pose_rad, speed=0.1):
        """Move slowly to the demo start pose. Call before the policy runs."""
        print(f"[bridge] moving to start pose "
              f"{np.rad2deg(pose_rad[:7]).round(1).tolist()} deg")
        self.arm.set_servo_angle(angle=list(pose_rad[:7]), is_radian=True,
                                 speed=speed, mvacc=1.0, wait=True)
        self.arm.set_gripper_position(GRIP_OPEN, wait=True)
        self.grip_state = GRIP_OPEN

    def stop(self):
        self.arm.set_state(4)
        self.arm.motion_enable(False)
        self.arm.disconnect()


# ----------------------------------------------------------------------------
# Preflight: run tonight, no robot needed
# ----------------------------------------------------------------------------

def _episode_column(ds):
    """episode_index for every frame, across LeRobot v2/v3 layouts."""
    for getter in (
        lambda: np.asarray(ds.hf_dataset["episode_index"]),
        lambda: np.asarray(ds.hf_dataset.select_columns("episode_index")
                           ["episode_index"]),
        lambda: np.concatenate([
            np.full(int(n), e) for e, n in
            enumerate(ds.meta.episodes["length"])]),
    ):
        try:
            ep = getter()
            if len(ep) == ds.num_frames:
                return ep.astype(np.int64)
        except Exception:
            continue
    raise RuntimeError("could not recover per-frame episode_index")


def preflight(repo_id="zwonzis/xarm7-pick-orange-ball"):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id)
    print(f"\n=== {repo_id}: {ds.num_episodes} eps, {ds.num_frames} frames, "
          f"{ds.fps} fps")
    print("feature keys:", sorted(ds.features.keys()))

    # column read is far faster than ds[i] in a loop
    try:
        acts = np.asarray(ds.hf_dataset["action"], dtype=np.float64)
    except Exception:
        acts = np.stack([ds[i]["action"].numpy() for i in range(len(ds))])
    print(f"action shape {acts.shape}")

    ep = _episode_column(ds)

    # --- velocity, WITH episode boundaries masked out. Without this mask the
    #     55 inter-episode jumps show up as ~2700 deg/s and poison p99.9+.
    d_all = np.abs(np.diff(acts[:, :7], axis=0))
    same_ep = ep[1:] == ep[:-1]
    d = d_all[same_ep]
    print(f"  masked {(~same_ep).sum()} cross-episode diffs "
          f"({len(d)} intra-episode diffs kept)")

    for name, pct in (("p50", 50), ("p95", 95), ("p99", 99),
                      ("p99.9", 99.9), ("max", 100)):
        v = np.percentile(d, pct, axis=0) * ds.fps
        print(f"  {name:>5} joint vel: {np.rad2deg(v).round(1).tolist()} deg/s")

    hard_max = np.rad2deg(d.max()) * ds.fps
    print(f"\n  intra-episode max: {hard_max:.0f} deg/s "
          f"({'PLAUSIBLE' if hard_max < 200 else 'STILL IMPOSSIBLE -> '
             'dropped frames or glitches inside episodes'})")

    p99 = np.percentile(d, 99) * ds.fps
    rec = p99 / SLOWDOWN * 1.3
    print(f"  p99 all joints: {np.rad2deg(p99):.1f} deg/s at {ds.fps} fps")
    print(f"  -> SPEED_MAX for {SLOWDOWN:.0f}x slowdown (+30%): "
          f"{rec:.3f} rad/s ({np.rad2deg(rec):.1f} deg/s)")
    print(f"  -> MAX_DELTA suggestion: "
          f"{np.rad2deg(np.percentile(d, 99)) * 2.3:.1f} deg")

    # --- how much of the data is actually motion? p50 == 0 means the recording
    #     loop was capturing repeated values (stale SDK reads) or you paused a
    #     lot. Either way it lowers your effective demo bandwidth, which makes
    #     a low rollout fps LESS of a distribution shift.
    dup = (d_all[same_ep].max(axis=1) == 0).mean()
    print(f"\n  frames identical to previous: {dup:.1%}")
    print(f"  -> effective motion bandwidth ~{ds.fps * (1 - dup):.1f} Hz "
          f"(vs nominal {ds.fps}); rollout at {FPS:g} Hz is a "
          f"{ds.fps * (1 - dup) / FPS:.1f}x shift, not {SLOWDOWN:.0f}x")

    # --- per-joint activity: a joint with p95 == 0 is effectively frozen
    active = (d > 0).mean(axis=0)
    for j, frac in enumerate(active):
        flag = "  <-- essentially static" if frac < 0.02 else ""
        print(f"  J{j+1} moves in {frac:.1%} of frames{flag}")

    # --- confirm the gripper really is binary
    g = acts[:, 7]
    print(f"\n  gripper: {(g < 50).mean():.1%} closed, {(g > 800).mean():.1%} "
          f"open, {((g >= 50) & (g <= 800)).mean():.1%} intermediate")

    # --- start pose, needed for goto_start()
    first = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
    starts = acts[first]
    med = np.median(starts, axis=0)
    spread = np.rad2deg(starts[:, :7].std(axis=0))
    print(f"\n  start-pose spread across {len(first)} eps (deg): "
          f"{spread.round(1).tolist()}")
    print(f"\n  median episode-0 start pose (deg): "
          f"{np.rad2deg(med[:7]).round(1).tolist()}  grip {med[7]:.0f}")
    print(f"  as radians for goto_start(): {med[:7].round(4).tolist()}")

    # --- what the policy actually expects
    from lerobot.policies.factory import get_policy_class
    import json as _json
    from huggingface_hub import hf_hub_download
    cfg = _json.load(open(hf_hub_download(
        "zwonzis/smolvla-xarm7-pick-orange-ball", "config.json")))
    print("\n=== policy config.json")
    for k in ("chunk_size", "n_action_steps", "n_obs_steps"):
        print(f"  {k}: {cfg.get(k)}")
    print("  input_features:", list(cfg.get("input_features", {}).keys()))
    print("  output_features:", list(cfg.get("output_features", {}).keys()))
    print("  normalization_mapping:", cfg.get("normalization_mapping"))
    print("\n  ^^ if these image keys are NOT observation.images.wrist/side, "
          "you need a rename_map at rollout.")


def check_robot():
    b = SafeXArmBridge(dry_run=True)
    s = b.read_state()
    print(f"joints (deg): {np.rad2deg(s[:7]).round(1).tolist()}")
    print(f"gripper: {s[7]:.0f}")
    print("in-distribution:",
          bool(np.all(s[:7] >= DATA_MIN - MARGIN) and
               np.all(s[:7] <= DATA_MAX + MARGIN)))
    b.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--check-robot", action="store_true")
    args = p.parse_args()
    if args.preflight:
        preflight()
    elif args.check_robot:
        check_robot()
    else:
        p.print_help()