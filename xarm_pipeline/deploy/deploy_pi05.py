"""
pi0.5 -> xArm7 deployment. No LeRobot Robot class needed. Sibling to
deploy.py (the SmolVLA script), not a replacement -- pi0.5 consumes
observations differently enough that it wasn't worth branching one file.

    python xarm_pipeline/deploy/deploy_pi05.py

Ctrl-C stops. Keep a hand on the physical e-stop anyway.

Rate matching, slew limiting, the damped filter, the gripper state machine,
the dither watchdog, and the workspace box reuse deploy.py's hardware-
validated tuning unchanged. Only policy loading and chunking/async-inference
are pi0.5-specific, and those are UNVALIDATED -- no real-hardware sweep has
been run for this checkpoint yet.

Key differences: state is folded into the tokenized text prompt instead of a
separate tensor (openpi convention); the PaliGemma tokenizer is fetched from
the HF Hub on first use, needing internet access unless TOKENIZER_OVERRIDE
points at a pre-downloaded copy; CFG.camera_map uses this repo's raw feature
names, not the SmolVLA checkpoint's renamed keys -- verify against
policy.config.image_features printed at startup before trusting camera input.

Logs to phase0_logs_pi05/ and debug_frames_pi05/, separate from deploy.py's
so runs don't collide. async_inference_enabled runs inference on a
background thread so it overlaps with motion instead of blocking the loop.
"""

import os
import sys

# MUST run before any huggingface_hub/transformers/lerobot import: this deployment machine has no
# internet access once connected to the arm, and from_pretrained() would otherwise fail hard
# instead of using the cache.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# MUST run before any lerobot/transformers import: Windows console stdout (cp1252) can't encode
# the checkmark lerobot prints on a successful checkpoint load; the swallowed UnicodeEncodeError
# silently falls back to RANDOM, UNTRAINED WEIGHTS -- do not remove this fix.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import dataclasses
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from xarm.wrapper import XArmAPI
from lerobot.configs import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy


# --- single config for every parameter in this file -----------------------------
@dataclasses.dataclass
class DeployConfig:
    """Single source of truth for every tunable parameter in this file. Rate
    matching / slew limiting / damped filter / gripper state machine / safety
    fields are policy-agnostic, carried over from deploy.py's hardware-validated
    defaults. Chunking/async-inference and pi0.5-specific fields are unvalidated
    starting points, not tuned answers.

    to_yaml()/from_yaml() lazy-import pyyaml (not a pre-approved dependency).
    """
    # --- connection / policy ---
    ip: str = "192.168.1.225"                 # <-- yours
    policy: str = "zwonzis/pi05-xarm7-colored-lora"  # HF Hub repo ID; PEFT/LoRA adapter over
                                               # lerobot/pi05_base (see setup code below). First run
                                               # downloads the ~9GB base model -- needs internet once.
    task: str = "pick up the orange ball and put it in the cyan bowl"  # checkpoint supports 5 ball
                                               # colors (orange/red/yellow/green/blue); MUST match the
                                               # ball on the table -- folded into the tokenized prompt.
    fps: float = 30.0                         # matches demo recording rate

    # --- motion caps (same xArm7 hardware as deploy.py, unchanged) ---
    speed: float = 1.0             # rad/s joint cap passed to set_servo_angle (is_radian=True -> rad/s)
    mvacc: float = 10.0            # rad/s^2 accel cap passed to set_servo_angle
    max_step_deg: float = 2.5      # max per-tick joint delta from ACTUAL state (not the commanded stream --
                                   # that's the slew limiter's job instead)
    ramp_seconds: float = 5.0      # ease from 25% -> 100% of speed/max_step over this long at startup

    # --- chunking ---
    n_action_steps: int = 50      # == this checkpoint's chunk_size (a hard ceiling, not a tunable
                                   # horizon knob -- the model only ever predicts 50 steps per call).
    chunking_strategy: str = "open_loop_full_chunk"  # open_loop_full_chunk | execute_k_replan | temporal_ensemble
                                                      # -- moot while async_inference_enabled=True below;
                                                      # kept as the fallback for synchronous mode.
    ensemble_m: float = 0.01       # temporal_ensemble only: w_i=exp(-m*i).

    async_inference_enabled: bool = True   # Needed to keep up with pi0.5's per-replan latency against
                                            # a 50-step queue. UNVALIDATED on real hardware -- watch
                                            # inference_latency_s / queue_underrun in the log.
    async_queue_threshold_g: float = 0.9   # g in [0,1]: trigger new inference once queue occupancy
                                            # (remaining/chunk_size) drops below g; raise if the log
                                            # shows queue_underrun.

    # --- pi0.5-specific overrides: None = inherit whatever the finetuning run saved in config.json.
    # See the setup code below for why a bare kwarg to from_pretrained() would NOT apply these.
    dtype_override: Optional[str] = None       # "bfloat16" | "float32" | None
    num_inference_steps_override: Optional[int] = 6  # checkpoint default is 10 flow-matching steps;
                                                       # fewer = faster but coarser actions, unvalidated.
    tokenizer_override: Optional[str] = None   # local PaliGemma tokenizer dir, if this machine can't
                                                # reach the HF Hub for "google/paligemma-3b-pt-224".

    # --- rate matching (same xArm7, unchanged from deploy.py) ---
    arm_mode: int = 6              # 0 (decel-to-stop each call) | 1 (servo motion) | 6 (joint online
                                   # planning, smooths/replans toward each target) | 7 (cartesian online
                                   # planning). 6 is the verified-working mode on this arm.
    joint_jerk_max: Optional[float] = None   # rad/s^3, only used if the installed SDK's set_servo_angle
                                             # actually has a jerk kwarg (checked at runtime).

    # --- limits queried directly from this controller, native radian convention ---
    max_joint_vel: float = 8.0        # rad/s    (~229.2 deg/s)
    max_joint_accel: float = 30.0     # rad/s^2  (~1145.9 deg/s^2)
    max_joint_jerk: float = 300.0     # rad/s^3  (~11459 deg/s^3)
    slew_limit_enabled: bool = False  # OFF by default, matching deploy.py (measured commanded accel
                                      # already exceeded a naive fraction of max_joint_accel).
    vel_limit_fraction: float = 0.4     # slew limiter ceiling = this fraction of max_joint_vel
    accel_limit_fraction: float = 0.4  # slew limiter ceiling = this fraction of max_joint_accel
    damped_filter_enabled: bool = True   # ON by default, matching deploy.py's fix for desk-shaking
                                          # from unsmoothed per-tick policy noise.
    damped_filter_cutoff_hz: float = 2.0  # see CriticallyDampedFilter's docstring for the latency
                                          # tradeoff at this cutoff

    # --- gripper Schmitt-trigger state machine (same physical gripper, unchanged tuning) ---
    gripper_passthrough_enabled: bool = False  # DIAGNOSTIC: bypasses debounce, sends the policy's
                                                # raw gripper value every tick -- risks motor chatter
                                                # on a noisy signal.
    grip_open_value: float = 850.0
    grip_closed_value: float = 0.0
    grip_close_threshold: float = 200.0    # raw value must fall to/below this to count as "wants closed"
    grip_open_threshold: float = 650.0     # raw value must rise to/above this to count as "wants open"
    grip_debounce_steps: int = 4       # consecutive confirming steps required to CLOSE from open
    grip_reopen_debounce_steps: int = 8    # ...required to REOPEN from closed -- stricter on purpose
    grip_min_dwell_open_to_close_s: float = 0.7   # min hold before leaving OPEN; carried over from
                                                    # SmolVLA tuning, unvalidated for this policy.
    grip_min_dwell_closed_to_open_s: float = 3.0   # min hold before leaving CLOSED; won't stop a
                                                    # policy that re-flips its own channel every replan.
    dither_watchdog_enabled: bool = False  # warn-only diagnostic, never overrides the policy on its own
    dither_radius_m: float = 0.03
    dither_seconds: float = 5.0            # warn-print threshold

    grip_force_on_dwell_enabled: bool = False   # OFF by default -- can force a close at a WRONG
                                                 # position if the EE is stationary but misaligned.
    grip_force_on_dwell_seconds: float = 4.0

    grip_close_speed: Optional[float] = 1000.0  # slows gripper close to avoid ejecting a small/round
                                                 # object; unverified, carried over from deploy.py.
                                                 # None skips the call entirely.

    # --- safety ---
    joint_limits_deg: list = dataclasses.field(default_factory=lambda: [
        (-360, 360), (-117, 116), (-360, 360), (-6, 225), (-360, 360), (-97, 180), (-360, 360)])
    # UFactory spec sheet mechanical max -- narrow to match any tighter soft limits set in xArm Studio.
    limit_margin_deg: float = 5.0          # never command a joint within this many degrees of a hard stop
    workspace_box_enabled: bool = False   # OFF by default -- see workspace_box_mm below.
    workspace_box_mm: dict = dataclasses.field(default_factory=lambda: {
        "x": (-700.0, 700.0), "y": (-700.0, 700.0), "z": (10.0, 700.0)})
    # PLACEHOLDER -- MEASURE YOUR TABLE. Run `python probe_workspace.py` for real numbers before enabling.

    home_pose_deg: Optional[list] = None
    # Retreat pose for the workspace/joint-limit-violation abort path, [J1..J7] degrees. None means a
    # violation stops in place instead of retreating.
    retreat_speed: float = 0.1         # rad/s -- deliberately slow for the retreat move
    retreat_mvacc: float = 1.0         # rad/s^2
    abort_on_warn_code: bool = True    # per spec: nonzero warn_code aborts the episode, not just error_code.

    # --- cameras ---
    wrist_cam_index: int = 2   # Intel RealSense D435 RGB stream; DirectShow/MSMF device order isn't
                               # stable across a USB reconnect -- re-verify after any camera unplug.
    side_cam_index: int = 1    # c922 Pro Stream Webcam (index 0 is the D435's depth endpoint, unusable)
    cam_res: dict = dataclasses.field(default_factory=lambda: {"wrist": (640, 480), "side": (640, 360)})
    camera_map: dict = dataclasses.field(default_factory=lambda: {
        "side": "observation.images.side", "wrist": "observation.images.wrist"})
    # Raw LeRobotDataset feature names, not the SmolVLA checkpoint's renamed keys -- the finetuning
    # run's own rename_map is applied automatically. Setup code prints image_features and warns on a
    # mismatch; verify against that before trusting camera input.

    # --- logging (separate directory from deploy.py's phase0_logs so runs don't collide) ---
    log_enabled: bool = True
    log_dir: str = "phase0_logs_pi05"
    save_debug_images: bool = False   # per-tick cv2.imwrite of both cams -- blocking I/O; flip on to
                                      # check for a camera-identity mix-up.
    verbose_print: bool = False       # per-tick console print -- same reasoning, it's all in the log

    save_debug_frames_periodic: bool = True   # non-overwriting timestamped snapshot pair every
                                               # debug_frames_interval_s, for replaying an incident later.
    debug_frames_interval_s: float = 2.0
    debug_frames_dir: str = "debug_frames_pi05"

    def to_json(self, path):
        Path(path).write_text(json.dumps(dataclasses.asdict(self), indent=2))

    @classmethod
    def from_json(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def to_yaml(self, path):
        import yaml  # not a pre-approved dependency -- only imported if you actually call this
        Path(path).write_text(yaml.safe_dump(dataclasses.asdict(self), sort_keys=False))

    @classmethod
    def from_yaml(cls, path):
        import yaml
        return cls(**yaml.safe_load(Path(path).read_text()))


CFG = DeployConfig()

# --- config (bare names below are what the rest of this file actually references;
#              every value traces back to the single CFG object above) -----------
POLICY = CFG.policy
TASK = CFG.task
IP = CFG.ip
FPS = CFG.fps
SPEED = CFG.speed
MVACC = CFG.mvacc
MAX_STEP = np.deg2rad(CFG.max_step_deg)
RAMP_SECONDS = CFG.ramp_seconds
N_ACTION_STEPS = CFG.n_action_steps
CHUNKING_STRATEGY = CFG.chunking_strategy
ENSEMBLE_M = CFG.ensemble_m
ASYNC_INFERENCE_ENABLED = CFG.async_inference_enabled
ASYNC_QUEUE_THRESHOLD_G = CFG.async_queue_threshold_g
DTYPE_OVERRIDE = CFG.dtype_override
NUM_INFERENCE_STEPS_OVERRIDE = CFG.num_inference_steps_override
TOKENIZER_OVERRIDE = CFG.tokenizer_override
ARM_MODE = CFG.arm_mode
MAX_JOINT_VEL = CFG.max_joint_vel
MAX_JOINT_ACCEL = CFG.max_joint_accel
MAX_JOINT_JERK = CFG.max_joint_jerk
JOINT_JERK_MAX = CFG.joint_jerk_max
WRIST_CAM, SIDE_CAM = CFG.wrist_cam_index, CFG.side_cam_index
DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV == "cuda":
    # Fixed input shapes every call -- lets cuDNN autotune once instead of per-call. The warm-up
    # call in setup (below) absorbs the autotuning cost instead of the first real replan.
    torch.backends.cudnn.benchmark = True

GRIP_OPEN_VALUE, GRIP_CLOSED_VALUE = CFG.grip_open_value, CFG.grip_closed_value
GRIPPER_PASSTHROUGH_ENABLED = CFG.gripper_passthrough_enabled
GRIP_CLOSE_THRESHOLD = CFG.grip_close_threshold
GRIP_OPEN_THRESHOLD = CFG.grip_open_threshold
GRIP_DEBOUNCE_STEPS = CFG.grip_debounce_steps
GRIP_REOPEN_DEBOUNCE_STEPS = CFG.grip_reopen_debounce_steps
GRIP_MIN_DWELL_OPEN_TO_CLOSE_S = CFG.grip_min_dwell_open_to_close_s
GRIP_MIN_DWELL_CLOSED_TO_OPEN_S = CFG.grip_min_dwell_closed_to_open_s

DITHER_WATCHDOG_ENABLED = CFG.dither_watchdog_enabled
DITHER_RADIUS_M = CFG.dither_radius_m
DITHER_SECONDS = CFG.dither_seconds
GRIP_FORCE_ON_DWELL_ENABLED = CFG.grip_force_on_dwell_enabled
GRIP_FORCE_ON_DWELL_SECONDS = CFG.grip_force_on_dwell_seconds
GRIP_CLOSE_SPEED = CFG.grip_close_speed

MAP = CFG.camera_map

JOINT_LIMITS_DEG = CFG.joint_limits_deg
LIMIT_MARGIN_DEG = CFG.limit_margin_deg
JOINT_LIMITS = np.deg2rad(np.array([[lo + LIMIT_MARGIN_DEG, hi - LIMIT_MARGIN_DEG]
                                     for lo, hi in JOINT_LIMITS_DEG]))

SLEW_LIMIT_ENABLED = CFG.slew_limit_enabled
VEL_LIMIT_FRACTION = CFG.vel_limit_fraction
ACCEL_LIMIT_FRACTION = CFG.accel_limit_fraction

DAMPED_FILTER_ENABLED = CFG.damped_filter_enabled
DAMPED_FILTER_CUTOFF_HZ = CFG.damped_filter_cutoff_hz

WORKSPACE_BOX_ENABLED = CFG.workspace_box_enabled
WORKSPACE_BOX_MM = CFG.workspace_box_mm
HOME_POSE_DEG = CFG.home_pose_deg
RETREAT_SPEED = CFG.retreat_speed
RETREAT_MVACC = CFG.retreat_mvacc
ABORT_ON_WARN_CODE = CFG.abort_on_warn_code


# --- logging config -------------------------------------------------------------
@dataclasses.dataclass
class LogConfig:
    enabled: bool = True
    out_dir: Path = Path("phase0_logs_pi05")
    save_debug_images: bool = False
    verbose_print: bool = False
    save_debug_frames_periodic: bool = False
    debug_frames_interval_s: float = 2.0
    debug_frames_dir: Path = Path("debug_frames_pi05")


LOG = LogConfig(enabled=CFG.log_enabled, out_dir=Path(CFG.log_dir),
                 save_debug_images=CFG.save_debug_images, verbose_print=CFG.verbose_print,
                 save_debug_frames_periodic=CFG.save_debug_frames_periodic,
                 debug_frames_interval_s=CFG.debug_frames_interval_s,
                 debug_frames_dir=Path(CFG.debug_frames_dir))


# --- chunk handling (policy-agnostic -- unchanged from deploy.py) ---------------
@dataclasses.dataclass
class ChunkConfig:
    strategy: str = CHUNKING_STRATEGY   # open_loop_full_chunk | execute_k_replan | temporal_ensemble
    n_action_steps: int = N_ACTION_STEPS
    ensemble_m: float = ENSEMBLE_M


class ChunkTemporalEnsembler:
    """ACT-style temporal ensembling (arXiv:2304.13705, Algorithm 2): where two
    chunks' predictions overlap for the same future absolute control step, blend
    them with weights w_i = exp(-m * i), i = 0 for the OLDER chunk's contribution
    to that step, 1 for the next-oldest, etc. (a positive m favors older
    predictions, matching the paper's finding).

    Unlike ACT's per-tick replanning, a new chunk here only arrives once per
    replan (every n_action_steps ticks). Overlap between consecutive chunks is
    therefore exactly chunk_size - n_action_steps, and at most two chunks ever
    contribute to a given step (rather than up to chunk_size chunks in ACT's
    per-tick version).

    Blending happens in real-world (postprocessed) units, not normalized ones:
    every normalization mode this repo supports is an affine transform, so
    weighted-averaging commutes with it exactly, and real-world units are the
    space MAX_STEP / joint limits / the gripper threshold already operate in.

    EXCEPT the gripper dimension (passthrough_idx): that's a binary open/closed
    decision, not a continuous quantity, so averaging an "open" chunk with a
    "closed" chunk is meaningless -- the blend lands in the middle of the
    hysteresis dead-band GripperStateMachine's debounce is designed to reject.
    passthrough_idx skips blending for that one dim and uses the newest
    chunk's own (unblended) value instead.

    Newest-chunk-wins for the gripper dim is deliberate, not a default by
    omission: deferring to the OLDER of two disagreeing chunks was tried on
    the SmolVLA deployment and made gripping worse (it kept stale
    premature-close predictions alive).
    """

    def __init__(self, m: float, passthrough_idx: int | None = None):
        self.m = m
        self.passthrough_idx = passthrough_idx
        self.reset()

    def reset(self):
        self._pending: dict[int, list[np.ndarray]] = {}  # abs_step -> contributions, oldest first

    def add_chunk(self, actions: np.ndarray, start_abs_step: int):
        """actions: (chunk_size, action_dim), real-world units, for absolute
        steps [start_abs_step, start_abs_step + chunk_size)."""
        for i in range(actions.shape[0]):
            self._pending.setdefault(start_abs_step + i, []).append(actions[i])

    def pop(self, abs_step: int) -> np.ndarray:
        contributions = self._pending.pop(abs_step, None)
        if not contributions:
            raise RuntimeError(f"no prediction available for absolute step {abs_step}")
        weights = np.exp(-self.m * np.arange(len(contributions)))
        weights /= weights.sum()
        blended = np.tensordot(weights, np.stack(contributions), axes=1)
        if self.passthrough_idx is not None:
            # contributions is oldest-first (see add_chunk), so [-1] is the newest chunk's
            # own prediction for this abs_step -- no cross-chunk averaging for this dim.
            blended[self.passthrough_idx] = contributions[-1][self.passthrough_idx]
        for k in [k for k in self._pending if k < abs_step]:  # steps we've passed can't be popped again
            del self._pending[k]
        return blended

    def horizon_remaining(self, abs_step: int) -> int:
        """How many steps from abs_step onward (inclusive) have at least one queued
        prediction. Used by AsyncActionChunker as the single source of truth for queue
        occupancy, instead of separately-tracked bookkeeping that could drift out of
        sync with what's actually pending."""
        if not self._pending:
            return 0
        return max(self._pending) - abs_step + 1


class ActionChunker:
    """Owns action-chunk production and consumption for all three chunking
    strategies. Bypasses PI05Policy.select_action()'s internal queue -- that
    method truncates every predicted chunk to config.n_action_steps and discards
    the rest, which is exactly the tail temporal_ensemble needs for chunk-boundary
    blending. Calls the public predict_action_chunk() instead, which always
    returns the full chunk_size prediction. Neither the policy weights nor the
    normalization stats are touched by any of this.

    NOTE: predict_action_chunk() is only called on replan ticks, not every tick,
    so it only ever sees the observation from the moment of each replan. That's
    exactly equivalent to the old select_action()-based path for a checkpoint
    with n_obs_steps=1 (pi0.5's default -- no observation history to miss). It
    would NOT be equivalent for a checkpoint trained with n_obs_steps > 1.
    """

    def __init__(self, policy, postprocessor, chunk_size: int, cfg: ChunkConfig):
        if cfg.strategy == "temporal_ensemble" and cfg.n_action_steps >= chunk_size:
            print(f"[chunker] WARNING: temporal_ensemble with n_action_steps={cfg.n_action_steps} "
                  f">= chunk_size={chunk_size} has zero overlap to blend -- this run is "
                  f"behaviorally identical to open_loop_full_chunk.")
        if cfg.strategy == "execute_k_replan" and cfg.n_action_steps >= chunk_size:
            print(f"[chunker] WARNING: execute_k_replan with n_action_steps={cfg.n_action_steps} "
                  f">= chunk_size={chunk_size} -- full[:n_action_steps] silently returns the whole "
                  f"chunk, so this run is behaviorally identical to open_loop_full_chunk, NOT a test "
                  f"of a longer partial horizon.")
        self.policy = policy
        self.postprocessor = postprocessor
        self.chunk_size = chunk_size
        self.cfg = cfg
        self._queue: list[np.ndarray] = []      # open_loop_full_chunk / execute_k_replan
        self._ensembler = ChunkTemporalEnsembler(cfg.ensemble_m, passthrough_idx=7) \
            if cfg.strategy == "temporal_ensemble" else None  # idx 7 = gripper, see class docstring
        self._abs_step = 0
        self._chunk_id = -1
        self._chunk_action_index = -1
        self._verified_postprocessor_broadcast = False

    def _predict_full_chunk(self, batch) -> np.ndarray:
        with torch.inference_mode():  # stricter/faster than no_grad() for pure inference: also skips
                                       # version-counter bookkeeping no_grad() still does. Safe here --
                                       # nothing downstream needs autograd or in-place-tracked tensors.
            raw = self.policy.predict_action_chunk(batch)          # (1, chunk_size, action_dim), normalized
        actions = self.postprocessor(raw).squeeze(0).cpu().numpy()  # (chunk_size, action_dim), real-world units
        if not self._verified_postprocessor_broadcast:
            self._verified_postprocessor_broadcast = True
            single = self.postprocessor(raw[:, :1, :]).squeeze(0).squeeze(0).cpu().numpy()
            if not np.allclose(single, actions[0], atol=1e-4):
                print(f"[chunker] WARNING: postprocessing the full chunk at once does not match "
                      f"postprocessing step 0 alone (max diff {np.abs(single - actions[0]).max():.4g}). "
                      f"The postprocessor may not broadcast the way this code assumes -- check "
                      f"processor_pi05.py before trusting any chunk here.")
        return actions

    def needs_new_chunk(self) -> bool:
        if self.cfg.strategy == "temporal_ensemble":
            return self._abs_step % self.cfg.n_action_steps == 0
        return len(self._queue) == 0

    def step(self, batch) -> tuple[np.ndarray, bool, int, int, float]:
        """Returns (action, is_new_chunk, chunk_id, chunk_action_index, inference_latency_s)."""
        is_new_chunk = self.needs_new_chunk()
        inference_latency_s = 0.0
        if is_new_chunk:
            self._chunk_id += 1
            self._chunk_action_index = 0
            t0 = time.perf_counter()
            full = self._predict_full_chunk(batch)
            inference_latency_s = time.perf_counter() - t0
            if self.cfg.strategy == "open_loop_full_chunk":
                self._queue = list(full)
            elif self.cfg.strategy == "execute_k_replan":
                self._queue = list(full[: self.cfg.n_action_steps])
            else:  # temporal_ensemble
                self._ensembler.add_chunk(full, self._abs_step)
        else:
            self._chunk_action_index += 1

        action = self._ensembler.pop(self._abs_step) if self.cfg.strategy == "temporal_ensemble" \
            else self._queue.pop(0)

        self._abs_step += 1
        return action, is_new_chunk, self._chunk_id, self._chunk_action_index, inference_latency_s


class AsyncActionChunker:
    """Asynchronous inference (arXiv async-inference paper): decouples action
    EXECUTION (popping one action per control tick, never blocking) from action
    PREDICTION (running predict_action_chunk() on a background thread), so
    per-replan inference latency overlaps with continued execution from the
    existing queue instead of freezing the control loop for it.

    Simplified from the paper's literal PolicyServer/RobotClient network split:
    inference already runs on this machine's own GPU (confirmed CUDA), so a
    single background thread within this process plays the PolicyServer role --
    same decoupling, no networking.

    Aggregation of a newly-arrived chunk with whatever's still queued reuses
    ChunkTemporalEnsembler (same overlap-blending math as the temporal_ensemble
    strategy). The paper leaves its aggregation function f() abstract;
    overlap-weighted blending is a concrete choice already built and unit-tested
    here.

    Only one inference is ever in flight at a time, matching the paper. If the
    queue ever runs dry before that computation finishes (possible if inference
    latency spikes above the buffer g provides -- more likely here than for
    SmolVLA, given pi0.5's larger model and multi-step flow-matching sampling),
    step() blocks on it rather than returning nothing or crashing -- and logs
    that this happened, since it means g (or the measured latency) needs
    attention, not something to silently paper over.
    """

    def __init__(self, policy, postprocessor, chunk_size: int, g: float, ensemble_m: float):
        if not 0.0 <= g <= 1.0:
            raise ValueError(f"async_queue_threshold_g must be in [0, 1], got {g}")
        self.policy = policy
        self.postprocessor = postprocessor
        self.chunk_size = chunk_size
        self.g = g
        self._ensembler = ChunkTemporalEnsembler(ensemble_m, passthrough_idx=7)  # idx 7 = gripper, see class docstring
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._future = None
        self._future_started_at = None
        self._trigger_abs_step = None
        self._abs_step = 0
        self._chunk_id = -1
        self._verified_postprocessor_broadcast = False

    def _infer(self, batch) -> np.ndarray:
        """Runs on the background thread -- batch is already a self-contained tensor dict
        captured on the main thread beforehand, so there's no shared-state access to the
        arm/cameras from here, only GPU compute."""
        with torch.inference_mode():  # stricter/faster than no_grad() for pure inference: also skips
                                       # version-counter bookkeeping no_grad() still does. Safe here --
                                       # nothing downstream needs autograd or in-place-tracked tensors.
            raw = self.policy.predict_action_chunk(batch)
        actions = self.postprocessor(raw).squeeze(0).cpu().numpy()
        if not self._verified_postprocessor_broadcast:
            self._verified_postprocessor_broadcast = True
            single = self.postprocessor(raw[:, :1, :]).squeeze(0).squeeze(0).cpu().numpy()
            if not np.allclose(single, actions[0], atol=1e-4):
                print(f"[async-chunker] WARNING: postprocessing the full chunk at once does not "
                      f"match postprocessing step 0 alone (max diff "
                      f"{np.abs(single - actions[0]).max():.4g}). Check processor_pi05.py.")
        return actions

    def step(self, get_batch_fn) -> tuple[np.ndarray, dict]:
        """get_batch_fn: zero-arg callable that captures a fresh observation (camera reads
        included) and returns a preprocessed, model-ready batch dict. Only called on ticks
        that actually trigger or bootstrap inference -- not every tick -- so cameras aren't
        read for no reason under this mode.

        Returns (action, info) where info has: chunk_triggered, chunk_consumed, queue_underrun,
        inference_latency_s (only meaningful when chunk_consumed), queue_occupancy, chunk_id.
        """
        info = {"chunk_triggered": False, "chunk_consumed": False, "queue_underrun": False,
                "inference_latency_s": 0.0}

        horizon = self._ensembler.horizon_remaining(self._abs_step)

        # Bootstrap: nothing predicted yet at all. Matches the paper's synchronous init
        # ("capture o_0; send to PolicyServer; receive A_0") -- there is no queue to fall
        # back on for the very first action, so this one call is necessarily blocking.
        if horizon == 0 and self._future is None:
            batch = get_batch_fn()
            t0 = time.perf_counter()
            full = self._infer(batch)
            info["inference_latency_s"] = time.perf_counter() - t0
            self._chunk_id += 1
            self._ensembler.add_chunk(full, self._abs_step)
            info["chunk_triggered"] = info["chunk_consumed"] = True
            horizon = self.chunk_size

        # Check on an in-flight background inference.
        if self._future is not None and self._future.done():
            full = self._future.result()   # re-raises any exception from the worker thread
            self._chunk_id += 1
            self._ensembler.add_chunk(full, self._trigger_abs_step)
            info["inference_latency_s"] = time.perf_counter() - self._future_started_at
            info["chunk_consumed"] = True
            self._future = None
            horizon = self._ensembler.horizon_remaining(self._abs_step)

        # Queue underrun: genuinely nothing left, and the in-flight computation (if any)
        # isn't done. Block on it rather than fail -- this is a degraded tick, not a crash,
        # but it means g isn't providing enough buffer against the actual measured latency.
        if horizon == 0 and self._future is not None:
            print(f"[async-chunker] WARNING: queue_underrun at abs_step={self._abs_step} -- "
                  f"blocking on in-flight inference. Consider raising async_queue_threshold_g.")
            full = self._future.result()
            self._chunk_id += 1
            self._ensembler.add_chunk(full, self._trigger_abs_step)
            info["inference_latency_s"] = time.perf_counter() - self._future_started_at
            info["chunk_consumed"] = True
            info["queue_underrun"] = True
            self._future = None
            horizon = self._ensembler.horizon_remaining(self._abs_step)

        occupancy = horizon / self.chunk_size
        info["queue_occupancy"] = occupancy
        if self._future is None and occupancy < self.g:
            batch = get_batch_fn()
            self._trigger_abs_step = self._abs_step
            self._future_started_at = time.perf_counter()
            self._future = self._executor.submit(self._infer, batch)
            info["chunk_triggered"] = True

        action = self._ensembler.pop(self._abs_step)
        self._abs_step += 1
        info["chunk_id"] = self._chunk_id
        return action, info

    def shutdown(self):
        self._executor.shutdown(wait=False, cancel_futures=True)


class EpisodeLogger:
    """Buffers one row per control-loop tick in memory; written out once at
    episode end so logging itself never adds per-tick I/O latency."""

    def __init__(self, cfg: LogConfig, run_meta: dict):
        self.cfg = cfg
        self.run_meta = run_meta
        self.rows: list[dict] = []

    def log(self, **fields):
        if self.cfg.enabled:
            self.rows.append(fields)

    def save(self):
        if not self.cfg.enabled or not self.rows:
            return None
        import pandas as pd

        self.cfg.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = int(time.time())
        df = pd.DataFrame(self.rows)
        path = self.cfg.out_dir / f"episode_{stamp}.parquet"
        try:
            df.to_parquet(path, index=False)
        except Exception as e:
            path = path.with_suffix(".csv")
            df.to_csv(path, index=False)
            print(f"[log] no parquet engine available ({type(e).__name__}); "
                  f"wrote CSV instead: {path}  (pip install pyarrow for parquet)")
        meta_path = path.with_name(path.stem + "_meta.json")
        meta_path.write_text(json.dumps(self.run_meta, indent=2))
        print(f"[log] {len(df)} steps -> {path}  (meta: {meta_path})")
        return path


# --- rate matching (policy-agnostic -- unchanged from deploy.py) ----------------
def verify_arm_mode(arm, mode: int) -> str | None:
    """Set and verify the controller mode, failing loudly instead of silently
    continuing in whatever mode the controller actually ended up in.

    Relies on two things the SDK itself tells us, which are authoritative
    regardless of firmware version: set_mode()'s own return code, and reading
    the mode back from the controller afterward."""
    version = None
    try:
        code, version = arm.get_version()
        if code != 0:
            version = None
    except Exception as e:
        print(f"[phase2] could not query firmware version ({type(e).__name__}: {e})")

    ret = arm.set_mode(mode)
    if ret != 0:
        raise SystemExit(
            f"arm.set_mode({mode}) was rejected by the controller (return code {ret}). "
            f"Detected firmware: {version or 'unknown'}. This usually means the controller "
            f"firmware doesn't support mode {mode} -- check docs.xarm.ufactory.cc for the "
            f"minimum firmware version for joint/cartesian online planning, or update via "
            f"xArm Studio, before using ARM_MODE={mode}. ARM_MODE=0 works on any firmware "
            f"but reintroduces stop/start jerk.")
    arm.set_state(0)

    # Settle-and-retry before declaring a mismatch: some SDK properties are refreshed by a
    # background report thread and can briefly read stale right after a mode/state change.
    actual_mode = getattr(arm, "mode", None)
    settle_checks = [actual_mode]
    for _ in range(5):
        if actual_mode is None or actual_mode == mode:
            break
        time.sleep(0.1)
        actual_mode = getattr(arm, "mode", None)
        settle_checks.append(actual_mode)

    if actual_mode is not None and actual_mode != mode:
        raise SystemExit(
            f"requested mode {mode} but the controller still reports mode {actual_mode} after "
            f"set_state(0) and up to 0.5s of settling (readings over that window: {settle_checks}). "
            f"Detected firmware: {version or 'unknown'}. Things to check: (1) does xArm Studio > "
            f"Settings > Motion actually show mode {mode} taking effect when you set it there directly, "
            f"(2) does this firmware genuinely support mode {mode} (docs.xarm.ufactory.cc), (3) try this "
            f"right after a fresh power-cycle/reconnect, (4) run check_arm_mode.py for a faster, isolated "
            f"repro (no cameras/policy needed).")
    print(f"[phase2] mode {mode} confirmed active (settled after {len(settle_checks) - 1} retries). "
          f"firmware: {version or 'unknown (could not query)'}")
    return version


def _detect_jerk_param_support(arm) -> bool:
    """Best-effort check for a `jerk` kwarg on set_servo_angle, against the
    ACTUAL installed SDK on this machine at runtime."""
    import inspect
    try:
        return "jerk" in inspect.signature(arm.set_servo_angle).parameters
    except (TypeError, ValueError):
        return False


def _set_gripper_speed_if_supported(arm, speed: float | None) -> bool:
    """Best-effort: slow the physical gripper's closing/opening speed. Returns
    False (and prints a warning instead of raising) if the call isn't supported
    or is rejected -- don't let an unverified guess about the SDK crash a real
    run. speed=None skips the call entirely."""
    if speed is None:
        return False
    if not hasattr(arm, "set_gripper_speed"):
        print(f"[gripper] WARNING: this installed xArm SDK has no set_gripper_speed() -- "
              f"could not slow the gripper close (requested speed={speed}). Check "
              f"docs.xarm.ufactory.cc or `dir(arm)` on this machine for the right call.")
        return False
    try:
        ret = arm.set_gripper_speed(speed)
    except Exception as e:
        print(f"[gripper] WARNING: set_gripper_speed({speed}) raised {type(e).__name__}: {e} -- "
              f"gripper will run at whatever speed it was already at.")
        return False
    if ret != 0:
        print(f"[gripper] WARNING: set_gripper_speed({speed}) returned {ret} (non-zero) -- "
              f"may not have taken effect. Verify the valid speed range for your gripper model.")
        return False
    return True


# --- limits and filtering (policy-agnostic -- unchanged from deploy.py) ---------
@dataclasses.dataclass
class SlewConfig:
    enabled: bool = SLEW_LIMIT_ENABLED
    max_vel: float = MAX_JOINT_VEL * VEL_LIMIT_FRACTION       # rad/s
    max_accel: float = MAX_JOINT_ACCEL * ACCEL_LIMIT_FRACTION  # rad/s^2


class SlewRateLimiter:
    """Clamps the COMMANDED TARGET STREAM's per-joint velocity and acceleration to
    configurable fractions of this arm's own reported joint limits. Applied to
    targets, not as a PID on top of the arm: this shapes what we ask for next: the
    arm's own controller still does the actual position tracking. No integral term.

    Two-stage: first bound velocity relative to the last COMMANDED target (not
    actual position -- that's the existing MAX_STEP clamp's job), then bound how
    much that velocity itself is allowed to change (acceleration), integrating
    forward via explicit Euler at the control period.
    """

    def __init__(self, cfg: SlewConfig, dt: float):
        self.cfg = cfg
        self.dt = dt
        self.reset()

    def reset(self):
        self._prev_target: np.ndarray | None = None
        self._prev_vel: np.ndarray | None = None

    def apply(self, target: np.ndarray) -> tuple[np.ndarray, bool, bool]:
        """Returns (clamped_target, vel_clamp_active, accel_clamp_active)."""
        if not self.cfg.enabled:
            return target, False, False
        if self._prev_target is None:
            self._prev_target = target.copy()
            self._prev_vel = np.zeros_like(target)
            return target, False, False

        desired_vel = (target - self._prev_target) / self.dt
        vel_clamp_active = bool(np.any(np.abs(desired_vel) > self.cfg.max_vel))
        vel = np.clip(desired_vel, -self.cfg.max_vel, self.cfg.max_vel)

        desired_accel = (vel - self._prev_vel) / self.dt
        accel_clamp_active = bool(np.any(np.abs(desired_accel) > self.cfg.max_accel))
        accel = np.clip(desired_accel, -self.cfg.max_accel, self.cfg.max_accel)
        vel = self._prev_vel + accel * self.dt

        clamped_target = self._prev_target + vel * self.dt
        self._prev_target = clamped_target
        self._prev_vel = vel
        return clamped_target, vel_clamp_active, accel_clamp_active


@dataclasses.dataclass
class DampedFilterConfig:
    enabled: bool = DAMPED_FILTER_ENABLED
    cutoff_hz: float = DAMPED_FILTER_CUTOFF_HZ


class CriticallyDampedFilter:
    """Second-order critically-damped (zeta=1.0) reference-shaping filter, applied
    to commanded targets after the slew limiter above: fastest possible settling
    with no overshoot. This is a SHAPED REFERENCE, not a correcting controller --
    it runs open-loop on the commanded target stream; the arm's own controller
    still tracks the result.

    Continuous-time model x'' = wn^2*(target - x) - 2*wn*x', integrated with
    explicit Euler at the control period (dt small relative to 1/wn at the
    default cutoff, so this is a reasonable approximation without needing RK4).

    Latency tradeoff: a critically damped 2nd-order system's step response
    reaches 90% of a step change in ~3.89/wn seconds. At the default
    cutoff_hz=2.0 (wn=12.57 rad/s), that's ~310ms of added latency to a step
    input -- a real smoothness/responsiveness tradeoff. Raise cutoff_hz to cut
    lag at the cost of less smoothing.
    """

    def __init__(self, cfg: DampedFilterConfig):
        self.cfg = cfg
        self.wn = 2 * np.pi * cfg.cutoff_hz
        self.reset()

    def reset(self):
        self._pos: np.ndarray | None = None
        self._vel: np.ndarray | None = None

    def apply(self, target: np.ndarray, dt: float) -> np.ndarray:
        if not self.cfg.enabled:
            return target
        if self._pos is None:
            self._pos = target.copy()
            self._vel = np.zeros_like(target)
            return target
        accel = self.wn ** 2 * (target - self._pos) - 2 * self.wn * self._vel
        self._vel = self._vel + accel * dt
        self._pos = self._pos + self._vel * dt
        return self._pos


# --- gripper state machine (policy-agnostic -- unchanged from deploy.py) --------
@dataclasses.dataclass
class GripperConfig:
    open_value: float = GRIP_OPEN_VALUE
    closed_value: float = GRIP_CLOSED_VALUE
    close_threshold: float = GRIP_CLOSE_THRESHOLD
    open_threshold: float = GRIP_OPEN_THRESHOLD
    debounce_steps: int = GRIP_DEBOUNCE_STEPS
    reopen_debounce_steps: int = GRIP_REOPEN_DEBOUNCE_STEPS
    min_dwell_open_to_close_s: float = GRIP_MIN_DWELL_OPEN_TO_CLOSE_S
    min_dwell_closed_to_open_s: float = GRIP_MIN_DWELL_CLOSED_TO_OPEN_S


class GripperStateMachine:
    """Schmitt-trigger hysteresis + debounce + minimum-dwell latch for the binary
    gripper channel. Reopening from closed requires MORE consecutive confirmation
    than closing from open (reopen_debounce_steps vs debounce_steps) -- reopening
    mid-transport is worse than a slightly late initial close, so that asymmetry
    is intentional.
    """

    def __init__(self, cfg: GripperConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.state = "open"       # assume episodes start from an open gripper (goto_start-style)
        self._streak_side: str | None = None
        self._streak_count = 0
        self._last_commit_wall_time: float | None = None

    def _side(self, raw_value: float) -> str | None:
        if raw_value >= self.cfg.open_threshold:
            return "open"
        if raw_value <= self.cfg.close_threshold:
            return "closed"
        return None   # inside the hysteresis band -- neither side confirmed

    def update(self, raw_value: float, wall_time: float) -> tuple[float, bool, dict]:
        """Returns (commanded_value, changed_this_tick, debug_info)."""
        side = self._side(raw_value)

        if side is None or side == self.state:
            self._streak_side = None
            self._streak_count = 0
        elif self._streak_side == side:
            self._streak_count += 1
        else:
            self._streak_side = side
            self._streak_count = 1

        required = self.cfg.debounce_steps if self.state == "open" else self.cfg.reopen_debounce_steps
        min_dwell = (self.cfg.min_dwell_open_to_close_s if self.state == "open"
                     else self.cfg.min_dwell_closed_to_open_s)
        dwell_ok = (self._last_commit_wall_time is None
                    or (wall_time - self._last_commit_wall_time) >= min_dwell)

        changed = False
        if side is not None and side != self.state and self._streak_count >= required and dwell_ok:
            self.state = side
            self._last_commit_wall_time = wall_time
            self._streak_side = None
            self._streak_count = 0
            changed = True

        commanded = self.cfg.open_value if self.state == "open" else self.cfg.closed_value
        debug = {"gripper_side": side, "gripper_streak_count": self._streak_count,
                 "gripper_dwell_ok": dwell_ok, "gripper_required_streak": required}
        return commanded, changed, debug


@dataclasses.dataclass
class DitherWatchdogConfig:
    tracking_enabled: bool = DITHER_WATCHDOG_ENABLED or GRIP_FORCE_ON_DWELL_ENABLED  # either consumer
                                                                                     # needs the same
                                                                                     # underlying dwell
                                                                                     # tracker to run
    warn_enabled: bool = DITHER_WATCHDOG_ENABLED   # print DITHERING_DETECTED specifically
    radius_m: float = DITHER_RADIUS_M
    seconds: float = DITHER_SECONDS


class DitherWatchdog:
    """Tracks how long the end-effector's Cartesian position has stayed within a
    small radius of its last anchor (rebasing the anchor whenever it moves beyond
    that radius or the gripper's COMMITTED state changes). Two independent
    consumers read this:

    - warn_enabled: print a DITHERING_DETECTED diagnostic once elapsed dwell
      exceeds `seconds`, with the raw gripper signal's statistics over that
      window. Never overrides the policy -- diagnostic only.
    - grip_force_on_dwell (in the main loop): uses check()'s returned elapsed
      time directly against its own, longer, threshold to decide whether to
      override the gripper channel. That's a real behavioral override, but it
      lives in the main loop, not here -- this class only ever reports dwell
      time and prints; it never touches the gripper itself.

    check() must be called before GripperStateMachine.update() each tick (it
    only depends on position, not on whether the gripper just changed);
    rebase() must be called after, only when that update() actually committed
    a change, so the dwell window restarts cleanly post-transition instead of
    racing to re-fire immediately.
    """

    def __init__(self, cfg: DitherWatchdogConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self._anchor_pos: np.ndarray | None = None
        self._anchor_wall_time: float | None = None
        self._raw_values: list[float] = []
        self._warned_this_window = False

    def check(self, ee_pos_m: np.ndarray | None, raw_gripper_value: float, wall_time: float) -> float | None:
        """Returns seconds continuously stationary within radius_m of the anchor
        (0.0 right after a rebase), or None if tracking is disabled or position
        is unavailable this tick."""
        if not self.cfg.tracking_enabled or ee_pos_m is None:
            return None
        if self._anchor_pos is None:
            self._rebase(ee_pos_m, raw_gripper_value, wall_time)
            return 0.0

        dist = float(np.linalg.norm(ee_pos_m - self._anchor_pos))
        if dist > self.cfg.radius_m:
            self._rebase(ee_pos_m, raw_gripper_value, wall_time)   # moved away -- not dithering in place
            return 0.0

        self._raw_values.append(raw_gripper_value)
        elapsed = wall_time - self._anchor_wall_time
        if self.cfg.warn_enabled and elapsed >= self.cfg.seconds and not self._warned_this_window:
            vals = np.array(self._raw_values)
            print(f"[gripper] DITHERING_DETECTED: end-effector has stayed within "
                  f"{self.cfg.radius_m * 100:.1f}cm for {elapsed:.1f}s with no gripper state change. "
                  f"raw signal over that window: mean={vals.mean():.0f} std={vals.std():.0f} "
                  f"min={vals.min():.0f} max={vals.max():.0f} n={len(vals)}. Warning only, not overriding.")
            self._warned_this_window = True   # one warning per stationary window, not every tick
        return elapsed

    def rebase(self, ee_pos_m: np.ndarray | None, raw_gripper_value: float, wall_time: float):
        """Call once per tick where GripperStateMachine.update() just committed a
        change, so the dwell window restarts from this new state instead of
        counting time spent in the state that just ended."""
        if ee_pos_m is not None:
            self._rebase(ee_pos_m, raw_gripper_value, wall_time)

    def _rebase(self, ee_pos_m, raw_gripper_value, wall_time):
        self._anchor_pos = ee_pos_m.copy()
        self._anchor_wall_time = wall_time
        self._raw_values = [raw_gripper_value]
        self._warned_this_window = False


# --- setup -------------------------------------------------------------------
# Load the config first rather than passing dtype=/num_inference_steps= straight to
# PI05Policy.from_pretrained(POLICY, ...): a bare kwarg like that is silently discarded in this
# lerobot version (only a cli_overrides draccus arg list is applied). Mutating the loaded dataclass
# directly and passing it back in via config= is the path from_pretrained() actually honors.
_pi05_config = PreTrainedConfig.from_pretrained(POLICY)
if DTYPE_OVERRIDE is not None:
    _pi05_config.dtype = DTYPE_OVERRIDE
if NUM_INFERENCE_STEPS_OVERRIDE is not None:
    _pi05_config.num_inference_steps = NUM_INFERENCE_STEPS_OVERRIDE

if _pi05_config.use_peft:
    # POLICY is a PEFT/LoRA adapter, not a full fine-tune. PI05Policy.from_pretrained() has no
    # PEFT-awareness of its own -- calling it directly on POLICY looks for model.safetensors (a LoRA
    # checkpoint only ships adapter_model.safetensors) and SILENTLY falls back to an untrained random
    # model with no hard error. Replicate make_policy()'s PEFT branch instead: resolve and load the
    # base model (with our dtype/num_inference_steps overrides applied), then wrap it with the adapter.
    try:
        from peft import PeftConfig, PeftModel
    except ImportError as e:
        raise SystemExit(
            f"POLICY ({POLICY}) has use_peft=True in its config but the `peft` package isn't "
            f"installed. Install it with `pip install peft` before running this script."
        ) from e
    _peft_config = PeftConfig.from_pretrained(POLICY)
    _base_path = _peft_config.base_model_name_or_path
    if not _base_path:
        raise SystemExit(
            f"PEFT adapter at {POLICY} has no base_model_name_or_path in its adapter_config.json -- "
            f"can't determine which base checkpoint to load the adapter onto."
        )
    print(f"[pi05] {POLICY} is a PEFT/LoRA adapter; loading base model {_base_path!r} first "
          f"(first run downloads it from the HF Hub -- needs internet access, ~9GB, several minutes)")
    policy = PI05Policy.from_pretrained(_base_path, config=_pi05_config).to(DEV).eval()
    policy = PeftModel.from_pretrained(policy, POLICY, config=_peft_config, is_trainable=False)
    policy = policy.to(DEV).eval()
else:
    policy = PI05Policy.from_pretrained(POLICY, config=_pi05_config).to(DEV).eval()
policy.reset()
# preprocessor normalizes observation.state and tokenizes the task (discretized state folded into
# the prompt); postprocessor un-normalizes actions back to real-world units. Both are loaded from
# this checkpoint's own policy_preprocessor/postprocessor.json, the same pipelines used at
# finetuning time. policy.config.n_action_steps is unused here -- ActionChunker/AsyncActionChunker
# bypass PI05Policy.select_action()'s internal queue for their own replan cadence instead.
preprocessor_overrides = {"device_processor": {"device": DEV}}
if TOKENIZER_OVERRIDE is not None:
    preprocessor_overrides["tokenizer_processor"] = {"tokenizer_name": TOKENIZER_OVERRIDE}

try:
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, pretrained_path=POLICY,
        preprocessor_overrides=preprocessor_overrides,
    )
except Exception as e:
    raise SystemExit(
        f"failed to build pi0.5's pre/post-processors ({type(e).__name__}: {e}). Unlike the SmolVLA "
        f"checkpoint deploy.py targets, pi0.5's tokenizer step needs a PaliGemma tokenizer "
        f"('google/paligemma-3b-pt-224' unless CFG.tokenizer_override is set), fetched from the HF Hub "
        f"the first time it's needed and cached locally after that. If this machine has no internet "
        f"access and no warm HF cache yet: either (1) run this once on a machine with internet access to "
        f"populate the default HF cache, then copy that cache directory over, or (2) pre-download it "
        f"yourself (e.g. `huggingface-cli download google/paligemma-3b-pt-224`) and set "
        f"CFG.tokenizer_override to that local path."
    ) from e

print(f"[pi05] policy image_features: {sorted(policy.config.image_features.keys())}")
# policy.config.image_features lists keys AFTER this checkpoint's own rename_observations_processor
# step runs (e.g. observation.images.side -> observation.images.base_0_rgb) -- CFG.camera_map's
# values are the PRE-rename raw keys get_obs()/build_policy_batch() actually use. Resolve through
# that same rename_map (read from the checkpoint's own file) before comparing, or every correctly
# renamed checkpoint would false-positive as misconfigured.
_pi05_rename_map = {}
_pi05_local_policy_dir = Path(POLICY)
if _pi05_local_policy_dir.exists():
    _pi05_preproc_json_path = _pi05_local_policy_dir / "policy_preprocessor.json"
else:
    # POLICY is a HF Hub repo ID, not a local directory -- fetch the same file via huggingface_hub
    # instead. This hits the local HF cache (already warm from make_pre_post_processors() above),
    # not a fresh download.
    from huggingface_hub import hf_hub_download
    try:
        _pi05_preproc_json_path = Path(hf_hub_download(repo_id=POLICY, filename="policy_preprocessor.json"))
    except Exception:
        _pi05_preproc_json_path = None  # diagnostic-only check -- skip rather than fail the whole run

if _pi05_preproc_json_path is not None and _pi05_preproc_json_path.exists():
    for _step in json.loads(_pi05_preproc_json_path.read_text()).get("steps", []):
        if _step.get("registry_name") == "rename_observations_processor":
            _pi05_rename_map.update(_step.get("config", {}).get("rename_map", {}))

for _cam_name, _feat_key in MAP.items():
    _resolved_key = _pi05_rename_map.get(_feat_key, _feat_key)
    if _resolved_key not in policy.config.image_features:
        _rename_note = f" (renamed to '{_resolved_key}' by this checkpoint's own rename_map)" \
            if _resolved_key != _feat_key else ""
        print(f"[pi05] WARNING: camera_map['{_cam_name}'] = '{_feat_key}'{_rename_note} is NOT one of this "
              f"policy's image_features above -- this camera's frames will be silently treated as missing "
              f"and fed as an empty/masked slot instead (see PI05Policy._preprocess_images), not an error. "
              f"Fix CFG.camera_map to match your actual finetuning checkpoint before trusting this run.")

# --- warm-up: absorbs cudnn.benchmark's autotuning + CUDA context/kernel lazy-init cost here rather
# than on the first real replan (async_inference_enabled's bootstrap path blocks synchronously on
# that tick). Dummy pixel values are fine -- only shapes/dtypes matter for autotuning, not content.
if DEV == "cuda":
    print("[pi05] warming up GPU (absorbing cudnn autotune / lazy CUDA init before the real loop)...")
    _warmup_batch = {"observation.state": torch.zeros(1, 8, dtype=torch.float32).to(DEV), "task": [TASK]}
    for _cam_name, _feat_key in MAP.items():
        _h, _w = CFG.cam_res[_cam_name]
        _warmup_batch[_feat_key] = torch.rand(1, 3, _h, _w, dtype=torch.float32).to(DEV)
    _t_warmup0 = time.perf_counter()
    with torch.inference_mode():
        policy.predict_action_chunk(preprocessor(_warmup_batch))
    print(f"[pi05] warm-up inference done in {time.perf_counter() - _t_warmup0:.2f}s (cold-start cost -- "
          f"steady-state per-replan latency will show up as inference_latency_s in the log instead)")
    policy.reset()  # defensive: undo any internal state the warm-up call touched (cheap, likely a no-op)

CHUNK_CFG = ChunkConfig(strategy=CHUNKING_STRATEGY, n_action_steps=N_ACTION_STEPS, ensemble_m=ENSEMBLE_M)
chunker = ActionChunker(policy, postprocessor, chunk_size=int(policy.config.chunk_size), cfg=CHUNK_CFG)
async_chunker = None
if ASYNC_INFERENCE_ENABLED:
    async_chunker = AsyncActionChunker(policy, postprocessor, chunk_size=int(policy.config.chunk_size),
                                        g=ASYNC_QUEUE_THRESHOLD_G, ensemble_m=ENSEMBLE_M)
    print(f"[async] enabled, g={ASYNC_QUEUE_THRESHOLD_G} -- CHUNKING_STRATEGY ({CHUNKING_STRATEGY}) "
          f"is ignored; async always uses overlap-aware aggregation.")
slew_limiter = SlewRateLimiter(SlewConfig(), dt=1.0 / FPS)
damped_filter = CriticallyDampedFilter(DampedFilterConfig())
gripper_sm = GripperStateMachine(GripperConfig())
dither_watchdog = DitherWatchdog(DitherWatchdogConfig())

arm = XArmAPI(IP)
arm.clean_error()
arm.motion_enable(True)
ARM_FIRMWARE_VERSION = verify_arm_mode(arm, ARM_MODE)   # raises SystemExit if unsupported/mismatched
SUPPORTS_JERK_PARAM = _detect_jerk_param_support(arm)
if JOINT_JERK_MAX is not None and not SUPPORTS_JERK_PARAM:
    print(f"[phase2] WARNING: JOINT_JERK_MAX={JOINT_JERK_MAX} is set but this installed xArm SDK's "
          f"set_servo_angle() has no `jerk` parameter -- it will be ignored this run. Check "
          f"docs.xarm.ufactory.cc or `dir(arm)` on this machine for the right call.")
arm.set_collision_sensitivity(2)
arm.set_gripper_enable(True)
arm.set_gripper_mode(0)
GRIP_SPEED_APPLIED = _set_gripper_speed_if_supported(arm, GRIP_CLOSE_SPEED)
# No blocking robot calls (wait=True) in the control loop below -- set_servo_angle() and
# set_gripper_position() both use wait=False. The only blocking calls anywhere in this script are
# the pre-loop e-stop prompt and countdown, before motion starts.

# Native recording resolution per lerobot_recordings/meta/info.json (h,w) -- the
# two cameras were NOT recorded at the same resolution.
CAM_RES = CFG.cam_res
cams = {"wrist": cv2.VideoCapture(WRIST_CAM), "side": cv2.VideoCapture(SIDE_CAM)}
for name, c in cams.items():
    assert c.isOpened(), f"{name} camera failed to open"
    w, h = CAM_RES[name]
    c.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

RUN_META = {
    "policy": POLICY, "task": TASK, "ip": IP, "device": DEV, "arm_mode": ARM_MODE,
    "arm_firmware_version": ARM_FIRMWARE_VERSION, "supports_jerk_param": SUPPORTS_JERK_PARAM,
    "joint_jerk_max": JOINT_JERK_MAX,
    "pi05_paligemma_variant": policy.config.paligemma_variant,
    "pi05_action_expert_variant": policy.config.action_expert_variant,
    "pi05_dtype": policy.config.dtype,
    "pi05_num_inference_steps": policy.config.num_inference_steps,
    "pi05_rtc_enabled": bool(policy.config.rtc_config is not None and policy.config.rtc_config.enabled),
    "FPS": FPS, "SPEED": SPEED, "MVACC": MVACC,
    "MAX_STEP_deg": float(np.rad2deg(MAX_STEP)), "RAMP_SECONDS": RAMP_SECONDS,
    "N_ACTION_STEPS": N_ACTION_STEPS, "chunk_size": int(policy.config.chunk_size),
    "chunking_strategy": CHUNKING_STRATEGY, "ensemble_m": ENSEMBLE_M,
    "async_inference_enabled": ASYNC_INFERENCE_ENABLED, "async_queue_threshold_g": ASYNC_QUEUE_THRESHOLD_G,
    "MAX_JOINT_VEL": MAX_JOINT_VEL, "MAX_JOINT_ACCEL": MAX_JOINT_ACCEL, "MAX_JOINT_JERK": MAX_JOINT_JERK,
    "slew_limit_enabled": SLEW_LIMIT_ENABLED, "vel_limit_fraction": VEL_LIMIT_FRACTION,
    "accel_limit_fraction": ACCEL_LIMIT_FRACTION,
    "damped_filter_enabled": DAMPED_FILTER_ENABLED, "damped_filter_cutoff_hz": DAMPED_FILTER_CUTOFF_HZ,
    "gripper_passthrough_enabled": GRIPPER_PASSTHROUGH_ENABLED,
    "grip_close_threshold": GRIP_CLOSE_THRESHOLD, "grip_open_threshold": GRIP_OPEN_THRESHOLD,
    "grip_debounce_steps": GRIP_DEBOUNCE_STEPS, "grip_reopen_debounce_steps": GRIP_REOPEN_DEBOUNCE_STEPS,
    "grip_min_dwell_open_to_close_s": GRIP_MIN_DWELL_OPEN_TO_CLOSE_S,
    "grip_min_dwell_closed_to_open_s": GRIP_MIN_DWELL_CLOSED_TO_OPEN_S,
    "dither_watchdog_enabled": DITHER_WATCHDOG_ENABLED,
    "dither_radius_m": DITHER_RADIUS_M, "dither_seconds": DITHER_SECONDS,
    "grip_force_on_dwell_enabled": GRIP_FORCE_ON_DWELL_ENABLED,
    "grip_force_on_dwell_seconds": GRIP_FORCE_ON_DWELL_SECONDS,
    "grip_close_speed": GRIP_CLOSE_SPEED, "grip_speed_applied": GRIP_SPEED_APPLIED,
    "workspace_box_enabled": WORKSPACE_BOX_ENABLED, "workspace_box_mm": WORKSPACE_BOX_MM,
    "home_pose_deg": HOME_POSE_DEG,
    "retreat_speed": RETREAT_SPEED, "retreat_mvacc": RETREAT_MVACC,
    "abort_on_warn_code": ABORT_ON_WARN_CODE,
    "MAP": MAP, "CAM_RES": CAM_RES,
    "save_debug_frames_periodic": LOG.save_debug_frames_periodic,
    "debug_frames_interval_s": LOG.debug_frames_interval_s,
    "debug_frames_dir": str(LOG.debug_frames_dir),
    "JOINT_LIMITS_DEG": JOINT_LIMITS_DEG, "LIMIT_MARGIN_DEG": LIMIT_MARGIN_DEG,
    "run_started_wall_time": time.time(),
}
LOGGER = EpisodeLogger(LOG, RUN_META)


_last_periodic_debug_save = {"wrist": 0.0, "side": 0.0}


def _maybe_save_periodic_debug_frame(name, frame):
    """Non-overwriting sibling of the per-tick debug_{name}_cam.jpg above -- see
    LogConfig.save_debug_frames_periodic's docstring for why. `frame` is the raw
    BGR frame straight off cams[name].read(), same as what's fed the model after
    the BGR->RGB swap below, so what you see in these files is exactly what the
    policy saw."""
    if not LOG.save_debug_frames_periodic:
        return
    now = time.time()
    if now - _last_periodic_debug_save[name] < LOG.debug_frames_interval_s:
        return
    _last_periodic_debug_save[name] = now
    LOG.debug_frames_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(LOG.debug_frames_dir / f"{name}_{now:.2f}.jpg"), frame)


def get_obs():
    """Returns (batch, state, timing). timing has perf_counter durations for
    the arm-state read and each camera's .read() call, so it's easy to see
    whether a camera is silently stalling the loop."""
    t_state0 = time.perf_counter()
    code, joints = arm.get_servo_angle(is_radian=True)
    assert code == 0, f"get_servo_angle failed (code={code})"
    _, grip = arm.get_gripper_position()
    if not (0 <= grip <= 850):        # SDK returns -1 on a failed read
        grip = 840
    state = np.array(list(joints[:7]) + [grip], dtype=np.float32)
    t_state1 = time.perf_counter()

    # torch.tensor() (not from_numpy) so this copies -- state stays ours even if a
    # processor step below normalizes observation.state in place.
    batch = {"observation.state": torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(DEV),
             "task": [TASK]}
    timing = {"t_state_read": t_state1 - t_state0}
    t_prev = t_state1
    for name, key in MAP.items():
        ok, frame = cams[name].read()
        assert ok, f"{name} camera read failed"
        t_now = time.perf_counter()
        timing[f"cam_{name}_dt"] = t_now - t_prev
        t_prev = t_now
        if LOG.save_debug_images:
            cv2.imwrite(f"debug_{name}_cam.jpg", frame)  # exactly what feeds the model, check this
        _maybe_save_periodic_debug_frame(name, frame)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # MATCH YOUR RECORDING
        # No manual resize: pi0.5's own _preprocess_images does an aspect-preserving
        # resize+pad to config.image_resolution (224x224 by default) internally.
        img = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
        batch[key] = img.unsqueeze(0).to(DEV)
    timing["t_obs_total"] = t_prev - t_state0
    return batch, state, timing


def read_arm_state_only():
    """Just the arm-state portion of get_obs() -- needed every tick regardless of chunking
    mode (for the MAX_STEP clamp and logging). Deliberately a separate, slightly duplicated
    function rather than a refactor of get_obs() itself, so the synchronous chunking path
    is untouched by adding async inference support."""
    t_state0 = time.perf_counter()
    code, joints = arm.get_servo_angle(is_radian=True)
    assert code == 0, f"get_servo_angle failed (code={code})"
    _, grip = arm.get_gripper_position()
    if not (0 <= grip <= 850):
        grip = 840
    state = np.array(list(joints[:7]) + [grip], dtype=np.float32)
    t_state1 = time.perf_counter()
    return state, {"t_state_read": t_state1 - t_state0}


def build_policy_batch(state):
    """Camera capture + model-ready batch dict, given an already-read state. Only called
    on ticks that actually trigger inference under async mode (vs. every tick under the
    synchronous strategies via get_obs()) -- this is the piece worth NOT paying for on
    ticks where it won't be used."""
    batch = {"observation.state": torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(DEV),
             "task": [TASK]}
    timing = {}
    t_prev = time.perf_counter()
    for name, key in MAP.items():
        ok, frame = cams[name].read()
        assert ok, f"{name} camera read failed"
        t_now = time.perf_counter()
        timing[f"cam_{name}_dt"] = t_now - t_prev
        t_prev = t_now
        if LOG.save_debug_images:
            cv2.imwrite(f"debug_{name}_cam.jpg", frame)
        _maybe_save_periodic_debug_frame(name, frame)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
        batch[key] = img.unsqueeze(0).to(DEV)
    return batch, timing


# --- loop --------------------------------------------------------------------
dt = 1.0 / FPS
print(f"running at {FPS} Hz, speed cap {np.rad2deg(SPEED):.1f} deg/s, "
      f"ramping up over {RAMP_SECONDS:.0f}s.")
input("Keep a hand on the physical e-stop. Press Enter to start moving...")
for n in (3, 2, 1):
    print(f"starting in {n}...")
    time.sleep(1)

t_run_start = time.perf_counter()
step_idx = 0
abort_reason = None
try:
    while True:
        t_loop_start = time.perf_counter()
        wall_time = time.time()

        warn_code = getattr(arm, "warn_code", 0)
        if arm.has_error or (ABORT_ON_WARN_CODE and warn_code != 0):
            abort_reason = "arm_error_or_warn"
            print(f"\narm reports error/warning (error={arm.error_code}, warn={warn_code}); stopping")
            break

        # Cartesian workspace box + dither watchdog + grip-force-on-dwell all need live TCP
        # position, the ONLY reason this loop calls arm.get_position() at all -- a blocking SDK
        # round-trip. Only pay for it if something actually uses it.
        t_watchdog_s = 0.0
        ee_pos_m = None
        code_pos, pose = -1, None   # sentinel: position not queried this tick (all toggles off)
        if WORKSPACE_BOX_ENABLED or DITHER_WATCHDOG_ENABLED or GRIP_FORCE_ON_DWELL_ENABLED:
            t_wd0 = time.perf_counter()
            code_pos, pose = arm.get_position(is_radian=True)
            t_watchdog_s = time.perf_counter() - t_wd0
            if code_pos == 0:
                # xArm SDK convention: TCP position in mm regardless of is_radian (that flag only
                # affects roll/pitch/yaw) -- converting to meters for DITHER_RADIUS_M/workspace math.
                ee_pos_m = np.array(pose[:3], dtype=np.float64) / 1000.0
                if WORKSPACE_BOX_ENABLED:
                    (x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi) = (
                        WORKSPACE_BOX_MM["x"], WORKSPACE_BOX_MM["y"], WORKSPACE_BOX_MM["z"])
                    x_mm, y_mm, z_mm = pose[0], pose[1], pose[2]
                    in_box = (x_lo <= x_mm <= x_hi) and (y_lo <= y_mm <= y_hi) and (z_lo <= z_mm <= z_hi)
                    if not in_box:
                        abort_reason = "workspace_box"
                        print(f"\n[safety] end-effector position ({x_mm:.1f}, {y_mm:.1f}, {z_mm:.1f}) mm is "
                              f"outside WORKSPACE_BOX_MM {WORKSPACE_BOX_MM}; stopping.")
                        break
            elif WORKSPACE_BOX_ENABLED:
                print(f"[safety] get_position() failed (code={code_pos}); cannot verify workspace box this tick")

        async_chunk_triggered = False
        async_queue_underrun = False
        async_queue_occupancy = None

        if ASYNC_INFERENCE_ENABLED:
            state, obs_timing = read_arm_state_only()
            t_obs_done = time.perf_counter()

            # get_batch_fn is only actually called by async_chunker.step() on ticks that
            # trigger/bootstrap/consume inference -- camera reads don't happen every tick here.
            _async_cam_timing = {}

            def _get_batch_fn(_state=state):
                b, cam_timing = build_policy_batch(_state)
                _async_cam_timing.update(cam_timing)
                return preprocessor(b)

            action, chunk_info = async_chunker.step(_get_batch_fn)
            obs_timing.update(_async_cam_timing)
            t_preproc_done = time.perf_counter()  # preprocessing now happens inside _get_batch_fn/_infer;
                                                   # this timestamp is kept only so later fields don't break

            is_new_chunk = chunk_info["chunk_consumed"]
            chunk_id = chunk_info["chunk_id"]
            chunk_action_index = -1  # not meaningful under async: overlapping chunks, no single "index
                                      # within the current chunk" -- analysis scripts treat -1 as "n/a"
            inference_latency_s = chunk_info["inference_latency_s"]
            async_chunk_triggered = chunk_info["chunk_triggered"]
            async_queue_underrun = chunk_info["queue_underrun"]
            async_queue_occupancy = chunk_info["queue_occupancy"]
        else:
            batch, state, obs_timing = get_obs()
            t_obs_done = time.perf_counter()

            batch = preprocessor(batch)
            t_preproc_done = time.perf_counter()

            action, is_new_chunk, chunk_id, chunk_action_index, inference_latency_s = chunker.step(batch)

        # ease in: first RAMP_SECONDS run at a fraction of full step/speed so a bad
        # first action can't slam the arm at full commanded speed
        ramp = min(1.0, (t_loop_start - t_run_start) / RAMP_SECONDS) if RAMP_SECONDS > 0 else 1.0
        scale = 0.25 + 0.75 * ramp
        max_step_now = MAX_STEP * scale
        speed_now = SPEED * scale

        # joints: clamp how far we move in one tick, then to the hard joint range, then command absolute
        raw_delta = action[:7] - state[:7]
        step = np.clip(raw_delta, -max_step_now, max_step_now)
        clamp_active = bool(np.any(np.abs(raw_delta) > max_step_now))
        target = np.clip(state[:7] + step, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        if LOG.verbose_print:
            print(f"raw desired (deg): {np.array2string(np.rad2deg(raw_delta), precision=1, floatmode='fixed')}  "
                  f"clamped to (deg): {np.array2string(np.rad2deg(step), precision=1, floatmode='fixed')}"
                  f"  cap={np.rad2deg(max_step_now):.2f}")

        # shape the commanded-target stream itself (both OFF by default -- see config comments).
        target, vel_clamp_active, accel_clamp_active = slew_limiter.apply(target)
        target = damped_filter.apply(target, dt=1.0 / FPS)

        code, exceeds = arm.is_joint_limit(target.tolist(), is_radian=True)
        joint_limit_hold = bool(code == 0 and exceeds)
        if joint_limit_hold:
            print("target would exceed configured joint limits; holding position")
            target = state[:7]
            # avoid computing a phantom velocity/accel next tick against a target that
            # was overridden here rather than actually sent last tick
            slew_limiter.reset()
            damped_filter.reset()

        servo_kwargs = dict(angle=target.tolist(), is_radian=True,
                             speed=speed_now, mvacc=MVACC, wait=False)
        if JOINT_JERK_MAX is not None and SUPPORTS_JERK_PARAM:
            servo_kwargs["jerk"] = JOINT_JERK_MAX
        ret = arm.set_servo_angle(**servo_kwargs)
        t_command_sent = time.perf_counter()
        if ret != 0:
            print(f"\nset_servo_angle refused motion (ret={ret}); stopping")
            break

        # gripper: Schmitt-trigger hysteresis + debounce + minimum-dwell latch.
        # Binary in your data, so still never interpolated -- only WHEN it flips changes.
        raw_gripper_value = float(action[7])

        # grip-force-on-dwell: check() must run BEFORE gripper_sm.update() -- it only depends on
        # position, not on whether the gripper is about to change -- so the override decision below
        # can act on this tick's dwell time, not last tick's.
        dwell_elapsed_s = dither_watchdog.check(ee_pos_m, raw_gripper_value, wall_time)
        grip_force_active = bool(
            GRIP_FORCE_ON_DWELL_ENABLED and gripper_sm.state == "open"
            and dwell_elapsed_s is not None and dwell_elapsed_s >= GRIP_FORCE_ON_DWELL_SECONDS)
        value_for_sm = GRIP_CLOSED_VALUE if grip_force_active else raw_gripper_value

        # gripper_sm still runs every tick even in passthrough mode, purely so grip_cmd_sm/
        # gripper_changed below log what the debounced state machine WOULD have commanded --
        # lets you compare the filtered and raw behavior side by side after the run.
        grip_cmd_sm, gripper_changed, grip_debug = gripper_sm.update(value_for_sm, wall_time)
        grip_cmd = raw_gripper_value if GRIPPER_PASSTHROUGH_ENABLED else grip_cmd_sm
        arm.set_gripper_position(grip_cmd, wait=False)

        if grip_force_active and gripper_changed:
            print(f"[gripper] FORCED_CLOSE: end-effector held within {DITHER_RADIUS_M * 100:.1f}cm for "
                  f">= {GRIP_FORCE_ON_DWELL_SECONDS:.1f}s with no policy-driven close; overrode and "
                  f"committed. No separate hold window needed here -- once committed, "
                  f"grip_min_dwell_closed_to_open_s protects the grasp regardless of what the "
                  f"policy's own channel does next; handing control back to it immediately.")

        if gripper_changed:
            # restart the dwell window from this new state rather than counting time spent in the
            # state that just ended.
            dither_watchdog.rebase(ee_pos_m, raw_gripper_value, wall_time)

        slack_s = dt - (time.perf_counter() - t_loop_start)  # unclamped: negative = overrun

        row = {
            "step_idx": step_idx,
            "wall_time": wall_time,
            "t_loop_start_rel": t_loop_start - t_run_start,
            **obs_timing,
            "t_preproc_s": t_preproc_done - t_obs_done,
            "is_new_chunk": is_new_chunk,
            "chunk_id": chunk_id,
            "chunk_action_index": chunk_action_index,
            "inference_latency_s": inference_latency_s,
            "async_chunk_triggered": async_chunk_triggered,
            "async_queue_underrun": async_queue_underrun,
            "async_queue_occupancy": async_queue_occupancy,
            "raw_gripper_value": raw_gripper_value,
            "max_step_now": float(max_step_now),
            "speed_now": float(speed_now),
            "ramp_scale": float(scale),
            "clamp_active": clamp_active,
            "vel_clamp_active": vel_clamp_active,
            "accel_clamp_active": accel_clamp_active,
            "joint_limit_hold": joint_limit_hold,
            "set_servo_ret": ret,
            "grip_cmd": grip_cmd,
            "grip_cmd_sm": grip_cmd_sm,
            "gripper_changed": gripper_changed,
            "gripper_side": grip_debug["gripper_side"],
            "gripper_streak_count": grip_debug["gripper_streak_count"],
            "gripper_required_streak": grip_debug["gripper_required_streak"],
            "gripper_dwell_ok": grip_debug["gripper_dwell_ok"],
            "ee_dwell_elapsed_s": dwell_elapsed_s,
            "grip_force_active": grip_force_active,
            "t_watchdog_s": t_watchdog_s,
            "ee_x_mm": float(pose[0]) if code_pos == 0 else None,
            "ee_y_mm": float(pose[1]) if code_pos == 0 else None,
            "ee_z_mm": float(pose[2]) if code_pos == 0 else None,
            "arm_error_code": arm.error_code,
            "arm_warn_code": getattr(arm, "warn_code", None),
            "t_command_sent_rel": t_command_sent - t_run_start,
            "slack_s": slack_s,
        }
        for i in range(7):
            row[f"j{i+1}_policy_raw"] = float(action[i])
            row[f"j{i+1}_actual"] = float(state[i])
            row[f"j{i+1}_cmd"] = float(target[i])
        row["gripper_actual"] = float(state[7])
        LOGGER.log(**row)

        step_idx += 1
        time.sleep(max(0, slack_s))
except KeyboardInterrupt:
    # Deliberately NOT setting abort_reason here -- a manual ctrl-c means "stop", not "go retreat
    # somewhere else on your own." Only the automated workspace-box check below triggers a retreat.
    print("\nstopping (user interrupt)")
except Exception as e:
    print(f"\nstopping due to error: {e}")
    raise
finally:
    LOGGER.save()
    arm.set_state(4)  # stop any in-flight motion immediately, before considering a retreat

    if abort_reason == "workspace_box" and HOME_POSE_DEG is not None:
        print("[safety] retreating slowly to configured home pose (workspace box violated)...")
        try:
            arm.clean_error()
            arm.set_mode(0)
            arm.set_state(0)
            arm.set_servo_angle(angle=list(np.deg2rad(HOME_POSE_DEG)), is_radian=True,
                                 speed=RETREAT_SPEED, mvacc=RETREAT_MVACC, wait=True)
        except Exception as e:
            print(f"[safety] retreat failed ({type(e).__name__}: {e}); leave the arm as-is and "
                  f"check it manually before resuming.")
    elif abort_reason == "workspace_box":
        print("[safety] workspace box violated but no HOME_POSE_DEG configured -- stopped in "
              "place without retreating. Fill in CFG.home_pose_deg to enable auto-retreat.")
    # arm_error_or_warn deliberately does NOT auto-retreat: commanding more motion while the
    # controller is reporting a fault is a separate risk this file won't take on speculatively.

    arm.set_mode(0)   # restore mode 0 regardless of how this run ended (ctrl-c, arm fault, normal
                      # exit, or the retreat above) so the arm is left in a normal, universally-
                      # supported state for xArm Studio / the next run, not stuck in ARM_MODE.
    arm.set_state(4)
    arm.disconnect()
    for c in cams.values():
        c.release()
    if async_chunker is not None:
        async_chunker.shutdown()  # cancels the in-flight future rather than waiting on it
