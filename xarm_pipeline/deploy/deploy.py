"""
Minimal SmolVLA -> xArm7 deployment. No LeRobot Robot class needed.

    python xarm_pipeline/deploy/deploy.py

Ctrl-C stops. Keep a hand on the physical e-stop anyway.

Logs every tick to phase0_logs/episode_<timestamp>.parquet (CSV fallback) plus
a sidecar _meta.json config snapshot.

ActionChunker (not SmolVLAPolicy's built-in queue) owns action-chunk
consumption; CHUNKING_STRATEGY picks open_loop_full_chunk, execute_k_replan,
or temporal_ensemble (ACT-style blending, arXiv:2304.13705). Action space is
absolute joint angles + absolute gripper position.

async_inference_enabled (default ON) replaces those strategies with
background-thread inference, overlapping the ~450-580ms inference cost with
continued motion instead of blocking the control loop on it.
"""

import os
import sys

# Must run before any huggingface_hub/transformers/lerobot import.
# (1) Windows console stdout defaults to cp1252, which can't encode the checkmark lerobot
#     prints on a successful checkpoint load; the resulting UnicodeEncodeError is silently
#     swallowed and the policy falls back to random, untrained weights.
# (2) No internet access once connected to the arm -- from_pretrained() would otherwise try
#     to check the Hub and fail hard instead of using the cache.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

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
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


# --- Phase 5: single config for every parameter introduced across all phases ------
@dataclasses.dataclass
class DeployConfig:
    """Single source of truth for every tunable parameter in this file.

    to_json()/from_json() use stdlib json. to_yaml()/from_yaml() lazy-import
    pyyaml since it's not a core dependency.
    """
    # --- connection / policy ---
    ip: str = "192.168.1.225"                 # <-- yours
    policy: str = "C:/Users/ulas/Documents/smolvla-xarm7-colored-paired-download/checkpoints/040000"
                                               # must be a local directory, not a bare HF Hub repo ID --
                                               # see the local_tokenizer_dir workaround below.
    task: str = "pick up the orange ball and put it in the cyan bowl"  # matches training data task
    fps: float = 30.0                         # matches demo recording rate

    # --- motion caps ---
    speed: float = 1.0             # rad/s joint cap passed to set_servo_angle (is_radian=True -> rad/s)
    mvacc: float = 10.0            # rad/s^2 accel cap passed to set_servo_angle
    max_step_deg: float = 2.5      # max per-tick joint delta from actual state (see slew limiter
                                   # below for limiting the commanded stream itself)
    ramp_seconds: float = 5.0      # ease from 25% -> 100% of speed/max_step over this long at startup

    # --- chunking ---
    n_action_steps: int = 25      # replan cadence for synchronous strategies only; no effect when
                                   # async_inference_enabled=True (see async_queue_threshold_g instead)
    chunking_strategy: str = "execute_k_replan"  # open_loop_full_chunk | execute_k_replan | temporal_ensemble
    # open_loop_full_chunk ignores n_action_steps entirely (always queues the full chunk_size).
    # execute_k_replan is the one that actually discards steps beyond n_action_steps and replans
    # sooner -- also has zero effect while async_inference_enabled=True above.
    ensemble_m: float = 0.01       # temporal_ensemble only: w_i=exp(-m*i)

    # --- Asynchronous inference (async-inference paper): decouples action EXECUTION from action
    # PREDICTION so the ~450-580ms inference cost overlaps with continued execution instead of
    # freezing the control loop for it. When enabled, it REPLACES chunking_strategy above entirely
    # (async always uses overlap-aware aggregation via ChunkTemporalEnsembler).
    async_inference_enabled: bool = True   # default ON; background-thread inference against a
                                           # physical robot -- least hardware-tested part of this file
    async_queue_threshold_g: float = 0.9  # g in [0,1]: trigger new inference once queue occupancy
                                           # (remaining/chunk_size) drops below g. Higher g = larger
                                           # buffer/more compute used; lower g = more underrun risk.
                                           # Underruns block + log a warning rather than crash.

    # --- rate matching ---
    arm_mode: int = 6              # 0 (decel-to-stop each call) | 1 (servo motion -- direct realtime
                                   # tracking, no controller-side trajectory replanning) | 6 (joint
                                   # online planning, smooths/replans toward each target) | 7 (cartesian
                                   # online planning)
                                   # Mode 1 was tried and reverted: controller accepted it, but the arm
                                   # produced no motion once commanded -- likely incompatible with the
                                   # speed/mvacc kwargs this loop passes to set_servo_angle.
    joint_jerk_max: Optional[float] = None   # rad/s^3, only used if the installed SDK's set_servo_angle
                                             # actually has a jerk kwarg (checked at runtime). See
                                             # _detect_jerk_param_support().

    # --- limits queried directly from this controller, native radian convention ---
    max_joint_vel: float = 8.0        # rad/s    (~229.2 deg/s)
    max_joint_accel: float = 30.0     # rad/s^2  (~1145.9 deg/s^2)
    max_joint_jerk: float = 300.0     # rad/s^3  (~11459 deg/s^3)
    slew_limit_enabled: bool = False  # OFF by default -- enabling this is a real behavior change:
                                      # measured commanded accel p95 already exceeds this limiter's
                                      # default ceiling (0.4 * max_joint_accel).
    vel_limit_fraction: float = 0.4     # slew limiter ceiling = this fraction of max_joint_vel
    accel_limit_fraction: float = 0.4  # slew limiter ceiling = this fraction of max_joint_accel
    damped_filter_enabled: bool = True   # ON by default to smooth unfiltered per-tick policy noise
                                          # reaching the arm. Adds ~310ms tracking latency at the
                                          # default cutoff below -- if the arm feels sluggish, raise
                                          # damped_filter_cutoff_hz rather than turning this off.
    damped_filter_cutoff_hz: float = 2.0  # ~3.89/wn seconds of added 0->90% step latency; see
                                          # CriticallyDampedFilter's docstring for the derivation

    # --- gripper Schmitt-trigger state machine ---
    gripper_passthrough_enabled: bool = False  # DIAGNOSTIC: bypasses debounce/dwell, sends the
                                                # policy's raw gripper value straight to the arm every
                                                # tick. GripperStateMachine still runs in parallel for
                                                # logging only. RISK: no filtering means the gripper can
                                                # reverse direction every tick on a noisy signal --
                                                # watch for motor chatter and turn back off when done.
    grip_open_value: float = 850.0
    grip_closed_value: float = 0.0
    grip_close_threshold: float = 200.0    # raw value must fall to/below this to count as "wants closed"
    grip_open_threshold: float = 650.0     # raw value must rise to/above this to count as "wants open"
                                           # Wide hysteresis band: requires a decisive signal on either
                                           # side before the state machine considers a transition.
    grip_debounce_steps: int = 4       # consecutive confirming steps required to CLOSE from open
    grip_reopen_debounce_steps: int = 8    # ...required to REOPEN from closed -- stricter on purpose
    grip_min_dwell_open_to_close_s: float = 0.7   # min hold before closing from open; the targeted
                                                    # lever for hesitation vs. premature closing
    grip_min_dwell_closed_to_open_s: float = 3.0   # min hold before reopening from closed --
                                                    # deliberately much longer than open->close so a
                                                    # grasp gets a chance to lift clear. The raw policy
                                                    # gripper channel re-flips near many replans
                                                    # regardless of this value; the real fix is more
                                                    # training data, not this knob.
    dither_watchdog_enabled: bool = False  # warn-only diagnostic (never overrides the policy);
                                           # untested in a validated run -- treat get_position() usage
                                           # here as such
    dither_radius_m: float = 0.03
    dither_seconds: float = 5.0            # warn-print threshold

    grip_force_on_dwell_enabled: bool = False   # OFF by default. When enabled, overrides the policy's
                                                 # gripper channel with a forced close once the EE has
                                                 # stayed within dither_radius_m for
                                                 # grip_force_on_dwell_seconds (fed through
                                                 # GripperStateMachine, so normal debounce still
                                                 # applies). Turned off after testing showed it can
                                                 # close at a WRONG position -- it has no more visual
                                                 # insight into the target than the policy does, so
                                                 # treat it as a heuristic safety net, not a fix.
    grip_force_on_dwell_seconds: float = 4.0    # how long the EE must stay put before forcing a
                                                 # close; longer than dither_seconds since it's a
                                                 # physical action, not just a warning

    grip_close_speed: Optional[float] = 1000.0  # slows the physical gripper close speed -- a fast
                                                 # close on a small/round/slippery object can eject it
                                                 # instead of gripping. UNVERIFIED value; check
                                                 # docs.xarm.ufactory.cc for the valid range on your
                                                 # hardware. Set to None to skip calling it entirely.

    # --- safety ---
    joint_limits_deg: list = dataclasses.field(default_factory=lambda: [
        (-360, 360), (-117, 116), (-360, 360), (-6, 225), (-360, 360), (-97, 180), (-360, 360)])
    # UFactory mechanical max; narrow to match any tighter soft limits set in xArm Studio.
    limit_margin_deg: float = 5.0          # never command a joint within this many degrees of a hard stop
    workspace_box_enabled: bool = False   # OFF by default -- unmeasured placeholder bounds below
                                          # tripped a real episode mid-reach. Enable only after
                                          # measuring your actual envelope with probe_workspace.py.
    workspace_box_mm: dict = dataclasses.field(default_factory=lambda: {
        "x": (-700.0, 700.0), "y": (-700.0, 700.0), "z": (10.0, 700.0)})
    # PLACEHOLDER -- MEASURE YOUR TABLE before enabling. Run probe_workspace.py to get real numbers.

    home_pose_deg: Optional[list] = None
    # Retreat pose for the workspace/joint-limit abort path, as [J1..J7] degrees. Left None so it
    # won't guess a pose that could collide with your setup -- fill in before relying on auto-retreat;
    # until then, a violation stops in place without moving further.
    retreat_speed: float = 0.1         # rad/s -- deliberately slow for the retreat move
    retreat_mvacc: float = 1.0         # rad/s^2
    abort_on_warn_code: bool = True    # nonzero warn_code aborts the episode, not just error_code.
                                       # Can be noisy on benign controller warnings -- scope to
                                       # specific warn codes rather than disabling outright if so.

    # --- cameras ---
    wrist_cam_index: int = 2   # Intel RealSense D435 RGB stream
    side_cam_index: int = 1    # c922 Pro Stream Webcam (index 0 is the D435's depth endpoint, unusable)
    cam_res: dict = dataclasses.field(default_factory=lambda: {"wrist": (640, 480), "side": (640, 360)})
    camera_map: dict = dataclasses.field(default_factory=lambda: {
        "side": "observation.images.camera1", "wrist": "observation.images.camera2"})
    # Must match this policy's own policy_preprocessor.json rename map -- getting it backwards
    # silently feeds the wrong camera to the model with no error. Re-verify if you swap checkpoints.
    # empty_camera_0 / camera3 are auto-generated by the model's prepare_images(); don't fill them.

    # --- logging ---
    log_enabled: bool = True
    log_dir: str = "phase0_logs"
    save_debug_images: bool = True    # per-tick cv2.imwrite of both cams; costs real per-tick
                                      # latency, normally OFF -- use to check for a camera-identity
                                      # mix-up (wrist_cam_index / side_cam_index pointing at the
                                      # wrong physical camera)
    verbose_print: bool = False       # per-tick console print -- same reasoning, it's all in the log

    save_debug_frames_periodic: bool = True   # unlike the overwritten debug_{cam}.jpg above, saves a
                                               # timestamped, non-overwritten snapshot pair every
                                               # debug_frames_interval_s so an episode can be replayed
                                               # frame-by-frame. Piggybacks on existing camera reads,
                                               # no extra I/O beyond an occasional cv2.imwrite.
    debug_frames_interval_s: float = 2.0      # cadence per camera; lower = finer replay, more disk I/O.
    debug_frames_dir: str = "debug_frames"

    def to_json(self, path):
        Path(path).write_text(json.dumps(dataclasses.asdict(self), indent=2))

    @classmethod
    def from_json(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def to_yaml(self, path):
        import yaml  # lazy-imported; not a core dependency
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
ARM_MODE = CFG.arm_mode
MAX_JOINT_VEL = CFG.max_joint_vel
MAX_JOINT_ACCEL = CFG.max_joint_accel
MAX_JOINT_JERK = CFG.max_joint_jerk
JOINT_JERK_MAX = CFG.joint_jerk_max
WRIST_CAM, SIDE_CAM = CFG.wrist_cam_index, CFG.side_cam_index
DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV == "cuda":
    # Fixed input shapes every call -- lets cuDNN autotune/cache the fastest algorithm instead of
    # picking a generic one each time. The warm-up call below absorbs the autotuning cost.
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


# --- Phase 0 logging config ---------------------------------------------------
@dataclasses.dataclass
class LogConfig:
    enabled: bool = True
    out_dir: Path = Path("phase0_logs")
    save_debug_images: bool = False
    verbose_print: bool = False
    save_debug_frames_periodic: bool = False
    debug_frames_interval_s: float = 2.0
    debug_frames_dir: Path = Path("debug_frames")


LOG = LogConfig(enabled=CFG.log_enabled, out_dir=Path(CFG.log_dir),
                 save_debug_images=CFG.save_debug_images, verbose_print=CFG.verbose_print,
                 save_debug_frames_periodic=CFG.save_debug_frames_periodic,
                 debug_frames_interval_s=CFG.debug_frames_interval_s,
                 debug_frames_dir=Path(CFG.debug_frames_dir))


# --- Phase 1 chunk handling -----------------------------------------------------
@dataclasses.dataclass
class ChunkConfig:
    strategy: str = CHUNKING_STRATEGY   # open_loop_full_chunk | execute_k_replan | temporal_ensemble
    n_action_steps: int = N_ACTION_STEPS
    ensemble_m: float = ENSEMBLE_M


class ChunkTemporalEnsembler:
    """ACT-style temporal ensembling (arXiv:2304.13705, Algorithm 2): where two
    chunks' predictions overlap for the same future step, blend with weights
    w_i = exp(-m*i), i=0 for the older chunk's contribution, 1 for the
    next-oldest (a positive m favors older predictions).

    A new chunk arrives once per replan (every n_action_steps ticks), not
    every tick, so at most two chunks ever contribute to a given step.
    Blending happens in real-world (postprocessed) units, since normalization
    is affine and commutes with weighted averaging.

    passthrough_idx (the gripper dim) is excluded from blending -- it's a
    binary open/closed decision, and averaging lands in the hysteresis
    dead-band the debounce logic is designed to reject. Uses the newest
    chunk's own (unblended) value for that dim instead.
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
    strategies. Bypasses SmolVLAPolicy.select_action()'s internal queue, which
    truncates every predicted chunk to n_action_steps and discards the tail
    that temporal_ensemble needs for blending. Calls predict_action_chunk()
    directly, which always returns the full chunk.

    NOTE: predict_action_chunk() runs only on replan ticks, not every tick.
    This matches this checkpoint's n_obs_steps=1 (no observation history to
    miss) but would NOT be correct for a checkpoint trained with
    n_obs_steps > 1."""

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
        with torch.inference_mode():  # faster than no_grad(): also skips version-counter bookkeeping
            raw = self.policy.predict_action_chunk(batch)          # (1, chunk_size, action_dim), normalized
        actions = self.postprocessor(raw).squeeze(0).cpu().numpy()  # (chunk_size, action_dim), real-world units
        if not self._verified_postprocessor_broadcast:
            self._verified_postprocessor_broadcast = True
            single = self.postprocessor(raw[:, :1, :]).squeeze(0).squeeze(0).cpu().numpy()
            if not np.allclose(single, actions[0], atol=1e-4):
                print(f"[chunker] WARNING: postprocessing the full chunk at once does not match "
                      f"postprocessing step 0 alone (max diff {np.abs(single - actions[0]).max():.4g}). "
                      f"The postprocessor may not broadcast the way this code assumes -- check "
                      f"processor_smolvla.py before trusting any chunk here.")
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
    """Asynchronous inference (async-inference paper, Algorithm 1): decouples
    action EXECUTION (popping one action per tick, never blocking) from action
    PREDICTION (predict_action_chunk() on a background thread), so the
    ~450-580ms inference cost overlaps with continued execution instead of
    freezing the control loop for it.

    Simplified from the paper's PolicyServer/RobotClient network split:
    inference runs on this process's own GPU, so a single background thread
    plays the PolicyServer role -- same decoupling, no networking.

    Aggregates a newly-arrived chunk with whatever's still queued via
    ChunkTemporalEnsembler (same overlap-blending as temporal_ensemble).

    Only one inference is ever in flight at a time. If the queue runs dry
    before it finishes, step() blocks on it (and logs a warning) rather than
    returning nothing or crashing.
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
        """Runs on the background thread. batch is a self-contained tensor dict
        captured on the main thread, so there's no shared arm/camera state
        accessed here, only GPU compute."""
        with torch.inference_mode():  # faster than no_grad(): also skips version-counter bookkeeping
            raw = self.policy.predict_action_chunk(batch)
        actions = self.postprocessor(raw).squeeze(0).cpu().numpy()
        if not self._verified_postprocessor_broadcast:
            self._verified_postprocessor_broadcast = True
            single = self.postprocessor(raw[:, :1, :]).squeeze(0).squeeze(0).cpu().numpy()
            if not np.allclose(single, actions[0], atol=1e-4):
                print(f"[async-chunker] WARNING: postprocessing the full chunk at once does not "
                      f"match postprocessing step 0 alone (max diff "
                      f"{np.abs(single - actions[0]).max():.4g}). Check processor_smolvla.py.")
        return actions

    def step(self, get_batch_fn) -> tuple[np.ndarray, dict]:
        """get_batch_fn: zero-arg callable that captures a fresh observation (camera reads
        included) and returns a preprocessed, model-ready batch dict. Only called on ticks
        that actually trigger or bootstrap inference, so cameras aren't read every tick.

        Returns (action, info) where info has: chunk_triggered, chunk_consumed, queue_underrun,
        inference_latency_s (only meaningful when chunk_consumed), queue_occupancy, chunk_id.
        """
        info = {"chunk_triggered": False, "chunk_consumed": False, "queue_underrun": False,
                "inference_latency_s": 0.0}

        horizon = self._ensembler.horizon_remaining(self._abs_step)

        # Bootstrap: nothing predicted yet. No queue to fall back on for the very first
        # action, so this one call is necessarily blocking.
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

        # Queue underrun: nothing left, and the in-flight computation isn't done yet. Block on
        # it rather than fail -- a degraded tick, not a crash, but g needs more buffer.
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


# --- Phase 2 rate matching -------------------------------------------------------
def verify_arm_mode(arm, mode: int) -> str | None:
    """Set and verify the controller mode, failing loudly instead of silently
    continuing in whatever mode the controller actually ended up in. No
    hardcoded minimum-firmware check -- relies on set_mode()'s return code and
    reading the mode back from the controller, both authoritative regardless
    of firmware version."""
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
            f"but reintroduces the stop/start jerk Phase 0 measured.")
    arm.set_state(0)

    # Settle-and-retry: some SDK properties are refreshed by a background report thread and
    # can briefly read stale right after a mode/state change. Still fails loudly if it never settles.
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
            f"Detected firmware: {version or 'unknown'}. This is NOT a timing race on our end (already "
            f"retried) -- don't trust ARM_MODE={mode} silently. Things to check: (1) does xArm Studio > "
            f"Settings > Motion actually show mode {mode} taking effect when you set it there directly, "
            f"(2) does this firmware genuinely support mode {mode} (docs.xarm.ufactory.cc), (3) try this "
            f"right after a fresh power-cycle/reconnect in case some other state is blocking the change, "
            f"(4) run check_arm_mode.py for a faster, isolated repro (no cameras/policy needed). Note: "
            f"earlier runs that assumed ARM_MODE={mode} was active never actually verified this -- treat "
            f"their results as unconfirmed until this passes.")
    print(f"[phase2] mode {mode} confirmed active (settled after {len(settle_checks) - 1} retries). "
          f"firmware: {version or 'unknown (could not query)'}")
    return version


def _detect_jerk_param_support(arm) -> bool:
    """Checks for a `jerk` kwarg on set_servo_angle against the actual
    installed SDK at runtime. If this returns False but your SDK supports
    jerk limiting some other way, wire that in explicitly instead."""
    import inspect
    try:
        return "jerk" in inspect.signature(arm.set_servo_angle).parameters
    except (TypeError, ValueError):
        return False


def _set_gripper_speed_if_supported(arm, speed: float | None) -> bool:
    """Best-effort: slows the gripper's close/open speed via set_gripper_speed(),
    if the installed SDK supports it. Returns False (and warns) instead of
    raising if unsupported or rejected. speed=None skips the call entirely."""
    if speed is None:
        return False
    if not hasattr(arm, "set_gripper_speed"):
        print(f"[gripper] WARNING: this installed xArm SDK has no set_gripper_speed() -- "
              f"could not slow the gripper close (requested speed={speed}). Check "
              f"docs.xarm.ufactory.cc or `dir(arm)` on this machine for the right call, "
              f"or pass speed as a kwarg to set_gripper_position() instead if that's how "
              f"your SDK version exposes it.")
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


# --- Phase 3 limits and filtering -------------------------------------------------
@dataclasses.dataclass
class SlewConfig:
    enabled: bool = SLEW_LIMIT_ENABLED
    max_vel: float = MAX_JOINT_VEL * VEL_LIMIT_FRACTION       # rad/s
    max_accel: float = MAX_JOINT_ACCEL * ACCEL_LIMIT_FRACTION  # rad/s^2


class SlewRateLimiter:
    """Clamps the commanded target stream's per-joint velocity and acceleration
    to configurable fractions of this arm's own reported joint limits. Applied
    to the target stream, not as a PID on the arm -- the arm's own controller
    still does the actual position tracking. No integral term.

    Two-stage: bound velocity relative to the last commanded target (not
    actual position -- that's the MAX_STEP clamp's job), then bound how much
    that velocity can change (acceleration), integrated forward via explicit
    Euler at the control period.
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
    """Second-order critically-damped (zeta=1.0) reference-shaping filter,
    applied after the slew limiter: fastest settling with no overshoot. Runs
    open-loop on the commanded target stream; the arm's own controller still
    tracks the result.

    Continuous-time model x'' = wn^2*(target - x) - 2*wn*x', integrated with
    explicit Euler at the control period.

    A critically-damped step response reaches 90% in ~3.89/wn seconds (not the
    often-quoted ~3.4/wn, which is the 10-90% rise time). At the default
    cutoff_hz=2.0, that's ~310ms of added latency -- raise cutoff_hz to reduce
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


# --- Phase 4 gripper state machine -----------------------------------------------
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
    """Schmitt-trigger hysteresis + debounce + minimum-dwell latch for the
    binary gripper channel. Targets the observed failure mode: discrete
    flip-flops rather than continuous chatter near the boundary, so hysteresis
    alone wasn't enough.

    Reopening from closed requires more consecutive confirmation than closing
    from open -- reopening mid-transport is worse than a slightly late close.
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
                                                                                     # needs the dwell tracker
    warn_enabled: bool = DITHER_WATCHDOG_ENABLED   # print DITHERING_DETECTED specifically
    radius_m: float = DITHER_RADIUS_M
    seconds: float = DITHER_SECONDS


class DitherWatchdog:
    """Tracks how long the end-effector's Cartesian position has stayed within
    a small radius of its last anchor (rebasing when it moves beyond that
    radius or the gripper's committed state changes). Two consumers:

    - warn_enabled: prints a diagnostic once dwell exceeds `seconds`. Never
      overrides the policy.
    - grip_force_on_dwell (main loop): uses the returned elapsed time to
      decide whether to override the gripper channel; the override itself
      lives in the main loop, not here.

    check() must run before GripperStateMachine.update() each tick; rebase()
    must run after, only when update() actually committed a change.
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
# NOTE: this checkpoint's config.json declares observation.state shape [6], while
# get_obs()/build_policy_batch() below produce an 8-dim state (7 joints + gripper).
# Verified benign: an 8-dim state runs through this policy/preprocessor without error.
policy = SmolVLAPolicy.from_pretrained(POLICY).to(DEV).eval()
policy.reset()
# preprocessor normalizes observation.state and tokenizes the task; postprocessor
# un-normalizes actions back to real-world units (same pipelines used at training time).
# policy.config.n_action_steps is intentionally left unset -- ActionChunker (below) owns
# replan cadence instead, so it can see the full predicted chunk.
# Workaround: policy_preprocessor.json stores the tokenizer as a bare local subfolder name
# ("tokenizer"), which this lerobot version won't resolve itself and 404s against the Hub --
# point it at the on-disk tokenizer directly.
preprocessor_overrides = {"device_processor": {"device": DEV}}
local_tokenizer_dir = Path(POLICY) / "tokenizer"
if local_tokenizer_dir.is_dir():
    preprocessor_overrides["tokenizer_processor"] = {"tokenizer_name": str(local_tokenizer_dir)}

preprocessor, postprocessor = make_pre_post_processors(
    policy.config, pretrained_path=POLICY,
    preprocessor_overrides=preprocessor_overrides,
)

# --- warm-up: absorbs cudnn autotuning + CUDA lazy-init here instead of on the first real
# replan (which async_inference_enabled's bootstrap path blocks on synchronously). Dummy
# pixel values are fine -- only shapes/dtypes matter for autotuning, not content.
if DEV == "cuda":
    print("[smolvla] warming up GPU (absorbing cudnn autotune / lazy CUDA init before the real loop)...")
    _warmup_batch = {"observation.state": torch.zeros(1, 8, dtype=torch.float32).to(DEV), "task": [TASK]}
    for _cam_name, _feat_key in MAP.items():
        _w, _h = CFG.cam_res[_cam_name]
        _warmup_batch[_feat_key] = torch.rand(1, 3, _h, _w, dtype=torch.float32).to(DEV)
    _t_warmup0 = time.perf_counter()
    with torch.inference_mode():
        policy.predict_action_chunk(preprocessor(_warmup_batch))
    print(f"[smolvla] warm-up inference done in {time.perf_counter() - _t_warmup0:.2f}s (cold-start cost "
          f"-- steady-state per-replan latency will show up as inference_latency_s in the log instead)")
    policy.reset()  # defensive: undo any internal state the warm-up call touched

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
# No blocking robot calls (wait=True) in the control loop -- set_servo_angle() and
# set_gripper_position() both use wait=False. Only blocking calls anywhere in this
# script are the pre-loop e-stop prompt and countdown sleep.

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
    """Non-overwriting sibling of the per-tick debug_{name}_cam.jpg -- saves a
    timestamped snapshot so an episode can be replayed frame-by-frame. `frame`
    is the raw BGR frame straight off cams[name].read(), same as what's fed
    the model after the BGR->RGB swap below."""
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
    the arm-state read and each camera's .read() call, so Phase 0 can see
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
        # No manual resize: the model's own prepare_images() does an aspect-preserving
        # resize+pad to 512x512 internally. Feed it the native frame, not a squished one.
        img = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
        batch[key] = img.unsqueeze(0).to(DEV)
    timing["t_obs_total"] = t_prev - t_state0
    return batch, state, timing


def read_arm_state_only():
    """Just the arm-state portion of get_obs() -- needed every tick regardless
    of chunking mode. Kept separate (slightly duplicated) so the synchronous
    path stays untouched by async inference support."""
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
    """Camera capture + model-ready batch dict, given an already-read state.
    Only called on ticks that trigger inference under async mode, unlike
    get_obs() which runs every tick under the synchronous strategies."""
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

        # Workspace box / dither watchdog / grip-force-on-dwell all need live TCP position --
        # the only reason this loop calls arm.get_position() (a blocking SDK round-trip).
        # Only pay for it if something actually uses it.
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

            # get_batch_fn is only called by async_chunker.step() on ticks that trigger/
            # bootstrap/consume inference -- camera reads don't happen every tick here.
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

        # Phase 3: shape the commanded-target stream itself (both OFF by default -- see config comments).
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

        # gripper: Schmitt-trigger hysteresis + debounce + minimum-dwell latch (Phase 4).
        # Binary in your data, so still never interpolated -- only WHEN it flips changes.
        raw_gripper_value = float(action[7])

        # grip-force-on-dwell: check() must run before gripper_sm.update() so the override
        # decision below can act on this tick's dwell time, not last tick's.
        dwell_elapsed_s = dither_watchdog.check(ee_pos_m, raw_gripper_value, wall_time)
        grip_force_active = bool(
            GRIP_FORCE_ON_DWELL_ENABLED and gripper_sm.state == "open"
            and dwell_elapsed_s is not None and dwell_elapsed_s >= GRIP_FORCE_ON_DWELL_SECONDS)
        value_for_sm = GRIP_CLOSED_VALUE if grip_force_active else raw_gripper_value

        # gripper_sm still runs every tick even in passthrough mode, so grip_cmd_sm/
        # gripper_changed below log what the debounced state machine would have commanded.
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
    # Deliberately not setting abort_reason -- a manual ctrl-c means "stop", not "retreat".
    # Only the automated workspace-box check triggers a retreat.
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
    # arm_error_or_warn deliberately does not auto-retreat -- commanding more motion during a
    # controller fault is a separate risk this script won't take on.

    arm.set_mode(0)   # restore mode 0 regardless of how the run ended, so the arm is left in a
                      # normal, universally-supported state for xArm Studio / the next run
    arm.set_state(4)
    arm.disconnect()
    for c in cams.values():
        c.release()
    if async_chunker is not None:
        async_chunker.shutdown()  # cancels the in-flight future rather than waiting on it
