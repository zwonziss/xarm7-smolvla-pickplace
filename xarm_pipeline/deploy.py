"""
Minimal SmolVLA -> xArm7 deployment: mode 6 (joint online planning) + asynchronous
inference. No logging, rate limiting, gripper debounce, or workspace bounds -- raw
policy output goes straight to the arm. Relies on the physical e-stop and the arm's
own firmware collision detection. Keep a hand on the e-stop.

    python deploy.py

Action layout: a[0:7] joint angles (radians, absolute), a[7] gripper (0..850).
The fully-instrumented version (logging, rate limiting, safety nets) lives in
deploy_full_backup.py.
"""

import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from xarm.wrapper import XArmAPI
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

# --- config ----------------------------------------------------------------
IP = "192.168.1.225"                 # <-- yours
POLICY = "zwonzis/smolvla-xarm7-pick-orange-ball-large"
TASK = "pick up the orange ball and put it in the cyan bowl"
FPS = 30.0
SPEED = 0.5                   # rad/s joint cap passed to set_servo_angle
MVACC = 2.0                    # rad/s^2 accel cap passed to set_servo_angle
ASYNC_QUEUE_THRESHOLD_G = 0.7  # starting point -- auto-raised at runtime from observed
                               # inference latency, see AsyncActionChunker._record_latency
ENSEMBLE_M = 0.01               # ChunkTemporalEnsembler blend weight, w_i = exp(-m*i)
GRIP_CLOSE_SPEED = 1000        # slows the physical close so a small/round grasp isn't ejected sideways
WRIST_CAM, SIDE_CAM = 0, 1
CAM_RES = {"wrist": (640, 480), "side": (640, 360)}
MAP = {"side": "observation.images.camera1", "wrist": "observation.images.camera2"}
# must match this policy's policy_preprocessor.json rename_map -- wrong order silently
# feeds the model the wrong camera, no error. Re-check if you swap checkpoints.
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# --- asynchronous inference --------------------------------------------------
# Decouples action execution from prediction so inference overlaps with motion
# instead of blocking the control loop for it.
class ChunkTemporalEnsembler:
    """ACT-style temporal ensembling (arXiv:2304.13705): blends overlapping chunk
    predictions for the same absolute step with weights w_i = exp(-m*i). The gripper
    dim (passthrough_idx) is taken from the newest chunk instead of blended -- it's a
    binary decision, not a continuous quantity."""

    def __init__(self, m, passthrough_idx=None):
        self.m = m
        self.passthrough_idx = passthrough_idx
        self._pending = {}   # abs_step -> contributions, oldest first

    def add_chunk(self, actions, start_abs_step):
        for i in range(actions.shape[0]):
            self._pending.setdefault(start_abs_step + i, []).append(actions[i])

    def pop(self, abs_step):
        contributions = self._pending.pop(abs_step, None)
        if not contributions:
            raise RuntimeError(f"no prediction available for absolute step {abs_step}")
        weights = np.exp(-self.m * np.arange(len(contributions)))
        weights /= weights.sum()
        blended = np.tensordot(weights, np.stack(contributions), axes=1)
        if self.passthrough_idx is not None:
            blended[self.passthrough_idx] = contributions[-1][self.passthrough_idx]
        for k in [k for k in self._pending if k < abs_step]:
            del self._pending[k]
        return blended

    def horizon_remaining(self, abs_step):
        if not self._pending:
            return 0
        return max(self._pending) - abs_step + 1


class AsyncActionChunker:
    """Only one inference in flight at a time. Execution keeps popping actions from
    whatever's already queued while the next chunk computes in the background;
    triggers a new background inference once queue occupancy drops below g."""

    def __init__(self, policy, postprocessor, chunk_size, g, ensemble_m, dt, latency_margin_steps=3):
        self.policy = policy
        self.postprocessor = postprocessor
        self.chunk_size = chunk_size
        self.g = g
        self._dt = dt
        self._margin_steps = latency_margin_steps
        self._ensembler = ChunkTemporalEnsembler(ensemble_m, passthrough_idx=7)  # idx 7 = gripper
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._future = None
        self._future_started_at = None
        self._trigger_abs_step = None
        self._abs_step = 0
        self._latencies = deque(maxlen=20)  # rolling window driving the auto-tuned g below

    def _infer(self, batch):
        with torch.no_grad():
            raw = self.policy.predict_action_chunk(batch)
        return self.postprocessor(raw).squeeze(0).cpu().numpy()

    def _record_latency(self, latency_s):
        """Raises g to match the worst observed inference latency, so the queue
        never runs dry before the next chunk lands."""
        self._latencies.append(latency_s)
        needed_steps = math.ceil(max(self._latencies) / self._dt) + self._margin_steps
        needed_g = needed_steps / self.chunk_size
        if needed_g > self.g:
            new_g = min(needed_g, 0.98)
            print(f"[async] worst observed latency {max(self._latencies) * 1000:.0f}ms needs "
                  f"~{needed_steps}/{self.chunk_size} steps of buffer -- raising g {self.g:.2f} -> {new_g:.2f}.")
            if needed_g > 0.98:
                print(f"[async] WARNING: that exceeds chunk_size={self.chunk_size} even at g~1 -- "
                      f"g alone can't prevent underrun anymore. Increase chunk_size, lower FPS, or "
                      f"speed up inference.")
            self.g = new_g

    def step(self, get_batch_fn):
        """get_batch_fn: zero-arg callable that captures a fresh observation and
        returns a preprocessed, model-ready batch. Only called on ticks that
        trigger/bootstrap/consume inference."""
        horizon = self._ensembler.horizon_remaining(self._abs_step)

        if horizon == 0 and self._future is None:   # bootstrap: nothing predicted yet
            t0 = time.perf_counter()
            full = self._infer(get_batch_fn())
            self._record_latency(time.perf_counter() - t0)
            self._ensembler.add_chunk(full, self._abs_step)
            horizon = self.chunk_size

        if self._future is not None and self._future.done():
            full = self._future.result()
            self._record_latency(time.perf_counter() - self._future_started_at)
            self._ensembler.add_chunk(full, self._trigger_abs_step)
            self._future = None
            horizon = self._ensembler.horizon_remaining(self._abs_step)

        if horizon == 0 and self._future is not None:   # queue underrun: block on it
            print(f"[async] queue underrun at abs_step={self._abs_step}; blocking on inference "
                  f"(g={self.g:.2f}).")
            full = self._future.result()
            self._record_latency(time.perf_counter() - self._future_started_at)
            self._ensembler.add_chunk(full, self._trigger_abs_step)
            self._future = None
            horizon = self._ensembler.horizon_remaining(self._abs_step)

        occupancy = horizon / self.chunk_size
        if self._future is None and occupancy < self.g:
            self._trigger_abs_step = self._abs_step
            self._future_started_at = time.perf_counter()
            self._future = self._executor.submit(self._infer, get_batch_fn())

        action = self._ensembler.pop(self._abs_step)
        self._abs_step += 1
        return action

    def shutdown(self):
        self._executor.shutdown(wait=False, cancel_futures=True)


# --- setup -------------------------------------------------------------------
policy = SmolVLAPolicy.from_pretrained(POLICY).to(DEV).eval()
policy.reset()
preprocessor, postprocessor = make_pre_post_processors(
    policy.config, pretrained_path=POLICY,
    preprocessor_overrides={"device_processor": {"device": DEV}},
)
async_chunker = AsyncActionChunker(policy, postprocessor, chunk_size=int(policy.config.chunk_size),
                                    g=ASYNC_QUEUE_THRESHOLD_G, ensemble_m=ENSEMBLE_M, dt=1.0 / FPS)

arm = XArmAPI(IP)
arm.clean_error()
arm.motion_enable(True)
arm.set_mode(6)   # joint online planning
arm.set_state(0)
arm.set_collision_sensitivity(2)
arm.set_gripper_enable(True)
arm.set_gripper_mode(0)
try:
    arm.set_gripper_speed(GRIP_CLOSE_SPEED)
except Exception as e:
    print(f"[gripper] set_gripper_speed rejected/unsupported: {e}")

cams = {"wrist": cv2.VideoCapture(WRIST_CAM), "side": cv2.VideoCapture(SIDE_CAM)}
for name, c in cams.items():
    assert c.isOpened(), f"{name} camera failed to open"
    w, h = CAM_RES[name]
    c.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, h)


def read_arm_state():
    code, joints = arm.get_servo_angle(is_radian=True)
    assert code == 0, f"get_servo_angle failed (code={code})"
    _, grip = arm.get_gripper_position()
    if not (0 <= grip <= 850):   # SDK returns -1 on a failed read
        grip = 840
    return np.array(list(joints[:7]) + [grip], dtype=np.float32)


def build_policy_batch(state):
    batch = {"observation.state": torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(DEV),
             "task": [TASK]}
    for name, key in MAP.items():
        ok, frame = cams[name].read()
        assert ok, f"{name} camera read failed"
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
        batch[key] = img.unsqueeze(0).to(DEV)
    return batch


# --- loop --------------------------------------------------------------------
dt = 1.0 / FPS
print(f"running at {FPS} Hz, mode 6, async inference (g={ASYNC_QUEUE_THRESHOLD_G} starting point, "
      f"auto-raised from observed latency).")
input("Keep a hand on the physical e-stop. Press Enter to start moving...")
for n in (3, 2, 1):
    print(f"starting in {n}...")
    time.sleep(1)

prev_joint_pos, prev_joint_vel = None, None
last_print_t = time.perf_counter()

try:
    while True:
        t_loop_start = time.perf_counter()

        state = read_arm_state()

        joint_vel = (state[:7] - prev_joint_pos) / dt if prev_joint_pos is not None else np.zeros(7)
        joint_accel = (joint_vel - prev_joint_vel) / dt if prev_joint_vel is not None else np.zeros(7)
        prev_joint_pos, prev_joint_vel = state[:7], joint_vel

        if t_loop_start - last_print_t >= 2.0:
            print(f"speed={np.rad2deg(np.abs(joint_vel)).max():.1f} deg/s  "
                  f"accel={np.rad2deg(np.abs(joint_accel)).max():.1f} deg/s^2")
            last_print_t = t_loop_start

        def _get_batch_fn(_state=state):
            return preprocessor(build_policy_batch(_state))

        action = async_chunker.step(_get_batch_fn)

        # send the target straight through -- mode 6's online planner already smooths/replans;
        # clamping the delta here would fight it and produce stop-start creeping instead.
        arm.set_servo_angle(angle=action[:7].tolist(), is_radian=True,
                             speed=SPEED, mvacc=MVACC, wait=False)

        arm.set_gripper_position(float(action[7]), wait=False)

        time.sleep(max(0, dt - (time.perf_counter() - t_loop_start)))
except KeyboardInterrupt:
    print("\nstopping (user interrupt)")
finally:
    arm.set_state(4)
    arm.set_mode(0)   # restore mode 0 so the arm is left in a universally-supported state
    arm.set_state(4)
    arm.disconnect()
    for c in cams.values():
        c.release()
    async_chunker.shutdown()
