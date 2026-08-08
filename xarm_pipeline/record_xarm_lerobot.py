#!/usr/bin/env python3
"""
record_xarm_lerobot.py
Record synchronized (wrist RealSense frame, side C922 frame, xArm7 state) tuples
straight into a native LeRobot v3.0 dataset — no post-hoc conversion.

Cameras
-------
  observation.images.wrist : Intel RealSense D435if, arm-mounted (moving view)
  observation.images.side  : Logitech C922 Pro, static third-person view

The arm is only ever READ (get_servo_angle). Motion and teach mode are never
enabled, so a non-functional joint is harmless — it just logs its reported value.

Modes
-----
  --dry-run        No hardware. Synthesizes both camera streams + a smooth 7-DoF
                   trajectory and exercises the full LeRobot write path.
  --arm-ip <ip>    Read xArm7 joint state live.
  cameras are on unless --no-wrist / --no-side.

Examples
--------
  # Validate everything today, zero hardware:
  python record_xarm_lerobot.py --dry-run --episodes 2 --steps 60

  # Both cameras, no arm yet (10s):
  python record_xarm_lerobot.py --no-arm --duration 10

  # Full live capture once arm + USB-3 cable are ready:
  python record_xarm_lerobot.py --arm-ip 192.168.1.223 --task "pick up the cube"

Notes
-----
* C922 is forced to MJPG or it drops to ~5 fps at speed. It was index 3 on the
  Windows machine; override with --side-index, or pin it by name with
  --side-name "c922" (Windows/pygrabber).
* action[t] = state[t+1] (one-step lookahead) — the proxy action when only
  observing state. Edit build_action() when you add real teleop commands.
"""
import argparse
import platform
import sys
import time

import numpy as np

# --- LeRobot import (robust across a few versions) ---
LeRobotDataset = None
for _imp in (
    "from lerobot.datasets import LeRobotDataset",
    "from lerobot.datasets.lerobot_dataset import LeRobotDataset",
    "from lerobot.common.datasets.lerobot_dataset import LeRobotDataset",
):
    try:
        exec(_imp)
        break
    except ImportError:
        continue
if LeRobotDataset is None:
    raise SystemExit("Could not import LeRobotDataset. Is `lerobot` installed in this env?")


def parse_args():
    p = argparse.ArgumentParser(description="Record xArm7 + dual camera into a LeRobot v3.0 dataset")
    # dataset
    p.add_argument("--repo-id", default="ulas/xarm7_test")
    p.add_argument("--root", default="lerobot_recordings")
    p.add_argument("--task", default="test recording")
    p.add_argument("--fps", type=int, default=30)
    # episodes
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--steps", type=int, default=60, help="frames per episode in --dry-run")
    p.add_argument("--duration", type=float, default=0, help="seconds per live episode (0 = until 'q')")
    # wrist camera (RealSense)
    p.add_argument("--no-wrist", action="store_true")
    p.add_argument("--wrist-w", type=int, default=640)
    p.add_argument("--wrist-h", type=int, default=480)
    p.add_argument("--warmup", type=int, default=30, help="RealSense frames to drop for auto-exposure")
    # side camera (C922)
    p.add_argument("--no-side", action="store_true")
    p.add_argument("--side-index", type=int, default=3, help="OpenCV/DirectShow index of the C922")
    p.add_argument("--side-name", default=None, help="substring to find the C922 by name (Windows)")
    p.add_argument("--side-w", type=int, default=640)
    p.add_argument("--side-h", type=int, default=480)
    # arm
    p.add_argument("--arm-ip", default=None, help="xArm7 controller IP; omit to skip the arm")
    p.add_argument("--no-arm", action="store_true")
    p.add_argument("--gripper", action="store_true", help="append gripper position as an 8th state dim")
    p.add_argument("--state-units", choices=["rad", "deg"], default="rad")
    # misc
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-preview", dest="preview", action="store_false")
    return p.parse_args()


# ----------------------------------------------------------------------------
# Camera sources  (each exposes .shape=(h,w,3), .read()->HWC uint8 RGB, .close())
# ----------------------------------------------------------------------------
class RealSenseSource:
    def __init__(self, w, h, fps, warmup):
        import pyrealsense2 as rs
        self.shape = (h, w, 3)
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)
        self.pipeline.start(cfg)
        dev = rs.context().query_devices()[0]
        try:
            usb = dev.get_info(rs.camera_info.usb_type_descriptor)
            print(f"  wrist: {dev.get_info(rs.camera_info.name)}  USB link: {usb}")
            if usb.startswith("2"):
                print("    !! USB 2.x — expect stalls/drops. Use the USB-3 cable for real capture.")
        except Exception:
            pass
        for _ in range(warmup):
            self.pipeline.wait_for_frames()

    def read(self):
        frames = self.pipeline.wait_for_frames()
        c = frames.get_color_frame()
        return np.asanyarray(c.get_data()) if c else None

    def close(self):
        self.pipeline.stop()


class OpenCVSource:
    """Logitech C922 (or any UVC webcam). Forces MJPG so it holds frame rate."""
    def __init__(self, index, name, w, h, fps):
        import cv2
        self.cv2 = cv2
        self.shape = (h, w, 3)
        if name and platform.system() == "Windows":
            index = self._find_by_name(name, index)
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # critical for the C922
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open side camera at index {index}.")
        print(f"  side: opened index {index} ({int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}"
              f"x{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})")

    @staticmethod
    def _find_by_name(name, fallback):
        try:
            from pygrabber.dshow_graph import FilterGraph
            for i, dev in enumerate(FilterGraph().get_input_devices()):
                if name.lower() in dev.lower():
                    print(f"  side: matched '{dev}' at index {i}")
                    return i
        except Exception as e:
            print(f"  side: name lookup failed ({e}); using index {fallback}")
        return fallback

    def read(self):
        ok, bgr = self.cap.read()
        if not ok:
            return None
        h, w = self.shape[:2]
        if bgr.shape[0] != h or bgr.shape[1] != w:
            bgr = self.cv2.resize(bgr, (w, h))
        return self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)

    def close(self):
        self.cap.release()


class SyntheticSource:
    def __init__(self, w, h, phase=0):
        self.shape = (h, w, 3)
        self.w, self.h, self.t, self.phase = w, h, 0, phase

    def read(self):
        x = ((np.linspace(0, 255, self.w).astype(np.int64) + self.t * 4 + self.phase) % 256).astype(np.uint8)
        img = np.tile(x, (self.h, 1)).astype(np.uint8)
        rgb = np.stack([img, np.roll(img, 40, 1), np.roll(img, 80, 1)], axis=-1)
        self.t += 1
        return rgb

    def close(self):
        pass


# ----------------------------------------------------------------------------
# Arm  (READ ONLY)
# ----------------------------------------------------------------------------
class XArmSource:
    def __init__(self, ip, use_radians, gripper):
        from xarm.wrapper import XArmAPI
        self.use_radians, self.gripper, self._warned = use_radians, gripper, False
        print(f"  arm: connecting to {ip} (read-only)...")
        self.arm = XArmAPI(ip, is_radian=use_radians)
        # No motion_enable / set_mode / set_state — reading angles is safe with a dead joint.

    def read(self):
        code, angles = self.arm.get_servo_angle(is_radian=self.use_radians)
        if code != 0 or angles is None:
            if not self._warned:
                print(f"  [arm] get_servo_angle code {code}; logging zeros for bad reads.")
                self._warned = True
            angles = [0.0] * 7
        state = list(angles[:7])
        if self.gripper:
            gc, gp = self.arm.get_gripper_position()
            state.append(float(gp) if gc == 0 and gp is not None else 0.0)
        arr = np.asarray(state, dtype=np.float32)
        return np.nan_to_num(arr, nan=0.0)

    def close(self):
        try:
            self.arm.disconnect()
        except Exception:
            pass


class SyntheticArm:
    def __init__(self, dim):
        self.dim, self.t = dim, 0

    def read(self):
        v = 0.4 * np.sin(0.05 * self.t + np.arange(self.dim))
        self.t += 1
        return v.astype(np.float32)

    def close(self):
        pass


# ----------------------------------------------------------------------------
def main():
    args = parse_args()
    state_dim = 8 if args.gripper else 7
    joint_names = [f"joint_{i+1}" for i in range(7)] + (["gripper"] if args.gripper else [])

    use_wrist = not args.no_wrist
    use_side = not args.no_side
    use_arm = not (args.no_arm or (args.arm_ip is None and not args.dry_run))

    # --- build camera sources keyed by their dataset image key ---
    cameras = {}
    print("Opening sources...")
    if args.dry_run:
        if use_wrist:
            cameras["observation.images.wrist"] = SyntheticSource(args.wrist_w, args.wrist_h, phase=0)
        if use_side:
            cameras["observation.images.side"] = SyntheticSource(args.side_w, args.side_h, phase=128)
        arm = SyntheticArm(state_dim) if use_arm else None
        print("DRY RUN: synthesizing all streams, no hardware touched.")
    else:
        if use_wrist:
            cameras["observation.images.wrist"] = RealSenseSource(
                args.wrist_w, args.wrist_h, args.fps, args.warmup)
        if use_side:
            cameras["observation.images.side"] = OpenCVSource(
                args.side_index, args.side_name, args.side_w, args.side_h, args.fps)
        arm = XArmSource(args.arm_ip, args.state_units == "rad", args.gripper) if use_arm else None

    # --- feature schema ---
    features = {}
    for key, src in cameras.items():
        h, w, _ = src.shape
        features[key] = {"dtype": "video", "shape": (h, w, 3),
                         "names": ["height", "width", "channels"]}
    if use_arm:
        features["observation.state"] = {"dtype": "float32", "shape": (state_dim,), "names": joint_names}
        features["action"] = {"dtype": "float32", "shape": (state_dim,), "names": joint_names}

    print(f"Creating LeRobot dataset '{args.repo_id}' at {args.root}/ (fps={args.fps})")
    print(f"  cameras: {list(cameras) or 'none'} | arm state dim: {state_dim if use_arm else 'none'}")

    import os
    if os.path.isdir(args.root) and os.path.isdir(os.path.join(args.root, "meta")):
        print(f"  existing dataset found at {args.root} — opening to APPEND new episodes")
        dataset = LeRobotDataset.resume(repo_id=args.repo_id, root=args.root)
        existing_features = set(dataset.features.keys())
        expected_features = set(features.keys())
        missing = expected_features - existing_features
        if missing:
            raise SystemExit(
                f"Feature mismatch: this run wants {sorted(missing)} but the existing "
                f"dataset at {args.root} doesn't have them. Cameras/arm flags must match "
                f"every session, or use a different --root for a new dataset.")
    else:
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id, fps=args.fps, features=features, robot_type="xarm7", root=args.root)

    preview = args.preview and len(cameras) > 0
    if preview:
        import cv2

    def build_action(next_state):
        return next_state  # action[t] = state[t+1]

    try:
        for ep in range(args.episodes):
            if not args.dry_run and sys.stdin.isatty() and args.episodes > 1:
                input(f"\n[episode {ep+1}/{args.episodes}] set up, press Enter to record...")
            print(f"Recording episode {ep+1}/{args.episodes}{'  (q to stop)' if preview else ''}")

            pending, pending_state, n = None, None, 0
            start, period = time.time(), 1.0 / args.fps
            while True:
                loop_t = time.time()
                imgs = {k: src.read() for k, src in cameras.items()}
                if any(v is None for v in imgs.values()):
                    continue
                state = arm.read() if use_arm else None

                frame = {"task": args.task}
                frame.update(imgs)
                if use_arm:
                    frame["observation.state"] = state
                    if pending is not None:
                        pending["action"] = build_action(state)
                        dataset.add_frame(pending)
                        n += 1
                    pending, pending_state = frame, state
                else:
                    dataset.add_frame(frame)
                    n += 1

                if preview:
                    tiles = []
                    for k, rgb in imgs.items():
                        v = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        cv2.putText(v, k.split(".")[-1], (8, 22),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        tiles.append(v)
                    hmin = min(t.shape[0] for t in tiles)
                    tiles = [cv2.resize(t, (int(t.shape[1] * hmin / t.shape[0]), hmin)) for t in tiles]
                    view = np.hstack(tiles)
                    if use_arm:
                        txt = " ".join(f"{a:+.2f}" for a in state[:7])
                        cv2.putText(view, txt, (8, hmin - 12),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    cv2.imshow("recording (q=stop)", view)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                if args.dry_run and n >= args.steps:
                    break
                if args.duration and (time.time() - start) >= args.duration:
                    break
                sleep = period - (time.time() - loop_t)
                if sleep > 0:
                    time.sleep(sleep)

            if use_arm and pending is not None:
                pending["action"] = build_action(pending_state)
                dataset.add_frame(pending)
                n += 1

            dataset.save_episode()
            dur = time.time() - start
            print(f"  saved episode {ep+1}: {n} frames, {dur:.1f}s (~{n/max(dur,1e-6):.1f} fps)")

    except KeyboardInterrupt:
        print("\nInterrupted — finalizing what was recorded...")
    finally:
        for src in cameras.values():
            src.close()
        if arm:
            arm.close()
        if preview:
            import cv2
            cv2.destroyAllWindows()
        if hasattr(dataset, "finalize"):   # v3.0: required or parquet stays incomplete
            dataset.finalize()
        print(f"\nDone. Native LeRobot dataset at: {args.root}/")
        print("Inspect:  python -c \"from lerobot.datasets import LeRobotDataset;"
              f" d=LeRobotDataset('{args.repo_id}', root='{args.root}');"
              " print(d.num_episodes, d.num_frames, d.features)\"")


if __name__ == "__main__":
    main()