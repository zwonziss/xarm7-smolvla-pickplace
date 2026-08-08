#!/usr/bin/env python3
"""
record_kinesthetic.py
Kinesthetic (hand-guided) teleop recording for the xArm7: puts the arm into
gravity-compensated freedrive (mode 2) so you can physically move it by hand,
while a keyboard toggle commands the gripper open/closed in real time. Frames +
state + gripper command are logged into the SAME LeRobot v3.0 dataset used by
record_xarm_lerobot.py (appends if it already exists).

>>> BEFORE YOU RUN THIS <<<
1. Set the correct TCP payload (gripper mass/inertia) in UFACTORY Studio first.
   Skipping this makes gravity compensation wrong -> the arm drifts/sags.
2. A genuinely faulty joint (motor/encoder fault, not just motion commands) can
   make motion_enable / set_mode(2) itself error out, even though pure state
   READING (previous script) never touched motion. Enable freedrive cautiously
   the first time and watch the terminal/E-stop for arm errors.
3. Keep a hand near the E-stop for the first attempt on any joint you're unsure
   about.

Controls (focus the terminal window)
-------------------------------------
  r        start a new episode (recording begins)
  e        end/save the current episode
  g        toggle gripper open <-> closed (real commanded action, logged)
  t        set the task/instruction string for the NEXT episode
  q        quit: disable freedrive, finalize dataset, exit

Usage
-----
  python record_kinesthetic.py --arm-ip 192.168.1.223 --side-name c922
  python record_kinesthetic.py --arm-ip 192.168.1.223 --side-name c922 \
      --gripper-open 850 --gripper-close 0 --root lerobot_recordings

Notes
-----
* Point --root at the same folder as record_xarm_lerobot.py to keep growing one dataset.
* Gripper action is the real commanded target (you're driving it live). Arm-joint
  action uses action[t] = state[t+1], the standard convention for kinesthetic demos.
"""
import argparse
import os
import sys
import threading
import time

import numpy as np

# Reuse camera/arm plumbing from the other recorder -- run this from the same folder.
from record_xarm_lerobot import RealSenseSource, OpenCVSource, SyntheticSource  # noqa: F401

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

try:
    from xarm.wrapper import XArmAPI
except ImportError:
    raise SystemExit("xArm SDK not found. `pip install xarm-python-sdk` in this env.")


def parse_args():
    p = argparse.ArgumentParser(description="Kinesthetic teaching recorder for xArm7")
    p.add_argument("--repo-id", default="ulas/xarm7_test")
    p.add_argument("--root", default="lerobot_recordings")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--arm-ip", required=True)
    p.add_argument("--state-units", choices=["rad", "deg"], default="rad")
    # cameras
    p.add_argument("--no-wrist", action="store_true")
    p.add_argument("--wrist-w", type=int, default=640)
    p.add_argument("--wrist-h", type=int, default=480)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--no-side", action="store_true")
    p.add_argument("--side-index", type=int, default=3)
    p.add_argument("--side-name", default=None)
    p.add_argument("--side-w", type=int, default=640)
    p.add_argument("--side-h", type=int, default=480)
    # gripper
    p.add_argument("--gripper-open", type=float, default=850.0)
    p.add_argument("--gripper-close", type=float, default=0.0)
    p.add_argument("--gripper-speed", type=float, default=2000.0)
    p.add_argument("--task", default="kinesthetic demo")
    p.add_argument("--no-preview", dest="preview", action="store_false")
    return p.parse_args()


class KeyListener:
    """Non-blocking single-key capture, cross-platform (pynput)."""
    def __init__(self):
        from pynput import keyboard
        self._pressed = None
        self._lock = threading.Lock()

        def on_press(key):
            try:
                ch = key.char
            except AttributeError:
                return
            with self._lock:
                self._pressed = ch

        self._listener = keyboard.Listener(on_press=on_press)
        self._listener.start()

    def pop(self):
        with self._lock:
            k, self._pressed = self._pressed, None
        return k

    def close(self):
        self._listener.stop()


class FreedriveArm:
    """Gravity-compensated hand-guiding + real gripper commands. Reads state, never commands joints."""
    def __init__(self, ip, use_radians, gripper_open, gripper_close, gripper_speed):
        self.use_radians = use_radians
        self.gopen, self.gclose, self.gspeed = gripper_open, gripper_close, gripper_speed
        self.gripper_is_open = True
        print(f"Connecting to xArm7 at {ip}...")
        self.arm = XArmAPI(ip, is_radian=use_radians)
        self.arm.clean_error()
        self.arm.clean_warn()
        self.arm.motion_enable(enable=True)

        print("Enabling gravity-compensated freedrive (mode 2)...")
        print("  (make sure TCP payload was set correctly in UFACTORY Studio first)")
        code = self.arm.set_mode(2)
        code2 = self.arm.set_state(0)
        if code != 0 or code2 != 0:
            raise SystemExit(
                f"Failed to enter freedrive (set_mode={code}, set_state={code2}). "
                "This can mean a joint has a real motor/encoder fault, not just a "
                "motion-command issue. Check arm error state in UFACTORY Studio before retrying.")

        try:
            self.arm.set_gripper_enable(True)
            self.arm.set_gripper_mode(0)
            self.arm.set_gripper_speed(gripper_speed)
            self.set_gripper(open_=True)  # start open
        except Exception as e:
            print(f"  [warn] gripper init failed ({e}); continuing without gripper control.")

    def set_gripper(self, open_):
        target = self.gopen if open_ else self.gclose
        self.arm.set_gripper_position(target, wait=False)
        self.gripper_is_open = open_
        return target

    def toggle_gripper(self):
        return self.set_gripper(not self.gripper_is_open)

    def read(self):
        code, angles = self.arm.get_servo_angle(is_radian=self.use_radians)
        if code != 0 or angles is None:
            angles = [0.0] * 7
        gcode, gpos = self.arm.get_gripper_position()
        gpos = float(gpos) if gcode == 0 and gpos is not None else (
            self.gopen if self.gripper_is_open else self.gclose)
        arr = np.asarray(list(angles[:7]) + [gpos], dtype=np.float32)
        return np.nan_to_num(arr, nan=0.0)

    def close(self):
        print("Disabling freedrive and disconnecting...")
        try:
            self.arm.set_mode(0)
            self.arm.set_state(0)
            self.arm.motion_enable(enable=False)
            self.arm.disconnect()
        except Exception:
            pass


def main():
    args = parse_args()
    state_dim = 8
    joint_names = [f"joint_{i+1}" for i in range(7)] + ["gripper"]
    use_wrist, use_side = not args.no_wrist, not args.no_side

    print("Opening cameras...")
    cameras = {}
    if use_wrist:
        cameras["observation.images.wrist"] = RealSenseSource(
            args.wrist_w, args.wrist_h, args.fps, args.warmup)
    if use_side:
        cameras["observation.images.side"] = OpenCVSource(
            args.side_index, args.side_name, args.side_w, args.side_h, args.fps)

    arm = FreedriveArm(args.arm_ip, args.state_units == "rad",
                        args.gripper_open, args.gripper_close, args.gripper_speed)

    features = {}
    for key, src in cameras.items():
        h, w, _ = src.shape
        features[key] = {"dtype": "video", "shape": (h, w, 3),
                         "names": ["height", "width", "channels"]}
    features["observation.state"] = {"dtype": "float32", "shape": (state_dim,), "names": joint_names}
    features["action"] = {"dtype": "float32", "shape": (state_dim,), "names": joint_names}

    if os.path.isdir(args.root) and os.path.isdir(os.path.join(args.root, "meta")):
        print(f"Existing dataset at {args.root} -- opening to APPEND episodes")
        dataset = LeRobotDataset.resume(repo_id=args.repo_id, root=args.root)
    else:
        print(f"Creating new dataset '{args.repo_id}' at {args.root}/")
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id, fps=args.fps, features=features, robot_type="xarm7", root=args.root)

    preview = args.preview and len(cameras) > 0
    if preview:
        import cv2

    keys = KeyListener()
    task = args.task
    recording = False
    pending, pending_state = None, None
    ep_count, n = 0, 0
    print("\nReady.  r=start episode  e=end episode  g=toggle gripper  t=set task  q=quit\n"
          f"Current task: '{task}'")

    try:
        period = 1.0 / args.fps
        while True:
            loop_t = time.time()
            key = keys.pop()

            if key == "q":
                break
            elif key == "t":
                print(f"Enter new task string (current: '{task}'):")
                task = input("> ").strip() or task
                print(f"Task set to: '{task}'")
            elif key == "g":
                target = arm.toggle_gripper()
                print(f"Gripper -> {'OPEN' if arm.gripper_is_open else 'CLOSED'} (target {target})")
            elif key == "r" and not recording:
                recording, n, pending, pending_state = True, 0, None, None
                print(f"\n>>> Recording episode {ep_count+1}  task='{task}'")
            elif key == "e" and recording:
                if pending is not None:
                    pending["action"] = pending_state  # duplicate final state as its own action
                    dataset.add_frame(pending)
                    n += 1
                dataset.save_episode()
                ep_count += 1
                recording = False
                print(f"<<< Saved episode {ep_count}: {n} frames")

            imgs = {k: src.read() for k, src in cameras.items()}
            state = arm.read()

            if recording and all(v is not None for v in imgs.values()):
                frame = {"task": task, "observation.state": state}
                frame.update(imgs)
                if pending is not None:
                    pending["action"] = state  # action[t] = state[t+1]
                    dataset.add_frame(pending)
                    n += 1
                pending, pending_state = frame, state

            if preview:
                tiles = []
                for k, rgb in imgs.items():
                    if rgb is None:
                        continue
                    v = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    cv2.putText(v, k.split(".")[-1], (8, 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    tiles.append(v)
                if tiles:
                    hmin = min(t.shape[0] for t in tiles)
                    tiles = [cv2.resize(t, (int(t.shape[1] * hmin / t.shape[0]), hmin)) for t in tiles]
                    view = np.hstack(tiles)
                    status = f"{'REC ' + str(n) if recording else 'idle'}  grip={'OPEN' if arm.gripper_is_open else 'CLOSE'}"
                    color = (0, 0, 255) if recording else (200, 200, 200)
                    cv2.putText(view, status, (8, view.shape[0] - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    cv2.imshow("kinesthetic recording  (focus terminal for keys)", view)
                    cv2.waitKey(1)

            sleep = period - (time.time() - loop_t)
            if sleep > 0:
                time.sleep(sleep)

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if recording and pending is not None:
            pending["action"] = pending_state
            dataset.add_frame(pending)
            dataset.save_episode()
            print("Saved in-progress episode before exit.")
        keys.close()
        for src in cameras.values():
            src.close()
        arm.close()
        if preview:
            import cv2
            cv2.destroyAllWindows()
        if hasattr(dataset, "finalize"):
            dataset.finalize()
        print(f"\nDone. {ep_count} episode(s) recorded this session.")
        print(f"Dataset at: {args.root}/  (repo_id={args.repo_id})")


if __name__ == "__main__":
    main()