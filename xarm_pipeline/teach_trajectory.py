#!/usr/bin/env python3
"""
teach_trajectory.py  --  PHASE 1: kinesthetic teaching (no cameras, no dataset)

Puts the xArm7 into gravity-compensated freedrive so you can hand-guide it, and
logs the joint trajectory + your gripper toggle timing to a .npz file. Nothing
is written to the LeRobot dataset here -- that happens in replay_record.py,
once the arm re-drives this trajectory on its own with the cameras rolling.

>>> BEFORE YOU RUN THIS <<<
Set the correct TCP payload (gripper + camera mass/COM) in UFACTORY Studio
first, using the auto-identification wizard with the FINAL mounted config.

Controls
--------
  Keyboard (focus the terminal window)
    r   start recording a new trajectory
    g   toggle gripper target (open<->closed) at this instant
    t   set/rename the task string for the NEXT trajectory
    e   end + save the current trajectory to disk
    q   quit (disables freedrive, disconnects)
  Mouse (works from anywhere, no need to focus the terminal -- handy since
  both hands are usually busy hand-guiding the arm)
    back    button (rear/"x1" side button)    same as r/e: toggles recording
            start <-> end+save
    forward button (front/"x2" side button)   same as g: toggles the gripper

Post-processing
---------------
  Before saving, joint_traj is smoothed with a Savitzky-Golay filter to remove
  hand-tremor jitter (replay_record.py re-drives it verbatim, so a noisy teach
  becomes a jerky replay otherwise). gripper_target is a step signal and is
  left unfiltered. Tune with --filter-window / --filter-polyorder, or disable
  with --filter-window 0.

Usage
-----
  python teach_trajectory.py --arm-ip 192.168.1.223
  python teach_trajectory.py --arm-ip 192.168.1.223 --out trajectories --fps 30

Output
------
  trajectories/traj_000.npz, traj_001.npz, ...
  each containing: joint_traj (N,7) float32, gripper_target (N,) float32,
  fps (float), task (str)
"""
import argparse
import os
import threading
import time

import numpy as np

try:
    from xarm.wrapper import XArmAPI
except ImportError:
    raise SystemExit("xArm SDK not found. `pip install xarm-python-sdk` in this env.")

try:
    from scipy.signal import savgol_filter
except ImportError:
    raise SystemExit("scipy not found. `pip install scipy` in this env.")


def parse_args():
    p = argparse.ArgumentParser(description="Kinesthetic trajectory teaching (no cameras)")
    p.add_argument("--arm-ip", required=True)
    p.add_argument("--out", default="trajectories")
    p.add_argument("--fps", type=float, default=30.0, help="joint-logging rate")
    p.add_argument("--state-units", choices=["rad", "deg"], default="rad")
    p.add_argument("--gripper-open", type=float, default=850.0)
    p.add_argument("--gripper-close", type=float, default=0.0)
    p.add_argument("--gripper-speed", type=float, default=2000.0)
    p.add_argument("--task", default="pick up the object")
    p.add_argument("--filter-window", type=int, default=11,
                    help="Savitzky-Golay smoothing window length in samples (odd; 0 disables filtering)")
    p.add_argument("--filter-polyorder", type=int, default=3,
                    help="Savitzky-Golay polynomial order (must be < filter-window)")
    p.add_argument("--no-mouse", action="store_true", help="disable mouse back/forward button controls")
    return p.parse_args()


class KeyListener:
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


class MouseListener:
    """Non-blocking capture of the mouse side buttons (pynput), so recording
    can be toggled and the gripper driven without touching the keyboard.
      back    (rear "x1" button)    -> 'back'   (toggle recording, like r/e)
      forward (front "x2" button)   -> 'forward' (toggle gripper, like g)
    """
    def __init__(self):
        from pynput import mouse
        self._pending = None
        self._lock = threading.Lock()
        self._button_map = {}
        if hasattr(mouse.Button, "x1"):
            self._button_map[mouse.Button.x1] = "back"
        if hasattr(mouse.Button, "x2"):
            self._button_map[mouse.Button.x2] = "forward"
        if not self._button_map:
            raise RuntimeError("this pynput build exposes no x1/x2 side buttons")

        def on_click(x, y, button, pressed):
            if not pressed:
                return
            action = self._button_map.get(button)
            if action is None:
                return
            with self._lock:
                self._pending = action

        self._listener = mouse.Listener(on_click=on_click)
        self._listener.start()

    def pop(self):
        with self._lock:
            action, self._pending = self._pending, None
        return action

    def close(self):
        self._listener.stop()


def next_index(out_dir):
    if not os.path.isdir(out_dir):
        return 0
    existing = [f for f in os.listdir(out_dir) if f.startswith("traj_") and f.endswith(".npz")]
    if not existing:
        return 0
    nums = [int(f[5:-4]) for f in existing if f[5:-4].isdigit()]
    return (max(nums) + 1) if nums else 0


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    use_radians = args.state_units == "rad"

    print(f"Connecting to xArm7 at {args.arm_ip}...")
    arm = XArmAPI(args.arm_ip, is_radian=use_radians)
    arm.clean_error()
    arm.clean_warn()
    arm.motion_enable(enable=True)

    print("Enabling gravity-compensated freedrive (mode 2)...")
    print("  (confirm TCP payload was identified/applied with camera+gripper mounted)")
    c1 = arm.set_mode(2)
    c2 = arm.set_state(0)
    if c1 != 0 or c2 != 0:
        arm.disconnect()
        raise SystemExit(
            f"Failed to enter freedrive (set_mode={c1}, set_state={c2}). "
            "Check arm error/warn state in UFACTORY Studio before retrying -- "
            "this can indicate a real fault on the problem joint, not just a config issue.")

    try:
        arm.set_gripper_enable(True)
        arm.set_gripper_mode(0)
        arm.set_gripper_speed(args.gripper_speed)
        arm.set_gripper_position(args.gripper_open, wait=False)
        gripper_is_open = True
        gripper_ok = True
    except Exception as e:
        print(f"  [warn] gripper init failed ({e}); teaching without gripper logging.")
        gripper_is_open = True
        gripper_ok = False

    keys = KeyListener()
    mouse = None
    if not args.no_mouse:
        try:
            mouse = MouseListener()
            print("Mouse controls active: back button=toggle recording, forward button=toggle gripper")
        except Exception as e:
            print(f"  [warn] mouse listener unavailable ({e}); keyboard-only control.")

    task = args.task
    idx = next_index(args.out)
    recording = False
    joints_log, gripper_log = [], []
    period = 1.0 / args.fps

    print(f"\nReady.  r/e=start/end (or mouse back)  g=toggle gripper (or mouse forward)  t=set task  q=quit")
    print(f"Current task: '{task}'  |  next file: traj_{idx:03d}.npz\n")

    try:
        while True:
            loop_t = time.time()
            key = keys.pop()
            mact = mouse.pop() if mouse else None

            if key == "q":
                break
            elif key == "t":
                print(f"Enter new task string (current: '{task}'):")
                task = input("> ").strip() or task
                print(f"Task set to: '{task}'")
            elif (key == "g" or mact == "forward") and gripper_ok:
                gripper_is_open = not gripper_is_open
                target = args.gripper_open if gripper_is_open else args.gripper_close
                arm.set_gripper_position(target, wait=False)
                print(f"Gripper -> {'OPEN' if gripper_is_open else 'CLOSED'} (target {target})")
            elif (key == "r" or mact == "back") and not recording:
                recording = True
                joints_log, gripper_log = [], []
                print(f"\n>>> Teaching trajectory {idx:03d}  task='{task}'  -- hand-guide the arm now")
            elif (key == "e" or mact == "back") and recording:
                recording = False
                if len(joints_log) < 2:
                    print("  too short, discarding.")
                else:
                    joint_traj = np.asarray(joints_log, dtype=np.float32)
                    window = args.filter_window
                    if window and window > 1:
                        window = window + 1 if window % 2 == 0 else window  # savgol needs odd window
                        if joint_traj.shape[0] >= window and window > args.filter_polyorder:
                            joint_traj = savgol_filter(
                                joint_traj, window_length=window,
                                polyorder=args.filter_polyorder, axis=0).astype(np.float32)
                            print(f"  applied Savitzky-Golay filter (window={window}, "
                                  f"polyorder={args.filter_polyorder})")
                        else:
                            print(f"  [warn] trajectory too short ({joint_traj.shape[0]} steps) "
                                  f"for filter window={window}; saving unfiltered.")
                    path = os.path.join(args.out, f"traj_{idx:03d}.npz")
                    np.savez(path,
                             joint_traj=joint_traj,
                             gripper_target=np.asarray(gripper_log, dtype=np.float32),
                             fps=args.fps, task=task)
                    print(f"<<< Saved {path}  ({len(joints_log)} steps, {len(joints_log)/args.fps:.1f}s)")
                    idx += 1
                joints_log, gripper_log = [], []

            if recording:
                code, angles = arm.get_servo_angle(is_radian=use_radians)
                if code == 0 and angles is not None:
                    joints_log.append(angles[:7])
                    gripper_log.append(args.gripper_open if gripper_is_open else args.gripper_close)

            sleep = period - (time.time() - loop_t)
            if sleep > 0:
                time.sleep(sleep)

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        keys.close()
        if mouse:
            mouse.close()
        print("Disabling freedrive and disconnecting...")
        try:
            arm.set_mode(0)
            arm.set_state(0)
            arm.motion_enable(enable=False)
            arm.disconnect()
        except Exception:
            pass
        print(f"Done. {idx} trajectory file(s) in {args.out}/")


if __name__ == "__main__":
    main()