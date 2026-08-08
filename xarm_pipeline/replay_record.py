#!/usr/bin/env python3
"""
replay_record.py  --  PHASE 2: autonomous replay + clean recording

Loads a trajectory file saved by teach_trajectory.py and has the xArm7 re-drive
it AUTONOMOUSLY (position/servo mode, mode 1 -- no hands on the arm), while
both cameras + arm state/action are recorded into the LeRobot v3.0 dataset.
Appends to the dataset at --root if it already exists (same as the other
recorders), so repeated replays of many taught trajectories build one dataset.

Because the arm is driving itself here, "action" is the actual COMMANDED
target for that tick (from the taught trajectory), and "observation.state" is
the ACTUAL measured state read back at that tick -- a cleaner action/state
split than pure hand-guided recording, since here we truly know the command.

>>> SAFETY <<<
The arm will move on its own. Clear the workspace of anything you don't want
hit, and keep a hand near the E-stop the first time you replay any new
trajectory -- a bad teach (jerky hand motion) replays as a bad, possibly fast,
autonomous motion.

Usage
-----
  # Replay every trajectory in trajectories/ once each, recording all of them:
  python replay_record.py --arm-ip 192.168.1.223 --side-name c922 --traj-dir trajectories

  # Replay ONE trajectory file, 3 times (3 recorded episodes of the same demo):
  python replay_record.py --arm-ip 192.168.1.223 --side-name c922 \
      --traj-file trajectories/traj_000.npz --repeats 3

  # Dry-run the motion with no cameras/dataset, just to sanity check playback:
  python replay_record.py --arm-ip 192.168.1.223 --traj-dir trajectories --no-record
"""
import argparse
import glob
import os
import time

import numpy as np

from record_xarm_lerobot import RealSenseSource, OpenCVSource  # reuse camera plumbing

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

try:
    from xarm.wrapper import XArmAPI
except ImportError:
    raise SystemExit("xArm SDK not found. `pip install xarm-python-sdk` in this env.")


def parse_args():
    p = argparse.ArgumentParser(description="Autonomous replay + clean recording for xArm7")
    p.add_argument("--repo-id", default="ulas/xarm7_test")
    p.add_argument("--root", default="lerobot_recordings")
    p.add_argument("--arm-ip", required=True)
    p.add_argument("--state-units", choices=["rad", "deg"], default="rad")
    # trajectory source
    p.add_argument("--traj-dir", default=None, help="replay every traj_*.npz in this folder once each")
    p.add_argument("--traj-file", default=None, help="replay just this one file")
    p.add_argument("--repeats", type=int, default=1, help="times to repeat each trajectory")
    # motion
    p.add_argument("--speed", type=float, default=4.0, help="deg/s (or rad/s if --state-units rad) cap for servo_angle_j")
    p.add_argument("--accel", type=float, default=40.0, help="deg/s^2 (or rad/s^2) for the smooth start-pose move")
    p.add_argument("--settle", type=float, default=1.5, help="seconds to pause before recording starts, after moving to the trajectory's first pose")
    p.add_argument("--gripper-speed", type=float, default=2000.0)
    # cameras
    p.add_argument("--no-wrist", action="store_true")
    p.add_argument("--wrist-w", type=int, default=640)
    p.add_argument("--wrist-h", type=int, default=480)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--no-side", action="store_true")
    p.add_argument("--side-index", type=int, default=1)
    p.add_argument("--side-name", default=None)
    p.add_argument("--side-w", type=int, default=640)
    p.add_argument("--side-h", type=int, default=480)
    p.add_argument("--no-preview", dest="preview", action="store_false")
    p.add_argument("--no-record", action="store_true", help="dry-run the motion only, no cameras/dataset")
    return p.parse_args()


def load_trajectories(args):
    if args.traj_file:
        files = [args.traj_file]
    elif args.traj_dir:
        files = sorted(glob.glob(os.path.join(args.traj_dir, "traj_*.npz")))
    else:
        raise SystemExit("Pass either --traj-file or --traj-dir.")
    if not files:
        raise SystemExit("No trajectory files found.")
    return files


def main():
    args = parse_args()
    files = load_trajectories(args)
    use_radians = args.state_units == "rad"
    state_dim = 8
    joint_names = [f"joint_{i+1}" for i in range(7)] + ["gripper"]

    print(f"Connecting to xArm7 at {args.arm_ip}...")
    arm = XArmAPI(args.arm_ip, is_radian=use_radians)
    arm.clean_error()
    arm.clean_warn()
    arm.motion_enable(enable=True)
    arm.set_gripper_enable(True)
    arm.set_gripper_mode(0)
    arm.set_gripper_speed(args.gripper_speed)

    record = not args.no_record
    cameras, dataset = {}, None
    if record:
        print("Opening cameras...")
        if not args.no_wrist:
            cameras["observation.images.wrist"] = RealSenseSource(
                args.wrist_w, args.wrist_h, 30, args.warmup)
        if not args.no_side:
            cameras["observation.images.side"] = OpenCVSource(
                args.side_index, args.side_name, args.side_w, args.side_h, 30)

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
            fps_guess = 30
            dataset = LeRobotDataset.create(
                repo_id=args.repo_id, fps=fps_guess, features=features,
                robot_type="xarm7", root=args.root)

    preview = record and args.preview and len(cameras) > 0
    if preview:
        import cv2

    print("Arm ready. Mode will be switched per-trajectory (mode 0 for the start move, mode 1 for streaming).")

    try:
        for path in files:
            data = np.load(path, allow_pickle=True)
            joint_traj = data["joint_traj"]          # (N,7)
            gripper_target = data["gripper_target"]  # (N,)
            fps = float(data["fps"])
            task = str(data["task"])
            n_steps = joint_traj.shape[0]
            period = 1.0 / fps

            for rep in range(args.repeats):
                print(f"\n=== Replaying {os.path.basename(path)}  "
                      f"(rep {rep+1}/{args.repeats})  task='{task}'  {n_steps} steps @ {fps}fps ===")

                # 1) smooth, planned move to the start pose -- MUST be mode 0, not mode 1.
                #    (mode 1 has no trajectory planning; calling this while in mode 1
                #    causes an instant unplanned jump, which is the harsh snap you saw.)
                unit_label = "rad" if use_radians else "deg"
                print(f"  moving to start pose (mode 0, planned) at speed={args.speed}{unit_label}/s, "
                      f"accel={args.accel}{unit_label}/s^2 ...")
                arm.clean_error()
                arm.clean_warn()
                arm.set_mode(0)
                arm.set_state(0)
                arm.set_servo_angle(angle=list(joint_traj[0]), is_radian=use_radians,
                                     speed=args.speed, mvacc=args.accel, wait=True)
                arm.set_gripper_position(float(gripper_target[0]), wait=True)
                time.sleep(args.settle)

                # 2) NOW switch to streaming servo mode for the actual replay
                arm.clean_error()
                arm.clean_warn()
                c1 = arm.set_mode(1)
                c2 = arm.set_state(0)
                if c1 != 0 or c2 != 0:
                    print(f"  !! failed to enter streaming mode (set_mode={c1}, set_state={c2}); skipping this rep.")
                    continue

                episode_frames = 0
                t_start = time.time()
                last_gripper = None
                fault_seen = False

                for i in range(n_steps):
                    loop_t = time.time()

                    # command this tick's target (mode 1 streaming joint servo)
                    ret = arm.set_servo_angle_j(angles=list(joint_traj[i]), is_radian=use_radians, is_sync=False)
                    if ret != 0:
                        if not fault_seen:
                            print(f"  !! set_servo_angle_j code={ret} at step {i} -- clearing fault and continuing")
                            fault_seen = True
                        arm.clean_error()
                        arm.clean_warn()
                        arm.set_mode(1)
                        arm.set_state(0)
                    g = float(gripper_target[i])
                    if last_gripper is None or abs(g - last_gripper) > 1e-6:
                        arm.set_gripper_position(g, wait=False)
                        last_gripper = g

                    if record:
                        imgs = {k: src.read() for k, src in cameras.items()}
                        code, angles = arm.get_servo_angle(is_radian=use_radians)
                        gcode, gpos = arm.get_gripper_position()
                        measured_state = np.asarray(
                            list(angles[:7] if code == 0 else joint_traj[i]) +
                            [float(gpos) if gcode == 0 and gpos is not None else g],
                            dtype=np.float32)
                        commanded_action = np.asarray(list(joint_traj[i]) + [g], dtype=np.float32)

                        if all(v is not None for v in imgs.values()):
                            frame = {"task": task,
                                     "observation.state": measured_state,
                                     "action": commanded_action}
                            frame.update(imgs)
                            dataset.add_frame(frame)
                            episode_frames += 1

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
                                tiles = [cv2.resize(t, (int(t.shape[1]*hmin/t.shape[0]), hmin)) for t in tiles]
                                view = np.hstack(tiles)
                                cv2.putText(view, f"replay {i+1}/{n_steps}", (8, view.shape[0]-12),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                                try:
                                    cv2.imshow("autonomous replay (recording)", view)
                                    cv2.waitKey(1)
                                except cv2.error as e:
                                    print(f"  !! cv2 GUI preview unavailable ({e}); disabling preview for the rest of this run.")
                                    preview = False

                    sleep = period - (time.time() - loop_t)
                    if sleep > 0:
                        time.sleep(sleep)

                # streaming done -- back to mode 0 so the next planned move works correctly
                arm.set_mode(0)
                arm.set_state(0)

                if record:
                    dataset.save_episode()
                    dur = time.time() - t_start
                    print(f"  saved episode: {episode_frames} frames, {dur:.1f}s")
                else:
                    print(f"  dry-run complete, {time.time()-t_start:.1f}s (no recording)")

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        print("Returning arm to standard position mode (mode 0)...")
        try:
            arm.set_mode(0)
            arm.set_state(0)
            arm.motion_enable(enable=False)
            arm.disconnect()
        except Exception:
            pass
        for src in cameras.values():
            src.close()
        if preview:
            try:
                import cv2
                cv2.destroyAllWindows()
            except Exception:
                pass
        if dataset is not None and hasattr(dataset, "finalize"):
            dataset.finalize()
        if record:
            print(f"\nDone. Dataset at: {args.root}/  (repo_id={args.repo_id})")
        else:
            print("\nDone (dry-run, nothing recorded).")


if __name__ == "__main__":
    main()