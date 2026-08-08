"""
Live TCP position probe -- READ ONLY, no motion_enable/set_mode/set_state calls
at all (same safe pattern as record_xarm_lerobot.py's XArmSource), so it's safe
to run while you move the arm by hand (manual/teach mode) or jog it slowly in
xArm Studio. Prints position a few times a second and tracks the min/max seen,
so you can move through the corners of your intended safe pick-and-place area
and read off real numbers for WORKSPACE_BOX_MM in deploy.py -- instead of the
placeholder box currently copied from the unused SafeXArmBridge class, which
already tripped a false positive on a real episode.

    python probe_workspace.py
    python probe_workspace.py --hz 5
"""

import argparse
import time

from xarm.wrapper import XArmAPI

IP = "192.168.1.225"  # <-- yours, keep in sync with deploy.py


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ip", default=IP)
    p.add_argument("--hz", type=float, default=2.0)
    args = p.parse_args()

    arm = XArmAPI(args.ip)
    print("READ ONLY -- no motion_enable/set_mode/set_state calls, safe regardless of arm state.")
    print("Move the arm through the corners of your intended safe pick-and-place area "
          "(by hand in manual/teach mode, or jogging slowly in xArm Studio).")
    print("Reading position -- Ctrl-C to stop.\n")

    mins = [float("inf")] * 3
    maxs = [float("-inf")] * 3
    try:
        while True:
            code, pose = arm.get_position(is_radian=True)
            if code == 0:
                x, y, z = pose[:3]
                mins = [min(m, v) for m, v in zip(mins, (x, y, z))]
                maxs = [max(m, v) for m, v in zip(maxs, (x, y, z))]
                print(f"\rx={x:8.1f}  y={y:8.1f}  z={z:8.1f}  mm   "
                      f"(seen so far: x[{mins[0]:.0f},{maxs[0]:.0f}] "
                      f"y[{mins[1]:.0f},{maxs[1]:.0f}] z[{mins[2]:.0f},{maxs[2]:.0f}])", end="", flush=True)
            else:
                print(f"\rget_position failed (code={code})", end="", flush=True)
            time.sleep(1.0 / args.hz)
    except KeyboardInterrupt:
        pass
    finally:
        arm.disconnect()

    print("\n\nSuggested WORKSPACE_BOX_MM (seen range + 50mm margin each side) -- sanity-check "
          "these against what you actually intended before pasting into deploy.py:")
    margin = 50.0
    for i, label in enumerate(("x", "y", "z")):
        if mins[i] == float("inf"):
            print(f"  {label}: no readings captured")
            continue
        print(f'  "{label}": ({mins[i] - margin:.0f}, {maxs[i] + margin:.0f}),')


if __name__ == "__main__":
    main()
