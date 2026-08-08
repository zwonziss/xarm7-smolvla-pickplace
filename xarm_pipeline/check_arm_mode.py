"""
Standalone mode-switch diagnostic -- no policy, no cameras, no episode.
Isolates exactly what deploy.py's verify_arm_mode() checks, with more
visibility into timing and return codes, so you can find out in seconds
whether a given mode is genuinely supported/adopted by this controller,
rather than going through the whole episode startup sequence to find out.

    python check_arm_mode.py --mode 6
    python check_arm_mode.py --mode 0    # sanity check the readback logic itself
"""

import argparse
import time

from xarm.wrapper import XArmAPI

IP = "192.168.1.225"  # <-- yours, keep in sync with deploy.py


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", type=int, default=6)
    p.add_argument("--settle", type=float, default=1.0, help="total seconds to poll mode after set_state")
    p.add_argument("--ip", default=IP)
    args = p.parse_args()

    arm = XArmAPI(args.ip)
    time.sleep(0.2)  # let the SDK's background report thread populate initial state
    print(f"connected to {args.ip}")
    print(f"  initial: mode={getattr(arm, 'mode', '?')} state={arm.get_state()} "
          f"error={arm.error_code} warn={getattr(arm, 'warn_code', '?')}")

    try:
        code, version = arm.get_version()
        print(f"  firmware: {version if code == 0 else f'query failed (code={code})'}")
    except Exception as e:
        print(f"  firmware query failed: {type(e).__name__}: {e}")

    arm.clean_error()
    arm.clean_warn()
    en = arm.motion_enable(enable=True)
    print(f"  motion_enable return: {en}")

    print(f"\ncalling set_mode({args.mode})...")
    ret = arm.set_mode(args.mode)
    print(f"  set_mode return code: {ret}  (0 = accepted by the SDK -- NOT proof the controller adopted it)")
    print(f"  mode immediately after set_mode (before set_state): {getattr(arm, 'mode', '?')}")

    ret2 = arm.set_state(0)
    print(f"  set_state(0) return code: {ret2}")

    n_polls = max(1, int(args.settle / 0.1))
    readings = []
    for i in range(n_polls):
        time.sleep(0.1)
        m = getattr(arm, "mode", None)
        readings.append(m)
        print(f"  t=+{0.1 * (i + 1):.1f}s: mode={m} state={arm.get_state()} "
              f"error={arm.error_code} warn={getattr(arm, 'warn_code', '?')}")

    final_mode = readings[-1] if readings else None
    print(f"\nfinal mode after {args.settle:.1f}s of polling: {final_mode}  (requested {args.mode})")

    if final_mode == args.mode:
        print("MATCH -- the controller adopted the requested mode. If deploy.py still reported a "
              "mismatch, check that ARM_MODE in deploy.py matches --mode here and that nothing else "
              "changed between runs (firmware update, xArm Studio setting, power cycle).")
    else:
        stable = len(set(readings)) == 1 if readings else False
        print("MISMATCH.")
        if stable:
            print(f"  Reading was stable at {final_mode} the whole time -- not a settling/timing race.")
        else:
            print(f"  Readings varied over the window ({readings}) -- some instability, but never "
                  f"reached {args.mode}.")
        print("  Things to check next:")
        print(f"    1. Open xArm Studio > Settings > Motion and try setting mode {args.mode} there "
              f"directly -- does the UI itself show it taking effect?")
        print(f"    2. Confirm this firmware version actually supports mode {args.mode} "
              f"(docs.xarm.ufactory.cc) -- set_mode() returning 0 does not guarantee support; some "
              f"controllers silently ignore an unsupported value instead of rejecting it.")
        print(f"    3. Try again immediately after a fresh power-cycle/reconnect, in case some other "
              f"lingering state is blocking the change.")
        print(f"    4. Check whether a different pre-condition is needed first (e.g. a specific "
              f"state, or clearing reduced-mode / collision settings) before mode {args.mode} can be set.")

    arm.disconnect()


if __name__ == "__main__":
    main()
