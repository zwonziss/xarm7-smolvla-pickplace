"""
Phase 0 analysis: turn one or more phase0_logs/episode_*.parquet (or .csv)
logs from deploy.py into the numbers you need before tuning anything --
actual policy rate, actual command rate, chunk-boundary discontinuity size,
commanded-stream velocity/accel/jerk, and gripper oscillation around its
threshold.

    python analyze_phase0.py phase0_logs/episode_1234567890.parquet
    python analyze_phase0.py phase0_logs                # every log in the dir
    python analyze_phase0.py phase0_logs/*.parquet       # several episodes

Each episode is reported separately -- don't average across episodes, an
episode near a joint limit or with a dropped camera frame looks nothing
like a clean one, and blending them hides exactly the outliers you need to
see.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_log(path: Path) -> tuple[pd.DataFrame, dict]:
    if path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_parquet(path)
    meta_path = path.with_name(path.stem + "_meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return df, meta


def joint_cols(df: pd.DataFrame, suffix: str) -> list[str]:
    return [f"j{i}_{suffix}" for i in range(1, 8) if f"j{i}_{suffix}" in df.columns]


def nth_derivative(values: np.ndarray, times: np.ndarray, order: int) -> np.ndarray:
    """`order`-th derivative of values (n, d) wrt actual (non-uniform) wall
    timestamps, via repeated np.gradient. Not 1/fps -- the real measured dt,
    since the whole point of Phase 0 is that the loop period isn't constant."""
    d = values
    for _ in range(order):
        d = np.gradient(d, times, axis=0)
    return d


def report_rate(name: str, times_rel: np.ndarray, nominal_hz: float | None = None):
    t = np.sort(times_rel)
    period = np.diff(t)
    period = period[period > 0]
    if len(period) < 2:
        print(f"  {name}: not enough samples")
        return
    hz = 1.0 / period
    nominal = f"   [nominal target: {nominal_hz:.1f} Hz]" if nominal_hz else ""
    print(f"  {name}: {np.mean(hz):6.2f} Hz mean "
          f"(median {np.median(hz):.2f}, p5 {np.percentile(hz, 5):.2f}, "
          f"p95 {np.percentile(hz, 95):.2f}){nominal}")
    print(f"    period: mean {np.mean(period)*1000:.2f} ms, "
          f"jitter(std) {np.std(period)*1000:.2f} ms, "
          f"min {np.min(period)*1000:.2f} ms, max {np.max(period)*1000:.1f} ms")


def analyze(df: pd.DataFrame, meta: dict, label: str):
    print(f"\n{'=' * 76}\n{label}  ({len(df)} steps)\n{'=' * 76}")
    fps_nominal = meta.get("FPS")

    print("\n-- rates --")
    report_rate("command rate (every tick)", df["t_command_sent_rel"].to_numpy(), fps_nominal)

    if "is_new_chunk" in df.columns:
        new_chunk = df[df["is_new_chunk"].astype(bool)]
        if len(new_chunk) > 1:
            report_rate("policy inference rate (new-chunk ticks only)",
                        new_chunk["t_loop_start_rel"].to_numpy())
        else:
            print("  policy inference rate: only one fresh inference in this log "
                  "(episode shorter than one chunk -- run longer for this number)")

        replay = df[~df["is_new_chunk"].astype(bool)]
        inf_new = new_chunk["inference_latency_s"].mean() * 1000 if len(new_chunk) else float("nan")
        inf_replay = replay["inference_latency_s"].mean() * 1000 if len(replay) else float("nan")
        print(f"  inference latency: new-chunk ticks {inf_new:.1f} ms, "
              f"queue-pop ticks {inf_replay:.3f} ms (should be ~0)")

        n_action_steps = meta.get("N_ACTION_STEPS")
        chunk_size = meta.get("chunk_size")
        if n_action_steps and fps_nominal:
            print(f"  config: n_action_steps={n_action_steps}"
                  + (f", chunk_size={chunk_size}" if chunk_size else "")
                  + f"  -> nominal open-loop stretch between re-inferences "
                    f"= {n_action_steps / fps_nominal:.2f}s")

    if "slack_s" in df.columns:
        overrun = (df["slack_s"] < 0).mean()
        if overrun > 0:
            print(f"  loop overrun: {overrun:.1%} of ticks ran over budget, "
                  f"worst overrun {-df['slack_s'].min() * 1000:.1f} ms")
        else:
            print("  loop overrun: none observed")

    print("\n-- camera capture --")
    cam_cols = [c for c in df.columns if c.startswith("cam_") and c.endswith("_dt")]
    if not cam_cols:
        print("  no per-camera timing columns found")
    for col in cam_cols:
        mean_ms, p95_ms, max_ms = (df[col].mean() * 1000, df[col].quantile(0.95) * 1000,
                                    df[col].max() * 1000)
        flag = ""
        if df[col].max() > 0.05:
            flag = f"   !! worst-case implies <={1.0 / df[col].max():.0f} fps effective -- check MJPG/backend"
        print(f"  {col}: mean {mean_ms:.1f} ms, p95 {p95_ms:.1f} ms, max {max_ms:.1f} ms{flag}")

    cmd_cols = joint_cols(df, "cmd")

    print("\n-- chunk boundary discontinuity (commanded targets, max joint per step) --")
    if cmd_cols and "chunk_action_index" in df.columns and len(df) > 2:
        cmd = df[cmd_cols].to_numpy()
        delta_deg = np.rad2deg(np.abs(np.diff(cmd, axis=0))).max(axis=1)
        idx = df["chunk_action_index"].to_numpy()[1:]
        at_boundary = idx == 0
        if at_boundary.sum() > 0 and (~at_boundary).sum() > 0:
            b, m = delta_deg[at_boundary], delta_deg[~at_boundary]
            ratio = np.median(b) / max(np.median(m), 1e-6)
            print(f"  at chunk boundaries (n={at_boundary.sum():4d}): "
                  f"median {np.median(b):.2f} deg, p95 {np.percentile(b, 95):.2f} deg, max {b.max():.2f} deg")
            print(f"  mid-chunk           (n={(~at_boundary).sum():4d}): "
                  f"median {np.median(m):.2f} deg, p95 {np.percentile(m, 95):.2f} deg, max {m.max():.2f} deg")
            print(f"  boundary/mid-chunk ratio: {ratio:.2f}x"
                  + ("  -- large jump relative to steady motion; temporal ensembling targets exactly this"
                     if ratio > 1.5 else "  -- boundaries aren't much worse than steady motion here"))
        else:
            print("  not enough boundary or mid-chunk samples yet (episode too short relative to n_action_steps)")

    print("\n-- jerk vs. position within chunk (tests: do late-chunk predictions degrade?) --")
    if cmd_cols and "chunk_action_index" in df.columns and len(df) > 10:
        idx_full = df["chunk_action_index"].to_numpy()
        max_idx = int(idx_full.max())
        if max_idx >= 4:
            n_bins = min(5, max_idx + 1)
            edges = np.linspace(0, max_idx + 1, n_bins + 1)
            cmd = df[cmd_cols].to_numpy()
            delta_all = np.abs(np.diff(cmd, axis=0)).max(axis=1)
            delta_all_deg = np.rad2deg(delta_all)
            idx_for_delta = idx_full[1:]
            any_trend_data = False
            medians = []
            for i in range(n_bins):
                lo, hi = edges[i], edges[i + 1]
                mask = (idx_for_delta >= lo) & (idx_for_delta < hi)
                if mask.sum() > 0:
                    med = np.median(delta_all_deg[mask])
                    medians.append(med)
                    print(f"  chunk position [{lo:.0f}-{hi:.0f}): median max-joint delta {med:.3f} deg "
                          f"(n={mask.sum()})")
                    any_trend_data = True
                else:
                    medians.append(None)
            valid = [m for m in medians if m is not None]
            if any_trend_data and len(valid) >= 3 and valid[-1] > valid[0] * 1.3:
                print("  -- rises toward the tail: consistent with late-chunk predictions degrading "
                      "(the hypothesis behind reverting n_action_steps away from chunk_size)")
            elif any_trend_data and len(valid) >= 3 and valid[-1] < valid[0] * 0.8:
                print("  -- actually falls toward the tail -- doesn't support the late-chunk-degrades "
                      "hypothesis; look elsewhere for the cause")
            elif any_trend_data:
                print("  -- roughly flat across chunk position -- doesn't support the late-chunk-degrades "
                      "hypothesis on its own; look elsewhere for the cause")
        else:
            print("  n_action_steps too small this run to bin meaningfully")
    else:
        print("  no chunk_action_index / commanded-target columns to test this with")

    print("\n-- commanded-stream derivatives (deg, deg/s, deg/s^2, deg/s^3; max-joint per step) --")
    if cmd_cols and len(df) > 4:
        t = df["t_command_sent_rel"].to_numpy()
        cmd_deg = np.rad2deg(df[cmd_cols].to_numpy())
        for name, order in (("position", 0), ("velocity", 1), ("accel", 2), ("jerk", 3)):
            d = cmd_deg if order == 0 else nth_derivative(cmd_deg, t, order)
            mag = np.abs(d).max(axis=1)
            print(f"  {name:9s}: p50 {np.percentile(mag, 50):9.1f}  p95 {np.percentile(mag, 95):9.1f}  "
                  f"p99 {np.percentile(mag, 99):9.1f}  max {mag.max():9.1f}")
        print("  (jerk is a 3rd finite difference of an already-quantized signal -- expect noisy, large "
              "single-sample values; read the percentiles, not the max, unless max lines up with a specific "
              "event like a chunk boundary or a clamp activation)")

    act_cols = joint_cols(df, "actual")
    print("\n-- actual (read-back) trajectory derivatives (deg, deg/s, deg/s^2, deg/s^3; max-joint per step) --")
    print("  this is what the arm's controller actually did between commands -- the number that should move "
          "if a mode/mvacc change actually smoothed real motion, independent of what was commanded")
    if act_cols and len(df) > 4:
        t = df["t_loop_start_rel"].to_numpy()
        act_deg = np.rad2deg(df[act_cols].to_numpy())
        for name, order in (("position", 0), ("velocity", 1), ("accel", 2), ("jerk", 3)):
            d = act_deg if order == 0 else nth_derivative(act_deg, t, order)
            mag = np.abs(d).max(axis=1)
            print(f"  {name:9s}: p50 {np.percentile(mag, 50):9.1f}  p95 {np.percentile(mag, 95):9.1f}  "
                  f"p99 {np.percentile(mag, 99):9.1f}  max {mag.max():9.1f}")
    if cmd_cols and act_cols and len(df) > 1:
        lag_err = np.rad2deg(np.abs(df[cmd_cols].to_numpy()[:-1] - df[act_cols].to_numpy()[1:]))
        print("\n-- tracking error (this tick's target vs next tick's actual, deg, max-joint) --")
        m = lag_err.max(axis=1)
        print(f"  median {np.median(m):.2f}, p95 {np.percentile(m, 95):.2f}, max {m.max():.2f}")

    if "clamp_active" in df.columns:
        clamp_rate = df["clamp_active"].mean()
        print(f"\n-- existing per-tick MAX_STEP clamp --")
        print(f"  engaged on {clamp_rate:.1%} of ticks"
              + ("  -- clamp is firing constantly; the policy is routinely asking for more than "
                 "MAX_STEP allows and motion is being smoothed away rather than tracked. Don't just "
                 "raise MAX_STEP blindly -- see whether it's concentrated at chunk boundaries below."
                 if clamp_rate > 0.3 else ""))
        if "chunk_action_index" in df.columns:
            at_b = df["chunk_action_index"] == 0
            if at_b.sum() > 0:
                print(f"  clamp rate at chunk-boundary ticks: {df.loc[at_b, 'clamp_active'].mean():.1%} "
                      f"vs mid-chunk: {df.loc[~at_b, 'clamp_active'].mean():.1%}")

    if "vel_clamp_active" in df.columns or "accel_clamp_active" in df.columns:
        print("\n-- Phase 3 slew-rate limiter (commanded-target stream) --")
        if "vel_clamp_active" in df.columns:
            vr = df["vel_clamp_active"].mean()
            print(f"  velocity clamp engaged: {vr:.1%} of ticks" + ("  (disabled this run)" if vr == 0 else ""))
        if "accel_clamp_active" in df.columns:
            ar = df["accel_clamp_active"].mean()
            print(f"  accel clamp engaged: {ar:.1%} of ticks" + ("  (disabled this run)" if ar == 0 else
                  "  -- firing often means the policy's commanded stream routinely wants more accel "
                  "than the fraction of MAX_JOINT_ACCEL configured; that's being smoothed away, not "
                  "tracked, so treat a high rate here as information, not just a thing to raise blindly"
                  if ar > 0.3 else ""))

    if meta.get("async_inference_enabled"):
        print("\n-- asynchronous inference --")
        g = meta.get("async_queue_threshold_g")
        print(f"  async_queue_threshold_g={g}")
        if "async_chunk_triggered" in df.columns:
            trig = df["async_chunk_triggered"].astype(bool)
            print(f"  inference triggered on {trig.sum()} ticks ({trig.mean():.1%})")
        if "async_queue_underrun" in df.columns:
            under = df["async_queue_underrun"].astype(bool)
            print(f"  queue underruns (had to block on in-flight inference): {under.sum()} "
                  + ("-- g may be too low, or inference latency spiked above the buffer it provides"
                     if under.sum() > 0 else "-- none, buffer held throughout"))
        if "async_queue_occupancy" in df.columns:
            occ = df["async_queue_occupancy"].dropna()
            if len(occ):
                print(f"  queue occupancy at decision points: mean {occ.mean():.2f}, "
                      f"min {occ.min():.2f}, p5 {occ.quantile(0.05):.2f}")
        if "is_new_chunk" in df.columns:
            consumed = df["is_new_chunk"].astype(bool)
            if consumed.sum() > 1:
                gaps = np.diff(df.loc[consumed, "t_loop_start_rel"].to_numpy())
                print(f"  time between chunk consumptions: mean {gaps.mean()*1000:.0f}ms, "
                      f"max {gaps.max()*1000:.0f}ms -- compare against inference_latency_s on "
                      f"is_new_chunk ticks to see how much overlap with continued execution "
                      f"actually happened (the whole point of this mode)")
        print("  note: chunk_action_index is -1 (n/a) for all rows in async mode -- overlapping "
              "chunks mean there's no single well-defined 'position within the current chunk'; "
              "the chunk-boundary-discontinuity section above will show 'not enough samples'.")

    print("\n-- gripper --")
    if "raw_gripper_value" in df.columns and len(df) > 1:
        g = df["raw_gripper_value"].to_numpy()
        # naive-midpoint baseline (what the old single-threshold code would have commanded),
        # purely for comparison against whatever actually got committed this run
        close_th = meta.get("grip_close_threshold")
        open_th = meta.get("grip_open_threshold")
        midpoint = (close_th + open_th) / 2 if (close_th is not None and open_th is not None) else 425
        naive_side = g > midpoint
        naive_toggles = np.diff(naive_side.astype(int)) != 0
        print(f"  raw value range observed: [{g.min():.0f}, {g.max():.0f}]  (naive midpoint={midpoint:.0f})")
        print(f"  naive single-threshold WOULD toggle: {naive_toggles.sum()} times over {len(g) - 1} "
              f"transitions ({naive_toggles.mean():.1%} of ticks)")

        if "gripper_changed" in df.columns:
            actual = df["gripper_changed"].to_numpy().astype(bool)
            print(f"  Phase 4 state machine ACTUALLY committed: {actual.sum()} toggles "
                  f"({actual.sum() / max(naive_toggles.sum(), 1):.1%} of the naive-threshold count)")
            toggle_idx = np.flatnonzero(actual)
        else:
            toggle_idx = np.flatnonzero(naive_toggles)

        near = np.abs(g - midpoint) < 0.15 * midpoint
        print(f"  time spent within 15% of the midpoint: {near.mean():.1%} of steps"
              + ("  -- signal chatters right around the decision boundary" if near.mean() > 0.1 else ""))
        if len(toggle_idx) > 3 and "wall_time" in df.columns:
            gaps = np.diff(df["wall_time"].to_numpy()[toggle_idx])
            burst = int((gaps < 1.0).sum())
            print(f"  committed-toggle pairs <1s apart: {burst}")
    else:
        print("  no raw_gripper_value column found")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", help="episode_*.parquet/csv files, or a directory of them")
    args = p.parse_args()

    files = []
    for raw in args.paths:
        path = Path(raw)
        if path.is_dir():
            files += sorted(path.glob("episode_*.parquet")) + sorted(path.glob("episode_*.csv"))
        else:
            files.append(path)
    if not files:
        sys.exit("no episode logs found")

    for f in files:
        df, meta = load_log(f)
        analyze(df, meta, label=f.name)


if __name__ == "__main__":
    main()
