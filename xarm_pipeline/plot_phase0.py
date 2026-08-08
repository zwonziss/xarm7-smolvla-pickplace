"""
Phase 5 plotting: renders commanded-vs-actual joint trajectories and the
commanded-stream jerk profile from a Phase 0 log, so configs (chunking
strategy, arm mode, slew limiter, damped filter) can be compared
quantitatively rather than by eye.

Needs matplotlib. That's not in the pre-approved dependency list (numpy/
scipy/pandas) -- flagging this explicitly rather than adding it silently.
A "plotting script" is hard to deliver without some plotting library, and
matplotlib is about as standard and lightweight a choice as exists for this.

    python plot_phase0.py phase0_logs/episode_<ts>.parquet
        -> saves phase0_logs/episode_<ts>.png next to the log (default;
           works headless, e.g. over SSH to a robot control box)
    python plot_phase0.py phase0_logs/episode_<ts>.parquet --show
        -> also opens an interactive window
    python plot_phase0.py phase0_logs/episode_<ts>.parquet --out somewhere.png
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_log(path: Path):
    df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
    meta_path = path.with_name(path.stem + "_meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return df, meta


def nth_derivative(values: np.ndarray, times: np.ndarray, order: int) -> np.ndarray:
    d = values
    for _ in range(order):
        d = np.gradient(d, times, axis=0)
    return d


def plot_episode(df: pd.DataFrame, meta: dict, title: str):
    import matplotlib.pyplot as plt  # backend must already be selected by main() before this runs

    cmd_cols = [f"j{i}_cmd" for i in range(1, 8) if f"j{i}_cmd" in df.columns]
    act_cols = [f"j{i}_actual" for i in range(1, 8) if f"j{i}_actual" in df.columns]
    if "t_command_sent_rel" in df.columns:
        t = df["t_command_sent_rel"].to_numpy()
    else:
        t = np.arange(len(df)) / meta.get("FPS", 30.0)

    n_joints = len(cmd_cols)
    n_rows = n_joints + 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(12, 2.0 * n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]

    boundaries = None
    if "chunk_action_index" in df.columns:
        boundaries = t[df["chunk_action_index"].to_numpy() == 0]

    for i in range(n_joints):
        ax = axes[i]
        ax.plot(t, np.rad2deg(df[cmd_cols[i]].to_numpy()), label="commanded", linewidth=1.2, color="tab:blue")
        if i < len(act_cols):
            ax.plot(t, np.rad2deg(df[act_cols[i]].to_numpy()), label="actual", linewidth=1.0,
                     color="tab:orange", alpha=0.85)
        ax.set_ylabel(f"J{i + 1}\n(deg)")
        if boundaries is not None:
            for b in boundaries:
                ax.axvline(b, color="grey", linestyle=":", linewidth=0.6, alpha=0.5)
        if i == 0:
            ax.legend(loc="upper right", fontsize=8, ncol=2)

    ax = axes[-1]
    if cmd_cols:
        cmd_deg = np.rad2deg(df[cmd_cols].to_numpy())
        jerk_mag = np.abs(nth_derivative(cmd_deg, t, 3)).max(axis=1)
        ax.plot(t, jerk_mag, color="tab:red", linewidth=0.7)
        ax.set_yscale("symlog")
        ax.set_ylabel("max-joint jerk\n(deg/s^3, symlog)")
        if boundaries is not None:
            for b in boundaries:
                ax.axvline(b, color="grey", linestyle=":", linewidth=0.6, alpha=0.5)
    ax.set_xlabel("time (s, since run start)")

    bits = [
        f"strategy={meta.get('chunking_strategy', '?')}",
        f"mode={meta.get('arm_mode', '?')}",
        f"slew={meta.get('slew_limit_enabled', '?')}",
        f"damped={meta.get('damped_filter_enabled', '?')}",
        f"n={len(df)} steps",
    ]
    fig.suptitle(f"{title}\n" + "  |  ".join(bits), fontsize=10)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="episode_*.parquet or .csv log file")
    parser.add_argument("--out", default=None, help="save PNG here (default: <log>.png next to the log)")
    parser.add_argument("--show", action="store_true", help="also open an interactive window")
    args = parser.parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")  # headless-safe (e.g. SSH to a robot control box); must precede pyplot import
    import matplotlib.pyplot as plt

    path = Path(args.path)
    df, meta = load_log(path)
    fig = plot_episode(df, meta, title=path.name)

    out_path = args.out or str(path.with_suffix(".png"))
    fig.savefig(out_path, dpi=150)
    print(f"saved: {out_path}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
