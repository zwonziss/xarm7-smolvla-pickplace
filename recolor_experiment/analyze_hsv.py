"""
Batch HSV probe + saturation-floor sweep over the extracted frames, per camera.
Read-only analysis; writes hsv_report.json for use by later steps.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from recolor import find_ball_mask, DEFAULT_LO, DEFAULT_HI

FRAMES = Path("frames")
CAMS = ["wrist", "side"]
S_SWEEP = list(range(40, 221, 10))


def probe_frame(bgr, lo, hi):
    alpha = find_ball_mask(bgr, lo=lo, hi=hi)
    core = alpha > 0.5
    frac = float(core.sum()) / (bgr.shape[0] * bgr.shape[1])
    if not core.any():
        return frac, None
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    stats = {}
    for i, name in enumerate("HSV"):
        v = hsv[:, :, i][core]
        stats[name] = {
            "median": float(np.median(v)),
            "p5": float(np.percentile(v, 5)),
            "p95": float(np.percentile(v, 95)),
        }
    return frac, stats


def main():
    manifest = json.load(open(FRAMES / "manifest.json"))
    by_cam = {"wrist": [], "side": []}
    for m in manifest:
        cam = m["camera"].split(".")[-1]
        by_cam[cam].append(m)

    report = {}
    for cam in CAMS:
        entries = by_cam[cam]
        print(f"\n=== {cam} : default bounds lo={DEFAULT_LO} hi={DEFAULT_HI} ===")
        per_frame = []
        for m in entries:
            bgr = cv2.imread(m["path"])
            frac, stats = probe_frame(bgr, DEFAULT_LO, DEFAULT_HI)
            per_frame.append({**m, "frac": frac, "hsv": stats})
            flag = ""
            if frac == 0:
                flag = "EMPTY"
            elif frac > 0.15:
                flag = "LARGE(bg?)"
            print(f"  {m['phase']:9s} ep{m['episode']:03d} f{m['frame_local']:04d}  "
                  f"cover={frac*100:5.2f}%  {flag}")

        fracs = [p["frac"] for p in per_frame]
        valid_hsv = [p["hsv"] for p in per_frame if p["hsv"] is not None]

        def agg(key):
            vals = [h[key]["median"] for h in valid_hsv]
            p5s = [h[key]["p5"] for h in valid_hsv]
            p95s = [h[key]["p95"] for h in valid_hsv]
            return (float(np.median(vals)), float(np.median(p5s)), float(np.median(p95s)))

        print(f"  --- aggregate over {len(valid_hsv)}/{len(per_frame)} frames with non-empty mask ---")
        agg_hsv = {}
        for k in "HSV":
            med, p5, p95 = agg(k)
            agg_hsv[k] = {"median_of_medians": med, "median_p5": p5, "median_p95": p95}
            print(f"  {k}: median~{med:.0f}  (typical p5~{p5:.0f}, typical p95~{p95:.0f})")
        print(f"  coverage: min={min(fracs)*100:.2f}%  median={np.median(fracs)*100:.2f}%  "
              f"max={max(fracs)*100:.2f}%")
        n_empty = sum(1 for f in fracs if f == 0)
        n_large = sum(1 for f in fracs if f > 0.15)
        print(f"  empty masks: {n_empty}/{len(fracs)}   large(>15%) masks: {n_large}/{len(fracs)}")

        # ---- saturation floor sweep ----
        print(f"  --- S floor sweep (H,V bounds held at defaults) ---")
        sweep_rows = []
        for s in S_SWEEP:
            lo = (DEFAULT_LO[0], s, DEFAULT_LO[2])
            hi = DEFAULT_HI
            fs = []
            for m in entries:
                bgr = cv2.imread(m["path"])
                frac, _ = probe_frame(bgr, lo, hi)
                fs.append(frac)
            n_empty_s = sum(1 for f in fs if f == 0)
            n_large_s = sum(1 for f in fs if f > 0.15)
            median_cov = float(np.median(fs))
            sweep_rows.append({
                "s_floor": s, "median_cov": median_cov,
                "n_empty": n_empty_s, "n_large": n_large_s,
                "fracs": fs,
            })
            print(f"    S>={s:3d}: median_cov={median_cov*100:5.2f}%  "
                  f"empty={n_empty_s:2d}  large(bg)={n_large_s:2d}")

        report[cam] = {
            "default_per_frame": per_frame,
            "default_agg_hsv": agg_hsv,
            "default_coverage": {"min": min(fracs), "median": float(np.median(fracs)), "max": max(fracs)},
            "default_n_empty": n_empty,
            "default_n_large": n_large,
            "s_sweep": sweep_rows,
        }

    with open("hsv_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nwrote hsv_report.json")


if __name__ == "__main__":
    main()
