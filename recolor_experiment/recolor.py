"""
Recolor the orange ball in xArm7 frames by hue-shifting, preserving shading.

Usage
-----
Probe (find out what HSV your ball actually is):
    python recolor.py --image frame.png --probe

Single recolor:
    python recolor.py --image frame.png --target red --out red.png

All colors as one contact sheet (best first check):
    python recolor.py --image frame.png --all --out sheet.png

Debug the mask:
    python recolor.py --image frame.png --target red --debug --out dbg.png

Import for use in a dataloader:
    from recolor import recolor_frame, TARGET_HUES
    out = recolor_frame(bgr, target_hue=TARGET_HUES["red"])
"""

import argparse
import cv2
import numpy as np

# OpenCV hue is 0-179 (not 0-359). Reference hues for target colors.
TARGET_HUES = {
    "red": 0,
    "orange": 12,
    "yellow": 27,
    "green": 60,
    "blue": 115,
    "purple": 140,
    "magenta": 165,
}

# Default HSV window for a saturated orange ball. Tune with --probe.
DEFAULT_LO = (5, 120, 90)
DEFAULT_HI = (22, 255, 255)


def _pick_best_blob(m, frame_area, min_area_frac, max_area_frac):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    best, best_score = None, -1.0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        frac = area / frame_area
        if frac < min_area_frac or frac > max_area_frac:
            continue
        comp = (labels == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        per = cv2.arcLength(cnts[0], True)
        if per <= 0:
            continue
        circ = 4.0 * np.pi * area / (per * per)   # 1.0 == perfect circle
        score = circ * np.sqrt(area)              # favour round AND sizeable
        if score > best_score:
            best, best_score = i, score
    return (np.where(labels == best, 255, 0).astype(np.uint8)
            if best is not None else np.zeros_like(m))


def _strip_shadow(m, hsv):
    """Split off a dimmer attached region (cast shadow), keep the brighter
    ball body. m is modified in place logically (a new array is returned)."""
    if not m.any():
        return m
    vvals = hsv[:, :, 2][m > 0]
    if vvals.max() <= vvals.min():
        return m
    thr, _ = cv2.threshold(vvals, 0, 255, cv2.THRESH_OTSU)
    bright = (((hsv[:, :, 2] >= thr) & (m > 0)).astype(np.uint8) * 255)
    n2, labels2, stats2, _ = cv2.connectedComponentsWithStats(
        bright, connectivity=8)
    if n2 > 1:
        biggest = 1 + np.argmax(stats2[1:, cv2.CC_STAT_AREA])
        return np.where(labels2 == biggest, 255, 0).astype(np.uint8)
    return m


def _fill_holes(m):
    """Fill regions fully enclosed by the mask (e.g. a specular highlight).

    Uses contour hierarchy rather than a corner flood-fill: flood-fill
    assumes the mask's background is one region touching the image border,
    which isn't always true here, and can end up masking the entire frame
    outside the blob when it isn't.
    """
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = m.copy()
    if hier is not None:
        for i, h in enumerate(hier[0]):
            if h[3] != -1:   # has a parent -> this contour is a hole
                cv2.drawContours(out, cnts, i, 255, -1)
    return out


def _watershed_refine(bgr, core, radius_mult=1.8, min_r=40, max_r=220, pad=30):
    """Grow core out to the ball's true silhouette using marker-controlled
    watershed on the saturation channel, not the raw HSV threshold.

    Saturation is used because hue and brightness are both similar between
    the ball and a warm-lit wooden table, but the ball stays elevated in S
    across its whole surface (shadow mostly costs V, not S) -- so flooding
    out along S recovers the shaded half of the ball that a fixed S floor
    has to sacrifice to keep the table out.

    core must already be a reasonably-located seed -- this expands a blob,
    it doesn't relocate one. A seed centered on a false positive (e.g. a
    table reflection) gets confidently expanded too; find_ball_mask caps the
    result and falls back to core if it grows implausibly large.
    """
    ys, xs = np.where(core > 0)
    if len(ys) == 0:
        return core
    Hh, Ww = bgr.shape[:2]
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    diag = float(np.hypot(y1 - y0 + 1, x1 - x0 + 1))
    r = int(np.clip(diag * radius_mult, min_r, max_r))

    cy0, cy1 = max(0, y0 - r - pad), min(Hh, y1 + r + pad)
    cx0, cx1 = max(0, x0 - r - pad), min(Ww, x1 + r + pad)
    crop = bgr[cy0:cy1, cx0:cx1]
    core_crop = core[cy0:cy1, cx0:cx1]

    s = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 1]
    s = cv2.GaussianBlur(s, (5, 5), 1.5)
    elevation = cv2.cvtColor(s, cv2.COLOR_GRAY2BGR)  # watershed needs 3ch

    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1, r * 2 + 1))
    sure_fg = cv2.erode(core_crop, k_small)
    sure_bg = cv2.bitwise_not(cv2.dilate(core_crop, k_big))

    markers = np.zeros(crop.shape[:2], np.int32)
    markers[sure_bg > 0] = 1
    markers[sure_fg > 0] = 2
    cv2.watershed(elevation, markers)

    out = np.zeros_like(core)
    out[cy0:cy1, cx0:cx1] = np.where(markers == 2, 255, 0).astype(np.uint8)
    return out


def _local_grow(m, hsv, k, lo, hi, s_relax, radius):
    """Cheaply widen a small/off-center seed before watershed gets it.

    watershed's search window is sized off the seed's own bounding box, so a
    tiny fragment (e.g. a specular highlight) gives it a window too small to
    reach the real silhouette. This pulls in nearby pixels at a relaxed S
    floor, capped by radius and 8-connectivity to the confirmed blob so it
    can't itself reach across to the table.
    """
    if not m.any():
        return m
    lo_relaxed = (lo[0], max(0, lo[1] - s_relax), lo[2])
    raw_low = cv2.inRange(hsv, np.array(lo_relaxed, np.uint8), np.array(hi, np.uint8))
    raw_low = cv2.morphologyEx(raw_low, cv2.MORPH_OPEN, k, iterations=1)
    kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    dilated_core = cv2.dilate(m, kk)
    grown_candidate = cv2.bitwise_and(raw_low, dilated_core)
    n2, labels2 = cv2.connectedComponents(grown_candidate, connectivity=8)
    touching = set(np.unique(labels2[m > 0])) - {0}
    grown_keep = np.isin(labels2, list(touching)).astype(np.uint8) * 255
    return cv2.bitwise_or(m, grown_keep)


def find_ball_mask(bgr, lo=DEFAULT_LO, hi=DEFAULT_HI, feather=5,
                   min_area_frac=0.0005, max_area_frac=0.10, pick_round=True,
                   strip_shadow=True, refine_watershed=True,
                   watershed_max_frac=0.15, grow_s_relax=50, grow_radius=20):
    """Return a float mask in [0,1], feathered at the edges.

    Blob selection scores candidates by roundness and rejects anything
    outside [min_area_frac, max_area_frac] of the frame -- this is what stops
    warm table wood, skin tones, or a background wall from being recolored as
    "the ball". max_area_frac=0.10 is measured before strip_shadow runs
    (ball+shadow combined) and is tuned to sit above the largest legitimate
    blob observed in this dataset and below known false-positive artifacts
    (e.g. a lighting hotspot holding 14-22% for dozens of frames).

    strip_shadow splits off the ball's own cast shadow (often within [lo,hi]
    as a dim same-hue blob touching the ball) by brightness, keeping only the
    brighter piece -- otherwise a shadow smear gets recolored too.

    A strict saturation floor keeps the table out but also clips real ball
    pixels where S tapers off (shaded side, distant rim, an isolated
    highlight surviving alone). _local_grow widens the seed at a relaxed
    floor first, then refine_watershed floods out along the saturation
    channel (see _watershed_refine) to the ball's true silhouette. If that
    expansion exceeds watershed_max_frac -- a sign the seed was already
    wrong -- it's discarded and the pre-refinement blob is kept instead.
    """
    Hh, Ww = bgr.shape[:2]
    frame_area = Hh * Ww
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))

    # clean up speckle and close small gaps
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)

    if pick_round:
        m = _pick_best_blob(m, frame_area, min_area_frac, max_area_frac)

    if strip_shadow:
        m = _strip_shadow(m, hsv)

    if refine_watershed and m.any():
        if grow_radius > 0 and grow_s_relax > 0:
            m = _local_grow(m, hsv, k, lo, hi, grow_s_relax, grow_radius)
            if strip_shadow:
                m = _strip_shadow(m, hsv)
        # not re-run after this: watershed's boundary already follows the
        # S-channel drop-off, so re-splitting by brightness would throw out
        # real (dim) ball pixels it just recovered.
        refined = _watershed_refine(bgr, m)
        if refined.sum() / 255 / frame_area <= watershed_max_frac:
            m = refined

    if m.any():
        m = _fill_holes(m)

    alpha = m.astype(np.float32) / 255.0
    if feather > 0:
        ksz = feather * 2 + 1
        alpha = cv2.GaussianBlur(alpha, (ksz, ksz), 0)
    return alpha


def recolor_frame(bgr, target_hue, lo=DEFAULT_LO, hi=DEFAULT_HI,
                  feather=5, alpha=None, jitter_sat=0.0):
    """Hue-shift the masked region to target_hue. S and V are untouched,
    so shading and the specular highlight survive.

    Returns (output_bgr, alpha_mask).
    """
    if alpha is None:
        alpha = find_ball_mask(bgr, lo, hi, feather)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int16)

    # shift rather than overwrite, so natural hue variation across the ball
    # is preserved instead of being flattened to one value
    core = alpha > 0.5
    if not core.any():
        return bgr.copy(), alpha
    src_hue = float(np.median(hsv[:, :, 0][core]))
    delta = target_hue - src_hue

    shifted = hsv.copy()
    shifted[:, :, 0] = np.mod(shifted[:, :, 0] + delta, 180)
    if jitter_sat:
        s = shifted[:, :, 1].astype(np.float32) * (1.0 + jitter_sat)
        shifted[:, :, 1] = np.clip(s, 0, 255)

    recolored = cv2.cvtColor(shifted.astype(np.uint8), cv2.COLOR_HSV2BGR)

    a3 = alpha[:, :, None]
    out = (recolored.astype(np.float32) * a3 +
           bgr.astype(np.float32) * (1.0 - a3))
    return out.astype(np.uint8), alpha


def mask_health(alpha, shape):
    """Sanity numbers so you can spot a bad mask without eyeballing it."""
    frac = float((alpha > 0.5).sum()) / (shape[0] * shape[1])
    return frac


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--target", default="red")
    p.add_argument("--out", default="out.png")
    p.add_argument("--all", action="store_true", help="contact sheet of all colors")
    p.add_argument("--debug", action="store_true", help="show mask overlay")
    p.add_argument("--probe", action="store_true", help="print ball HSV stats")
    p.add_argument("--lo", nargs=3, type=int, default=list(DEFAULT_LO))
    p.add_argument("--hi", nargs=3, type=int, default=list(DEFAULT_HI))
    p.add_argument("--feather", type=int, default=5)
    p.add_argument("--no-watershed", action="store_true",
                   help="disable saturation-channel watershed refinement "
                        "(fall back to the raw thresholded blob)")
    a = p.parse_args()

    bgr = cv2.imread(a.image)
    if bgr is None:
        raise SystemExit(f"could not read {a.image}")
    lo, hi = tuple(a.lo), tuple(a.hi)

    alpha = find_ball_mask(bgr, lo, hi, a.feather,
                           refine_watershed=not a.no_watershed)
    frac = mask_health(alpha, bgr.shape)
    print(f"mask covers {frac*100:.2f}% of frame")
    if frac == 0:
        print("  WARNING: empty mask -- widen --lo/--hi")
    elif frac > 0.15:
        print("  WARNING: mask very large -- probably catching table/background")

    if a.probe:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        core = alpha > 0.5
        if core.any():
            for i, name in enumerate("HSV"):
                v = hsv[:, :, i][core]
                print(f"  {name}: median {np.median(v):.0f}  "
                      f"p5 {np.percentile(v,5):.0f}  p95 {np.percentile(v,95):.0f}")
        return

    if a.all:
        panels = [label(bgr, "original")]
        for name, hue in TARGET_HUES.items():
            out, _ = recolor_frame(bgr, hue, lo, hi, a.feather, alpha=alpha)
            panels.append(label(out, name))
        rows, per = [], 4
        for i in range(0, len(panels), per):
            row = panels[i:i + per]
            while len(row) < per:
                row.append(np.zeros_like(panels[0]))
            rows.append(np.hstack(row))
        cv2.imwrite(a.out, np.vstack(rows))
        print(f"wrote {a.out}")
        return

    hue = TARGET_HUES.get(a.target)
    if hue is None:
        hue = int(a.target)
    out, _ = recolor_frame(bgr, hue, lo, hi, a.feather, alpha=alpha)

    if a.debug:
        overlay = bgr.copy()
        overlay[:, :, 1] = np.clip(
            overlay[:, :, 1].astype(np.float32) + 110 * alpha, 0, 255).astype(np.uint8)
        strip = np.hstack([label(bgr, "original"),
                           label(overlay, f"mask {frac*100:.1f}%"),
                           label(out, a.target)])
        cv2.imwrite(a.out, strip)
    else:
        cv2.imwrite(a.out, out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()