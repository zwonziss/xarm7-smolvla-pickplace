"""
Replace the tracked ball with a red apple, same size/position/shading --
reuses the SAM2 masks already computed by sam2_track_ball.py.

Unlike recolor.py's hue-shift, this pastes a synthetic procedural albedo into
the mask footprint and multiplies it by the real V-channel brightness there,
so the scene's actual highlight/shadow carries over instead of faked
lighting. The albedo is evaluated directly in normalized mask-centered
coordinates, so it fills whatever silhouette/size the mask has with no
separate image-warping step.

Usage:
    python replace_apple.py --episode 25 --frame 295   # single still
    python replace_apple.py --episode 25 --video        # full demo video
"""
import argparse
from pathlib import Path

import av
import cv2
import numpy as np

from recolor import label

FEATHER = 5


# fixed light direction for the diffuse shading -- static every call, so
# there's no per-frame flicker.
_LIGHT = np.array([-0.5, -0.6, 0.7])
_LIGHT = _LIGHT / np.linalg.norm(_LIGHT)

# fixed highlight patch (a static tint), not a computed specular reflection --
# keeps it reading as a paint highlight rather than a "live" one.
_SHEEN_U, _SHEEN_V, _SHEEN_R = -0.30, -0.35, 0.42

# small, fixed blemish spots (not a repeating texture) so they read as a few
# natural marks and stay stable frame to frame like the rest of the shading.
_rng = np.random.RandomState(3)
_N_SPOTS = 14
_SPOTS = [
    (u0, v0, r0, d0)
    for u0, v0, r0, d0 in zip(
        _rng.uniform(-0.7, 0.7, _N_SPOTS),
        _rng.uniform(-0.7, 0.7, _N_SPOTS),
        _rng.uniform(0.05, 0.11, _N_SPOTS),
        _rng.uniform(0.10, 0.22, _N_SPOTS),
    )
]


COLORS = {
    "red": {"bgr": (12.0, 6.0, 235.0), "imperfections": True},
    "green": {"bgr": (45.0, 255.0, 70.0), "imperfections": True},
    "lemon": {"bgr": (20.0, 235.0, 250.0), "imperfections": False},  # bright yellow, smooth
}


def apple_albedo(u, v, base_bgr=COLORS["red"]["bgr"], imperfections=COLORS["red"]["imperfections"]):
    """BGR albedo as a function of mask-centered, radius-normalized coords."""
    r2 = np.clip(u * u + v * v, 0, 1.0)
    nz = np.sqrt(1.0 - r2)  # unit-length sphere normal (u, v, nz)

    # Lambertian diffuse + ambient floor so the far side isn't pure black;
    # the highlight is handled separately below as a fixed patch.
    ndotl = np.clip(u * _LIGHT[0] + v * _LIGHT[1] + nz * _LIGHT[2], 0.0, 1.0)
    ambient = 0.58
    diffuse = ambient + (1.0 - ambient) * ndotl

    base = np.empty(u.shape + (3,), dtype=np.float32)
    base[..., 0] = base_bgr[0]
    base[..., 1] = base_bgr[1]
    base[..., 2] = base_bgr[2]

    base *= diffuse[..., None]

    if imperfections:
        for u0, v0, r0, d0 in _SPOTS:
            spot = np.exp(-((u - u0) ** 2 + (v - v0) ** 2) / (2 * r0 ** 2))
            base *= (1.0 - d0 * spot)[..., None]

    # sheen patch blended toward white (screen blend) so shading still shows
    # through the gloss
    sheen = np.exp(-((u - _SHEEN_U) ** 2 + (v - _SHEEN_V) ** 2) / (2 * _SHEEN_R ** 2))
    highlight = np.clip(sheen * 0.45, 0, 1)
    base = base * (1 - highlight[..., None]) + 255.0 * highlight[..., None]

    stem_d = (u / 0.06) ** 2 + ((v + 0.82) / 0.10) ** 2
    stem_a = np.clip(1.0 - stem_d, 0.0, 1.0) ** 1.5  # soft-edged, not a hard cutout
    base = base * (1 - stem_a[..., None]) + np.array([95, 110, 125], dtype=np.float32) * stem_a[..., None]

    # small blur to remove the hard analytic edges (stem, highlight boundary)
    # a per-pixel formula produces
    base = cv2.GaussianBlur(base, (7, 7), 0)

    return np.clip(base, 0, 255)


def feather(alpha):
    ksz = FEATHER * 2 + 1
    return cv2.GaussianBlur(alpha, (ksz, ksz), 0)


class PoseTracker:
    """Smooths the object's own tracked center/radius across frames.

    The raw mask's centroid/area jump around during partial occlusion (e.g.
    the gripper during grasp), which would otherwise make the texture
    visibly rescale/slide on those frames since it's parameterized relative
    to (cy, cx, r_est).
    """

    def __init__(self, alpha=0.08):
        self.alpha = alpha
        self.state = None

    def update(self, cy, cx, r_est):
        if self.state is None:
            self.state = (cy, cx, r_est)
        else:
            pcy, pcx, pr = self.state
            a = self.alpha
            self.state = (pcy + a * (cy - pcy), pcx + a * (cx - pcx), pr + a * (r_est - pr))
        return self.state


def replace_with_apple(bgr, mask, color="red", pose=None):
    if not mask.any():
        return bgr.copy()

    ys, xs = np.where(mask)
    if pose is not None:
        cy, cx, r_est = pose
    else:
        cy, cx = ys.mean(), xs.mean()
        r_est = max(np.sqrt(mask.sum() / np.pi), 3.0)

    pad = FEATHER + 4
    y0, y1 = max(0, int(ys.min() - pad)), min(bgr.shape[0], int(ys.max() + pad + 1))
    x0, x1 = max(0, int(xs.min() - pad)), min(bgr.shape[1], int(xs.max() + pad + 1))

    sub_mask = mask[y0:y1, x0:x1].astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    u = (xx - cx) / r_est
    v = (yy - cy) / r_est
    albedo = apple_albedo(u, v, COLORS[color]["bgr"], COLORS[color]["imperfections"])

    # tint from the mask's median brightness -- stable frame to frame (unlike
    # e.g. a brightest-pixel search), so it tracks real lighting without flicker.
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    med_v = float(np.median(hsv[:, :, 2][mask]))
    tint = np.clip(med_v / 150.0, 0.7, 1.3)

    new_patch = np.clip(albedo * tint, 0, 255)
    alpha = feather(sub_mask)[..., None]

    out = bgr.astype(np.float32).copy()
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - alpha) + new_patch * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def load_masks(ep_dir, cam):
    npz = np.load(ep_dir / f"{cam}_sam2_masks.npz")
    shape = tuple(npz["shape"])
    return np.unpackbits(npz["masks"])[: np.prod(shape)].reshape(shape).astype(bool)


def raw_pose(mask):
    ys, xs = np.where(mask)
    return ys.mean(), xs.mean(), max(np.sqrt(mask.sum() / np.pi), 3.0)


def still(episode, frame_idx, color="red"):
    ep_dir = Path("sam2_frames") / f"ep{episode:03d}"
    panels = []
    for cam in ["wrist", "side"]:
        masks = load_masks(ep_dir, cam)
        bgr = cv2.imread(str(ep_dir / cam / f"{frame_idx:05d}.jpg"))
        out = replace_with_apple(bgr, masks[frame_idx], color=color)
        panels.append(np.hstack([label(bgr, f"{cam} original"), label(out, f"{cam} apple")]))
    grid = np.vstack(panels)
    out_path = Path("debug_check") / f"apple_ep{episode:03d}_f{frame_idx:04d}.png"
    cv2.imwrite(str(out_path), grid)
    print(f"wrote {out_path}")


WIDTH, HEIGHT = 640 * 2, 480 + 360


def _write_section(container, stream, ep_dir, wrist_masks, side_masks, total, color):
    wrist_tracker, side_tracker = PoseTracker(), PoseTracker()
    for i in range(total):
        wrist_bgr = cv2.imread(str(ep_dir / "wrist" / f"{i:05d}.jpg"))
        side_bgr = cv2.imread(str(ep_dir / "side" / f"{i:05d}.jpg"))

        wrist_pose = wrist_tracker.update(*raw_pose(wrist_masks[i])) if wrist_masks[i].any() else None
        side_pose = side_tracker.update(*raw_pose(side_masks[i])) if side_masks[i].any() else None
        wrist_out = replace_with_apple(wrist_bgr, wrist_masks[i], color=color, pose=wrist_pose)
        side_out = replace_with_apple(side_bgr, side_masks[i], color=color, pose=side_pose)

        wrist_strip = np.hstack([label(wrist_bgr, f"wrist {i}/{total}"), label(wrist_out, f"apple ({color})")])
        side_strip = np.hstack([label(side_bgr, f"side {i}/{total}"), label(side_out, f"apple ({color})")])
        combined = cv2.cvtColor(np.vstack([wrist_strip, side_strip]), cv2.COLOR_BGR2RGB)

        av_frame = av.VideoFrame.from_ndarray(combined, format="rgb24")
        for packet in stream.encode(av_frame):
            container.mux(packet)
        if i % 100 == 0:
            print(f"  [{color}] {i}/{total}")


def _write_divider(container, stream, text, n_frames=20):
    card = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
    org = ((WIDTH - tw) // 2, (HEIGHT + th) // 2)
    cv2.putText(card, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    card_rgb = cv2.cvtColor(card, cv2.COLOR_BGR2RGB)
    for _ in range(n_frames):
        av_frame = av.VideoFrame.from_ndarray(card_rgb, format="rgb24")
        for packet in stream.encode(av_frame):
            container.mux(packet)


def video(episode, color="red"):
    ep_dir = Path("sam2_frames") / f"ep{episode:03d}"
    wrist_masks = load_masks(ep_dir, "wrist")
    side_masks = load_masks(ep_dir, "side")
    total = wrist_masks.shape[0]

    out_path = Path("videos") / f"apple_demo_ep{episode:03d}.mp4"
    container = av.open(str(out_path), mode="w")
    stream = container.add_stream("libx264", rate=30)
    stream.width, stream.height = WIDTH, HEIGHT
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "23", "preset": "medium"}

    _write_section(container, stream, ep_dir, wrist_masks, side_masks, total, color)

    for packet in stream.encode():
        container.mux(packet)
    container.close()
    print(f"wrote {out_path}")


def video_multi(episode, colors):
    """One file, one section per color back-to-back, with a title card
    between sections."""
    ep_dir = Path("sam2_frames") / f"ep{episode:03d}"
    wrist_masks = load_masks(ep_dir, "wrist")
    side_masks = load_masks(ep_dir, "side")
    total = wrist_masks.shape[0]

    out_path = Path("videos") / f"apple_demo_ep{episode:03d}_{'_'.join(colors)}.mp4"
    container = av.open(str(out_path), mode="w")
    stream = container.add_stream("libx264", rate=30)
    stream.width, stream.height = WIDTH, HEIGHT
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "23", "preset": "medium"}

    for color in colors:
        _write_divider(container, stream, f"{color.upper()} APPLE")
        _write_section(container, stream, ep_dir, wrist_masks, side_masks, total, color)

    for packet in stream.encode():
        container.mux(packet)
    container.close()
    print(f"wrote {out_path}")


def video_side_by_side(episode, colors):
    """One file, one pass: [original | apple(color1) | apple(color2) | ...]
    side by side per camera row, same frame/time for every color."""
    ep_dir = Path("sam2_frames") / f"ep{episode:03d}"
    wrist_masks = load_masks(ep_dir, "wrist")
    side_masks = load_masks(ep_dir, "side")
    total = wrist_masks.shape[0]

    width = 640 * (len(colors) + 1)
    height = 480 + 360
    out_path = Path("videos") / f"apple_demo_ep{episode:03d}_sbs_{'_'.join(colors)}.mp4"
    container = av.open(str(out_path), mode="w")
    stream = container.add_stream("libx264", rate=30)
    stream.width, stream.height = width, height
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "23", "preset": "medium"}

    wrist_tracker, side_tracker = PoseTracker(), PoseTracker()
    for i in range(total):
        wrist_bgr = cv2.imread(str(ep_dir / "wrist" / f"{i:05d}.jpg"))
        side_bgr = cv2.imread(str(ep_dir / "side" / f"{i:05d}.jpg"))

        wrist_pose = wrist_tracker.update(*raw_pose(wrist_masks[i])) if wrist_masks[i].any() else None
        side_pose = side_tracker.update(*raw_pose(side_masks[i])) if side_masks[i].any() else None

        wrist_panels = [label(wrist_bgr, f"wrist {i}/{total}")]
        side_panels = [label(side_bgr, f"side {i}/{total}")]
        for color in colors:
            wrist_panels.append(
                label(replace_with_apple(wrist_bgr, wrist_masks[i], color=color, pose=wrist_pose), color))
            side_panels.append(
                label(replace_with_apple(side_bgr, side_masks[i], color=color, pose=side_pose), color))

        combined = cv2.cvtColor(
            np.vstack([np.hstack(wrist_panels), np.hstack(side_panels)]), cv2.COLOR_BGR2RGB)

        av_frame = av.VideoFrame.from_ndarray(combined, format="rgb24")
        for packet in stream.encode(av_frame):
            container.mux(packet)
        if i % 100 == 0:
            print(f"  {i}/{total}")

    for packet in stream.encode():
        container.mux(packet)
    container.close()
    print(f"wrote {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episode", type=int, default=25)
    p.add_argument("--frame", type=int, default=None)
    p.add_argument("--video", action="store_true")
    p.add_argument("--color", default="red", choices=list(COLORS))
    p.add_argument("--multi", default=None,
                   help="comma-separated colors, e.g. red,green -- renders one "
                        "file with a section per color")
    p.add_argument("--side-by-side", default=None,
                   help="comma-separated colors, e.g. red,green -- renders one "
                        "file with all colors shown side by side per frame")
    a = p.parse_args()

    if a.side_by_side:
        video_side_by_side(a.episode, [c.strip() for c in a.side_by_side.split(",")])
    elif a.multi:
        video_multi(a.episode, [c.strip() for c in a.multi.split(",")])
    elif a.video:
        video(a.episode, color=a.color)
    else:
        still(a.episode, a.frame if a.frame is not None else 295, color=a.color)


if __name__ == "__main__":
    main()
