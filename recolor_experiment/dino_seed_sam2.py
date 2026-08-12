"""
Replace sam2_track_ball.py's HSV-based seed finder with Grounding DINO.

The problem this fixes: `sam2_track_ball.py`'s `find_seed_frame` used the old
`find_ball_mask` (HSV thresholding) to find one rough box to hand SAM2, but
only scanned the first 60 frames and gave up (`SystemExit`) if HSV never
produced a plausible blob in that window -- which happens whenever the ball
starts off-camera, occluded, or blended into the table under bad lighting
(see findings.md addenda 3/5/6 for how often HSV's blob-selection picks the
wrong thing even when the ball IS visible). SAM2 itself is fine once it has
a correct seed; the seed-finding step was the weak link.

Fix: scan frames in order with Grounding DINO (open-vocabulary, text-prompted
detector) for "an orange ball." instead of an HSV blob. First frame that
clears the confidence threshold becomes the seed frame/box, same as before --
everything downstream (SAM2 video predictor, forward+backward propagation,
output format) is unchanged, so make_video_sam2.py and validate_sam2_ep25.py
work on this script's output with no changes. Scans the *whole* episode by
default (not just 60 frames), since "ball never appears in an early window"
was exactly the failure mode being fixed.

Requires sam2_extract_episode.py already run for this episode (needs the
JPEG frame directories under sam2_frames/). First run also downloads
Grounding DINO tiny (~170M params) from the Hugging Face Hub -- needs
internet access once; cached under ~/.cache/huggingface after that.

Usage:
    python sam2_extract_episode.py --episode 25       # once per episode
    python dino_seed_sam2.py --episode 25 --cam wrist
    python dino_seed_sam2.py --episode 25 --cam side
"""
import argparse
import gc
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

SAM2_REPO = Path("sam2_repo")
CHECKPOINT = SAM2_REPO / "checkpoints" / "sam2.1_hiera_base_plus.pt"
CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"

DINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
DEFAULT_PROMPT = "an orange ball."


def find_seed_frame_dino(frame_dir, prompt=DEFAULT_PROMPT, score_thresh=0.5,
                          min_streak=3, max_jump_frac=0.15, max_box_area_frac=0.20,
                          static_span_frames=150, static_move_px=40.0,
                          max_scan=None, device="cuda"):
    """First frame of a confirmed detection run of `prompt` above
    `score_thresh` in roughly the same place -> (frame_idx, box_xyxy). Scans
    the whole episode unless `max_scan` caps it. Loads/frees its own model so
    it doesn't compete with SAM2 for VRAM.

    A single-frame hit is not enough to trust: verified on ep003/wrist that
    wood-grain marks and a cyan-bowl-edge fragment clear 0.34-0.48 confidence
    as "an orange ball" with zero ball in frame (frames 0-40, static/drifting
    false positives), while the real ball -- once actually visible from frame
    41 on -- scores 0.78+ and holds a stable, slowly-moving box for dozens of
    consecutive frames. Requiring `min_streak` consecutive above-threshold
    hits that don't teleport more than `max_jump_frac` of the frame diagonal
    apart turns that score/stability gap into a cheap, effective filter
    instead of trusting one lucky frame.

    max_box_area_frac catches a failure the position-jump check can't: on a
    different dataset's wrist camera this model locked onto a box covering
    essentially the ENTIRE frame for several consecutive frames, which passes
    the streak check trivially since a full-frame box's center never moves.
    Any candidate bigger than this fraction of the frame can't be a small
    ball at any legitimate camera distance and is treated as no detection.

    static_span_frames/static_move_px catch a second, subtler failure the
    jump check can't: on that same dataset's wrist camera, seeing on a
    different episode, this model locked onto a small dark hardware bracket
    and tracked it rock-steady for an entire ~550-frame episode -- coverage
    sat at a nearly-constant ~0.2-0.3% throughout, far tighter than a real
    manipulated ball's varying apparent size/position. A wrist camera is
    typically mounted on the gripper itself, so anything rigidly attached to
    the gripper stays at a fixed pixel position no matter how the arm moves
    -- exactly what a position-jump check can't catch, since it never jumps,
    it just never moves at all. Once a streak clears `min_streak`, it isn't
    accepted until either (a) its centroids have moved more than
    `static_move_px` total, or (b) it's run for `static_span_frames` frames
    without that much movement, in which case it's rejected as a static rig
    fixture and the scan keeps looking.
    """
    frames = sorted(frame_dir.glob("*.jpg"), key=lambda p: int(p.stem))
    if max_scan is not None:
        frames = frames[:max_scan]

    processor = AutoProcessor.from_pretrained(DINO_MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_MODEL_ID).to(device)
    model.eval()

    streak = []  # [(idx, box, (cx, cy)), ...]
    found = None
    t0 = time.perf_counter()
    try:
        for idx, fp in enumerate(frames):
            image = Image.open(fp).convert("RGB")
            inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            result = processor.post_process_grounded_object_detection(
                outputs, threshold=score_thresh, text_threshold=score_thresh,
                target_sizes=[image.size[::-1]],
            )[0]

            if idx % 50 == 0:
                print(f"  scanned {idx}/{len(frames)} frames, streak={len(streak)}...")

            if len(result["scores"]) == 0:
                streak = []
                continue

            best = int(torch.argmax(result["scores"]))
            box = tuple(round(v, 1) for v in result["boxes"][best].tolist())

            box_area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
            frame_area = image.width * image.height
            if box_area / frame_area > max_box_area_frac:
                streak = []
                continue

            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            diag = (image.width ** 2 + image.height ** 2) ** 0.5

            if streak:
                pcx, pcy = streak[-1][2]
                if ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5 > max_jump_frac * diag:
                    streak = []  # discontinuity -- this isn't the same object, restart

            streak.append((idx, box, (cx, cy)))

            if len(streak) >= min_streak:
                cxs = [c[2][0] for c in streak]
                cys = [c[2][1] for c in streak]
                movement = ((max(cxs) - min(cxs)) ** 2 + (max(cys) - min(cys)) ** 2) ** 0.5

                if static_span_frames is None or movement > static_move_px:
                    seed_idx, seed_box, _ = streak[0]
                    elapsed = time.perf_counter() - t0
                    print(f"  confirmed: {len(streak)} hits starting frame {seed_idx}, "
                          f"box={seed_box}, moved {movement:.0f}px  ({elapsed:.1f}s)")
                    found = (seed_idx, seed_box)
                    break
                elif len(streak) >= static_span_frames:
                    print(f"  rejected: frames {streak[0][0]}-{streak[-1][0]} held a stable "
                          f"detection but moved only {movement:.0f}px over {len(streak)} "
                          f"frames -- likely a fixed rig fixture, not the ball. Resuming scan.")
                    streak = []
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    return found if found else (None, None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episode", type=int, default=25)
    p.add_argument("--cam", choices=["wrist", "side"], required=True)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--score-thresh", type=float, default=0.5)
    p.add_argument("--min-streak", type=int, default=3,
                    help="consecutive above-threshold hits required before trusting a seed")
    p.add_argument("--max-scan", type=int, default=None,
                    help="cap frames scanned for a seed (default: whole episode)")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    frame_dir = Path("sam2_frames") / f"ep{a.episode:03d}" / a.cam
    if not frame_dir.exists():
        raise SystemExit(f"{frame_dir} missing -- run "
                          f"'python sam2_extract_episode.py --episode {a.episode}' first")

    print(f"{a.cam}: scanning for '{a.prompt}' with Grounding DINO "
          f"(threshold={a.score_thresh}, min_streak={a.min_streak})...")
    seed_idx, box = find_seed_frame_dino(
        frame_dir, prompt=a.prompt, score_thresh=a.score_thresh,
        min_streak=a.min_streak, max_scan=a.max_scan)
    if seed_idx is None:
        raise SystemExit(f"Grounding DINO never sustained a detection of '{a.prompt}' above "
                          f"{a.score_thresh} for {a.min_streak} consecutive frames anywhere "
                          f"in this episode -- try a lower --score-thresh, a smaller "
                          f"--min-streak, or a different --prompt")
    print(f"{a.cam}: seeding SAM2 from frame {seed_idx}, box={box}")

    from sam2.build_sam import build_sam2_video_predictor
    predictor = build_sam2_video_predictor(CONFIG, str(CHECKPOINT), device="cuda")

    state = predictor.init_state(video_path=str(frame_dir))
    predictor.add_new_points_or_box(
        state, frame_idx=seed_idx, obj_id=1, box=np.array(box, dtype=np.float32))

    n_frames = state["num_frames"]
    h, w = state["video_height"], state["video_width"]
    masks = np.zeros((n_frames, h, w), dtype=bool)

    for out_idx, out_obj_ids, out_logits in predictor.propagate_in_video(state):
        masks[out_idx] = (out_logits[:, 0] > 0.0).cpu().numpy()[0]
    if seed_idx > 0:
        for out_idx, out_obj_ids, out_logits in predictor.propagate_in_video(state, reverse=True):
            masks[out_idx] = (out_logits[:, 0] > 0.0).cpu().numpy()[0]

    out_path = Path(a.out) if a.out else frame_dir.parent / f"{a.cam}_sam2_masks.npz"
    if out_path.exists():
        print(f"  note: overwriting existing {out_path}")
    np.savez_compressed(out_path, masks=np.packbits(masks, axis=None),
                         shape=masks.shape, seed_idx=seed_idx, box=box)

    coverage = masks.reshape(n_frames, -1).mean(axis=1)
    print(f"wrote {out_path}: {n_frames} frames, coverage min/median/max = "
          f"{coverage.min()*100:.2f}/{np.median(coverage)*100:.2f}/{coverage.max()*100:.2f}%")
    print(f"empty masks: {(coverage == 0).sum()}/{n_frames}")


if __name__ == "__main__":
    main()
