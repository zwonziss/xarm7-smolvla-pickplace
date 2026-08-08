# HSV recolor augmentation — validation findings

Dataset: `lerobot_recordings_high_quality/` (LeRobot v3.0, local, 67 episodes / 35,193
frames, 30 fps, task "pick up the orange ball and put it in the cyan bowl", xArm7).
This is the high-quality split (`create_high_quality_dataset.py` kept episodes 55-121
of the original 122-episode `lerobot_recordings/` recording and renumbered them 0-66).
Read-only throughout — nothing in the dataset was modified.

**Camera keys** (do not assume `camera1`/`camera2` — this dataset uses named keys):
| key | resolution | physical camera |
|---|---|---|
| `observation.images.wrist` | 480x640 | RealSense D435i, wrist-mounted |
| `observation.images.side` | 360x640 | Logitech C922, side view |

The "ball" itself is a real orange/tangerine with peel texture, dimpled stem, and a
specular highlight — not a uniform matte sphere. That texture is a real source of
hue/saturation variance baked into every number below.

## Frame extraction

24 frames per camera from 6 episodes (3, 14, 25, 36, 47, 58), one frame per phase per
episode = 24 frame-instants x 2 cameras. Phase timestamps were **not** eyeballed —
they were derived from the recorded gripper channel (`observation.state[:,7]`):
grasp = first frame the gripper crosses halfway from open to its closed value;
release = first frame after that it re-opens past the same midpoint; approach =
midway before the grasp crossing; transport = midway between grasp and release;
bowl = 3 frames after release. This was spot-checked visually against both cameras
(see `frames/`) and the labels hold up — e.g. `frames/wrist/ep025_f0173_grasp.png`
shows the gripper mid-close over the ball, `..._f0357_bowl.png` shows the ball over
the cyan bowl.

Manifest: `frames/manifest.json`. Images: `frames/wrist/`, `frames/side/`.

## Step 3 — HSV probe, default bounds

Defaults (`lo=(5,120,90) hi=(22,255,255)`) were run over all 48 frames via
`analyze_hsv.py` (batch version of `--probe`, same `find_ball_mask` code path).

| camera | H median (p5-p95) | S median (p5-p95) | V median (p5-p95) | coverage min/median/max | empty | large(>15%) |
|---|---|---|---|---|---|---|
| wrist | 8 (4-12) | 147 (118-192) | 170 (130-198) | 0% / 5.5% / **100%** | 2/24 | 6/24 |
| side | 11 (8-13) | 133 (107-151) | 156 (130-189) | 0% / **19.3%** / 25.5% | 1/24 | **22/24** |

(H/S/V stats are of the pixels that already passed the default S>=120 gate, so they
describe "orange-ish enough to pass," not the ball's true unconstrained distribution.)

**The defaults are not usable as shipped.** On the side camera, 22 of 24 frames
(92%) picked up 15-25% of the frame — that's not the ball, it's the wooden table.
Confirmed visually: `debug_check/side_approach_S120.png` shows the mask (green)
covering nearly the entire tabletop while completely missing the actual ball sitting
on it. On the wrist camera, defaults produced two 100%-coverage frames (also
background, e.g. `debug_check/wrist_bowl_S120.png`) alongside two fully-empty frames.

## Step 3 — saturation floor sweep

Swept S from 40-220 (coarse, step 10) and 100-170 (fine, step 5), H/V held at
defaults, full per-frame table in the run logs and `hsv_report.json`. Two very
different sweep shapes:

- **Wrist**: background contamination (100% spikes) appears scattered across
  various S values per-frame and disappears once S >= ~140-145, with no more spikes
  observed up to 170. Real per-frame coverage in the 140-150 range is stable
  (doesn't collapse), i.e. there's a genuine plateau.
- **Side**: every one of the 24 frames shows the *same* ~15-28% "coverage" at low S,
  collapsing sharply to <1% somewhere between S=130 and S=150. That uniformity
  across every phase/episode is itself the tell — a real ball's apparent size
  should vary a lot by phase, a background table shouldn't. Visually confirmed the
  low-S mask is the table (`debug_check/side_approach_S120.png`) and the high-S mask
  is the actual (tiny) ball (`debug_check/side_approach_S150.png`). One episode
  (ep47) needed S=150, not 140, to fully clear a lingering ~5-7% contamination
  patch that turned out to be a bright floor-tile reflection, not the ball
  (`debug_check/side_ep047grasp_S140.png` vs `..._S150.png`).

**Recommended bounds:**

| camera | `--lo` | `--hi` |
|---|---|---|
| wrist | `5 145 90` | `22 255 255` |
| side | `5 150 90` | `22 255 255` |

**Do the cameras need different bounds?** Only marginally — 145 vs 150 on the S
floor, H and V untouched. I expected the RealSense and the C922 to need visibly
different windows (different color response, per your hypothesis); what actually
differs far more than the *bounds* is the *signal strength* once you apply them:
wrist mask coverage after tuning is 0-9.7% of frame (median 2.6%), side is 0-0.6%
(median 0.33%) — a ~10x gap. The side camera doesn't need a different hue/sat
window so much as it's working with an order of magnitude less real signal to
threshold in the first place, because the ball is small and distant in that wide
side view.

## Step 4 — contact sheets

- `sheets/mask_overlay_wrist.png`, `sheets/mask_overlay_side.png` — all 24 frames
  per camera, green mask overlay, tuned bounds, phase/episode/coverage% labeled.
- `sheets/allcolors_wrist.png`, `sheets/allcolors_side.png` — one frame per phase
  from episode 25, all 7 target hues.

Look at `allcolors_wrist.png` directly — it's the clearest single artifact for
judging this augmentation. The **approach** row recolors convincingly across all 7
colors. The **grasp** and **transport** rows show *no visible change at all* in any
of the 7 panels — the mask is either empty or a sliver too small to register. The
**bowl** row recolors but only a patchy crescent of the ball, not the whole visible
surface.

## Step 5 — honest results

### Mask coverage (tuned bounds, 24 frames/camera)

| camera | min | median | max | empty | >15% (bg) |
|---|---|---|---|---|---|
| wrist | 0% | 2.64% | 9.70% | **2/24** | 0/24 |
| side | 0% | 0.33% | 0.59% | **2/24** | 0/24 |

Per-phase median coverage:

| phase | wrist | side |
|---|---|---|
| approach | 1.36% | 0.49% |
| grasp | 1.57% (1 empty) | 0.42% |
| transport | 2.42% (1 empty) | 0.22% |
| bowl | 7.28% | 0.11% (2 empty) |

### Which phases fail, and why

- **Grasp (wrist)**: exactly the occlusion problem you predicted, plus one thing
  neither of us predicted. `ep025_f0173_grasp`: gripper visually covers ~90% of the
  ball, mask correctly finds the visible sliver (1.1%) but it's too small to
  produce a perceptible recolor. `ep003_f0180_grasp`: **0% mask at every S value
  from 40 to 155** — not an occlusion problem, a *segmentation* problem. The raw
  HSV threshold (before blob selection) hits 64% of the entire frame as one
  connected blob (table + ball, no saturation gap between them under this
  episode's lighting), which exceeds the code's 25% max-area cap and gets thrown
  out entirely — leaving nothing. No saturation floor fixes this; the ball and
  table are the same color region in this frame, full stop. This is a structural
  limitation of `find_ball_mask`'s connected-component approach, not a tuning
  problem.

- **Transport (wrist)**: motion blur was your hypothesis; what I actually found
  more often is the ball being **mostly or entirely out of the wrist camera's
  frame** during the carry motion — the wrist cam's FOV is narrow and close, and
  as the arm rotates to move over the bowl the ball frequently isn't centered
  under it. `ep025_f0263_transport` (2.0% mask) is a small correctly-located sliver
  of ball peeking in at the top edge of frame (`debug_check/wrist_ep025transport_S145.png`)
  — real signal, just barely there.

- **Bowl (wrist)**: consistently the *best*-performing phase (median 7.3%,
  never empty) — the wrist camera is closest and most overhead here. Recoloring
  works, though only on the visible crescent of the ball (the rest is inside/behind
  the bowl rim from this angle).

- **Bowl (side)**: consistently the *worst* phase for the side camera — 2 of 6
  sampled episodes (ep036, ep058) went to **0% mask** because the ball, once
  inside the cyan bowl, sits in shadow and its visible pixels drop below any safe
  saturation floor (`debug_check/side_ep036bowl_S150.png`,
  `..._ep058bowl_S150.png` — you can see the dim orange smudge inside the bowl in
  the original that the mask correctly declines to touch, since including it would
  reopen the table-contamination problem).

- **Side camera overall**: even where it "works," coverage tops out at 0.59% of
  frame. That's genuinely tiny — a few hundred pixels. The all-colors sheet for
  side (`sheets/allcolors_side.png`) shows the recolor is visible if you look for
  it, but it's a small dot, not a convincing full-ball recolor the way the wrist
  approach frames are.

### Verdict

**Wrist camera: usable, with a known failure rate.** With the tuned bounds
(`5 145 90` / `22 255 255`), background contamination is eliminated (0/24 large
masks vs. 6/24 at default), and the augmentation looks good in the approach and
bowl phases. But roughly 1 in 12 frames (2/24 in this sample) will be a hard,
untunable failure (empty mask from ball/table blob-merging), and grasp/transport
frames frequently produce only a sliver-sized effect. For a training augmentation
that's probably tolerable — a no-op frame is just an unaugmented duplicate, not
corrupted data — but you should expect the effective augmentation rate to be well
under 24/24, concentrated in approach/bowl frames.

**Side camera: I would not trust this as currently built.** Even after correctly
excluding the table (which the defaults do *not* do — 92% of default-bound frames
were majority background), the true ball signal is only a few hundred pixels, and
it disappears completely whenever the ball is inside the bowl. An augmentation
that mostly recolors nothing, and outright fails during the exact phase where the
task resolves (ball-in-bowl), is not something I'd ship into a research pipeline
without a fix. This is exactly the plainly-bad result you asked me to surface
rather than paper over.

### What would actually fix it

1. **Guard against the blob-merge failure directly**: reject any candidate blob
   that touches the image border on more than one side, or cap on solidity as well
   as circularity — the ep003 grasp/transport failures are a giant background blob
   winning by default because it's the only candidate, not because it looks round.
2. **Side camera needs a different strategy, not different bounds**: HSV alone
   is asking a wide-FOV, low-saturation-signal small object to compete against a
   warm-toned table of nearly the same hue. A position prior (e.g. from the
   wrist-camera detection, or a static background subtraction against an empty-table
   reference frame) to gate *where* to look before thresholding would likely help
   far more than any further S adjustment.
3. **Treat grasp/transport as known-weak phases**, not a target for more HSV
   tuning — the occlusion and out-of-frame cases are geometric, not photometric,
   and no HSV window fixes geometry.

## Addendum — shadow-strip fix + full-episode video

You flagged two frames (`debug_check/wrist_bowl_S145.png`,
`debug_check/side_ep047grasp_S150.png`) as the best-looking results but noted the
recolor "looks weird" — zooming in, the cause was the ball's own cast shadow on
the table. The shadow is a dim version of the same warm hue, touches the ball
with no HSV gap, and rides along as part of the same connected blob, so it was
getting recolored too (most visibly in `side_ep047grasp`: a red smear on the
table below the ball, in the `red` panel).

**Fix, applied to `find_ball_mask` in `recolor.py`** (on by default, via new
`strip_shadow=True` param): after picking the best round blob, run Otsu
thresholding on V *within that blob only* to split "bright ball body" from
"dimmer attached shadow," and keep only the larger, brighter piece. Verified:

- `debug_check/side_ep047grasp_S150_fixed.png` — shadow smear gone, ball alone
  recolors cleanly (mask 0.46% -> 0.24%, all of the drop is shadow pixels).
- `debug_check/wrist_bowl_S145_fixed.png` — ball recolors cleanly, no dark
  shadow patch (mask 6.4% -> 4.8%, some legitimate ball-edge pixels near the
  shadow boundary were lost along with it — an acceptable trade for not
  smearing color onto the table).
- Re-ran the fix across all 48 validation frames: same 2/24 (wrist) and 2/24
  (side) hard failures as before (unrelated to shadows), zero new empties, zero
  new large-background masks. `sheets/*.png` were regenerated with the fix.

**Full-episode video**: `videos/recolor_demo_ep025.mp4` — every frame (558,
30fps) of episode 25, both cameras, tuned bounds + shadow fix, recolored to
green for contrast. Layout per frame: wrist strip (original | mask | recolored)
stacked above the side strip, same 3 panels.

Rendering the *entire* episode (rather than 4 gripper-triggered instants)
surfaced two things the 24-frame sample missed, because that sample was
biased toward moments of active manipulation:

- **Wrist empty-mask rate over the full episode is 29% (162/558)**, far above
  the 8% (2/24) the phase-sampled set suggested. Most of that gap is idle/
  transit frames (arm settling, retreating after drop-off) that our 4-phase
  sampling scheme never captured — frames where the ball legitimately isn't
  well-framed, not new bugs.
- **A 4-frame background-contamination burst (local frames 406-409, ~13.8%
  coverage)** that the tuned S=145 bound was supposed to have eliminated.
  Root cause (`debug_check/wrist_ep025_localf407.png`): a *different* bug from
  the shadow-merge one — here the whole frame goes to 100% mask because the
  picked blob's background isn't singly-connected to the image border, so the
  hole-fill flood-fill (meant to patch the ball's specular highlight) leaks and
  fills the entire frame. Shadow-stripping doesn't catch this because the
  contaminating region is roughly uniform brightness, not a dim attachment.
  Watch for this in the video around frame ~406/558 on the wrist panel.

Net effect: the shadow fix is a real improvement and the video is honest about
it, but it also surfaced that both the empty-rate and the flood-fill edge case
are worse/more frequent over a full episode than the stratified 24-frame
sample implied. If you want the flood-fill bug patched too (e.g. reject any
selected blob whose background touches the frame border at more than one
disconnected point before hole-filling), say so — I didn't do it here since it
wasn't part of what you asked for this round.

## Addendum 2 — fixed the flood-fill leak, grew the mask, found a worse bug

You asked for two things: stop the wrist mask from sometimes covering the
table, and get the side mask to cover more of the ball (it was undercovering).

**Fix 1 — the flood-fill leak (`_fill_holes` in `recolor.py`).** The 406-409
wrist burst from the last addendum was a real bug, not noise: hole-filling
used `cv2.floodFill` from image corner (0,0), which assumes the blob's
background is one region touching the border. When the blob's shape splits
the background into more than one disconnected patch, flood-fill only clears
the patch reachable from the corner and "fills" everything else — which can
mean the whole frame. Replaced with contour-hierarchy hole filling (fill only
contours that are literally nested inside another contour of the same mask,
no border-connectivity assumption). Result on full episode 25 (558 frames,
wrist): max coverage 100% -> 12.69%, large(>15%) frames 4 -> **0**.

**Fix 2 — local hysteresis growth (`grow_s_relax`/`grow_radius` in
`find_ball_mask`, on by default).** The strict S floor needed to keep the
table out also cuts off real ball pixels near the rim/shadow side, especially
on the side camera where the ball is small to begin with. Added: after the
core blob is confirmed, pixels passing a *relaxed* S floor (-50) within a
small radius (20px) of that confirmed blob are added back, then shadow-strip
runs again to discard anything dim that came along. Because growth is local
(radius-limited) and must stay 8-connected to the already-confirmed blob, it
can't reach across the frame to the table the way lowering the global S floor
did. Verified on the 24-frame set: side coverage mean 0.17% -> 0.33% (roughly
2x, `sheets/mask_overlay_side.png`/`allcolors_side.png` regenerated), wrist
mean 2.53% -> 2.95%, same 2/24 empties on each camera as before, zero new
large-background masks. `videos/recolor_demo_ep025.mp4` regenerated with both
fixes.

**What growth did *not* fix, and led me to something worse.** Testing growth
on the side "bowl" frames, I found the mask landing on a completely
disconnected patch of table/floor, not the ball — and confirmed this happens
with growth *disabled too*, so it predates today's changes. In
`ep014_f0508_bowl`, blob selection (`circ * sqrt(area)`) is choosing between
a 135px, circularity-0.48, meanS-174 blob **located on the actual ball**, and
a 1302px, circularity-0.26, meanS-154 blob **on a table reflection** — the
reflection wins (score 9.4 vs 5.6) because the formula only discounts low
circularity by a square root of area, not enough to offset a 10x size
advantage. I checked all 6 sampled side "bowl" frames: **3 of 6
(`ep014`, `ep025`, `ep047`) show this exact failure** — confirmed via
`debug_check/final_side_ep014bowl.png` and `..._ep025bowl.png`, where the
`red` panel shows the ball still fully orange (untouched) while a disconnected
green/red blob sits elsewhere in the frame. This is worse than what last
round's findings said: it's not just that side-camera bowl-phase coverage is
tiny, it's that roughly half the time the non-empty mask isn't on the ball at
all.

I did not fix this. I tried a few score reweightings (folding in mean S
and/or V multiplicatively) and none reliably flip the ordering without
being fragile — the reflection's mean saturation (154) is close enough to the
ball's (174) that per-pixel brightness/color alone doesn't separate them; the
real tell is the small-and-round vs. large-and-diffuse shape difference, and
any fix robust enough to lean on that (e.g. a hard circularity floor, or
tracking the ball's position across frames so a new candidate has to be near
the last confirmed one) is a bigger change than fits this round, and one I
haven't validated broadly enough to ship with confidence. Flagging this
plainly rather than quietly shipping a "more covered" side camera that's
sometimes confidently wrong about *what* it covered.

## Addendum 3 — saturation-channel watershed: the real fix for undercoverage

You showed a frame where the ball/table contrast is obviously clear to a human
but the mask still only covered about half the ball, split cleanly down the
middle — and asked for something more capable than hand-tuned HSV bounds.

**Why a fixed S floor could never get the whole ball.** I tried GrabCut first
(OpenCV, no new dependency) seeded from the existing mask — it barely
expanded, because in raw color space the ball's overall statistics aren't
that different from the table's; there's no strong color-model boundary for
it to lock onto. I then checked whether the ball's edge is even visible to
classical edge detection: Canny on grayscale finds the ball's *surface
texture* (peel dimples, the stem) but not its silhouette, because the ball
and the warm-lit wood are similarly bright in plain luminance too.
**The saturation channel is where they actually differ**, across the ball's
*entire* surface, shaded side included (shadow mostly costs V in HSV, not S):
in the raw S channel the ball renders as a clean, fully-lit disc on a darker
background, with a sharp true edge. That's the signal a fixed global S
threshold was throwing away by construction — one number can't be both loose
enough to keep the shaded hemisphere and tight enough to exclude the table.

**Fix, in `recolor.py`:** `_watershed_refine` runs marker-controlled
`cv2.watershed` on the (blurred) S channel, seeded from the existing
confirmed blob (widened first by the old local-growth step, `_local_grow`,
so the seed is reasonably centered rather than a stray fragment like a single
specular highlight) — it floods outward until it hits the ball's real
saturation drop-off, recovering the shaded hemisphere a threshold has to
sacrifice. `watershed_max_frac` (0.15) is a safety net: if the expansion blows
past that, it's discarded and the pre-refinement blob is kept, so a bad seed
stays a small bad result instead of a large confident one.

Verified on your example (`ep058_f0051_approach`, wrist): mask went from
splitting the ball roughly in half to covering ~95% of it in one contiguous
region (`debug_check/final_ws_wrist_approach_blue.png`). Across the full
24-frame set: wrist median coverage 2.4% -> **6.6%** (mean 6.7%), side mean
0.33% -> **0.95%**; same 2/24 hard-empty frames on each camera as always
(ep003 grasp/transport, ep036/ep058 bowl — geometric occlusion and
in-shadow-inside-the-bowl, not fixable by any color-space trick), zero new
>15% background masks. Full episode 25 (558 frames): wrist median 0.94% ->
**4.60%**, side mean 0.57% -> **1.70%**, still 0 large-background incidents.
Cost: ~440ms/frame on wrist (mostly the watershed call, run on a cropped
window sized to the ball, not the full frame), ~90ms/frame on side (smaller
window) — fine for offline preprocessing, worth knowing if you intended to
call this inside a training-time dataloader instead of as a one-time pass.
`sheets/*.png` and `videos/recolor_demo_ep025.mp4` regenerated.

**The wrong-blob-selection bug from Addendum 2 is still there, and now more
visible.** Watershed expands whatever seed it's handed — a correct seed grows
into the full ball, a wrong seed (a table reflection previously winning
`_pick_best_blob`'s roundness-based scoring) now grows into a bigger, more
visible wrong patch instead of a subtle one. `watershed_max_frac` catches the
worst cases, but the previously-known ones (`ep014`/`ep025`/`ep047` bowl-phase
side frames) still land under the 0.15 cap and are still wrong — visible in
`sheets/mask_overlay_side.png` as a disconnected green blob nowhere near the
ball. New this round: `ep014` **transport** (not previously flagged) shows the
same failure at 9.6% coverage, meaning this isn't confined to the bowl phase
specifically — it happens whenever the true ball signal is weak enough
relative to a stray bright patch elsewhere in frame, in any phase. I still
haven't fixed the underlying blob-selection scoring; that remains the honest
caveat on the side camera.

## Addendum 4 — tried to fix blob selection directly, it regressed; disabled
## masking post-drop instead

You confirmed the wrong-blob bug with a wrist-camera screenshot (ball hidden
behind the bowl rim, mask instead covering a jagged patch of table at bottom
left) — the same failure as Addendum 3, now also on wrist, not just side.

**First attempt: a circularity floor in `_pick_best_blob`.** The known-bad
blob in `ep014_f0508_bowl` is a 1302px, circularity-0.26 table reflection
beating a 135px, circularity-0.48 blob sitting right on the actual ball.
Disqualifying any candidate below circularity 0.35 before scoring fixes that
one case exactly (only the real ball blob survives the filter). But rerunning
it across the full 24-frame set regressed hard: **wrist empty-mask count went
from 2/24 to 9/24** — grasp/transport frames, where the visible ball is a
genuinely irregular sliver because the gripper is partially occluding it, got
disqualified by the same filter that was supposed to reject reflections. A
partially-occluded ball fragment and a stray table reflection can both be
"large and not very round" or "small and irregular" — circularity alone
doesn't reliably tell them apart, and I couldn't find an area/circularity
combination that fixed the known bad cases without breaking the already-weak
grasp/transport frames worse. Reverted; not in `recolor.py`.

**What actually fixes it: don't mask what you can't see.** You said it
directly — after the ball drops, it's not clearly visible, so stop trying.
Every confirmed instance of this bug (`ep014`/`ep025`/`ep047` bowl-phase side
frames, this round's wrist example, `ep014` transport) shares one root cause:
the true ball signal is weak enough that a stray bright patch elsewhere wins.
The gripper channel already tells us exactly when that regime starts — it's
the same close-then-reopen transition `extract_frames.py` uses for phase
labeling. `make_video.py` now computes `find_release_idx` per episode and
sets alpha to all-zero (no mask, no recolor, original frame passed through
unchanged) from that frame onward, on both cameras. This isn't a `recolor.py`
change — `find_ball_mask` is a stateless per-frame function with no access to
robot state, so it has no way to know "this is after the drop." The policy
has to live at the caller level, wherever you have access to the episode's
`observation.state`; a training dataloader wrapping `recolor_frame` per-frame
would need the equivalent of `mask_enabled = frame_idx < release_idx` passed
in alongside the image.

Verified on episode 25: `find_release_idx` -> frame 354/558. Frame 353 (last
masked frame) still shows the table patch — that bug is unfixed, not hidden.
Frame 357 shows "mask disabled (post-drop)" and the recolor panel is pixel-
identical to the original. `videos/recolor_demo_ep025.mp4` regenerated with
this policy; the entire post-drop tail of the episode (frames 354-558, ~35%
of it) is now a clean pass-through instead of a coin-flip between "small
correct mask" and "confidently wrong."

This trades coverage for correctness on purpose: real, if weak, ball
coverage in the bowl (like the legitimate small masks in `ep003`/`ep047`
bowl-phase frames from earlier addenda) is now also disabled, not just the
wrong ones — I can't tell them apart per-frame without the state signal
doing the work, and the state signal is binary (before/after release). If you
want the ball recolored while genuinely visible sitting in the bowl too,
that needs the blob-selection fix I couldn't get working, not this policy.

## Addendum 5 — temporal filtering helps flicker, not a stable false positive

You flagged the same wrong-blob pattern again, this time at frame 306 — still
inside the pre-drop window (release_idx=354), so the Addendum 4 fix didn't
touch it, and pointed out the mask is inconsistent frame-to-frame ("stutters")
in general.

**Stuttering, diagnosed:** tracked the raw per-frame centroid of
`find_ball_mask`'s output across all 558 frames of episode 25 (wrist). It
oscillates wildly in places — e.g. frames 312 through 357 alternate between
a real-ish position and a fixed point `(469, 43)` with jumps of 400-540px
between consecutive frames. `find_ball_mask` has no memory: each frame is
scored independently, so whichever blob wins can flip frame to frame with no
penalty for teleporting across the image.

**Fix: `PositionTracker` in `make_video.py`.** Rejects a detection that
lands more than 18% of the frame diagonal from the last accepted one,
zeroing the mask for that frame instead; a detection near the last accepted
position is trusted; if nothing is accepted for 10 straight frames, it
reacquires from whatever comes next rather than locking up permanently. This
is a caller-side policy for the same reason the post-drop cutoff is —
`find_ball_mask` has no cross-frame memory to reject a jump with. Verified:
of 395 raw non-empty detections across episode 25, 55 get rejected as
implausible jumps (mostly the `(469,43)` oscillation); the video's mask panel
noticeably stops flickering there.

**What it does NOT fix, and why:** the frame-306 patch you flagged is stable
across at least frames 295-306+ (checked directly — same ~10% coverage,
same jagged shape, same location, twelve-plus frames running). It never
"jumps," so distance-based rejection has nothing to catch. I guessed at the
time that this was the arm/gripper's own cast shadow — **that guess was
wrong** (you caught it directly: "there is no shadow there"), and addendum 6
below has the actual cause and fix.

## Addendum 6 — found the real cause: it was never about jumps or shadows

You rejected the shadow theory and asked me to regenerate the video, which
meant actually finding the real cause instead of a second guess.

**What the pixels actually show:** dumped every raw HSV candidate blob for
frame 295 with no size cap. Three exist: a 61,033px (19.9% of frame)
blob at `(65, 238)` with circularity 0.32, a 9,081px (3.0%) blob at
`(436, 39)` with circularity 0.25, and a 958px blob at `(574, 23)`. Checking
the original frame against these coordinates: `(436, 39)` and `(574, 23)`
are exactly where the ball's visible sliver sits at the top of frame, above
the bowl. `(65, 238)` — the winner, by `circ * sqrt(area)` scoring
(score 79 vs. 24) — is bottom-left table, nowhere near the ball. So this was
never a shadow, never something that needed diff-against-background: it's
the exact same failure already named in Addendum 3/5, a large low-circularity
blob outscoring a smaller correct one, just not yet checked at *this specific
location*. The temporal tracker had it backwards, too — since the wrong
`(65,238)` blob apparently got accepted as "trusted" first in this stretch,
it likely rejected the *correct* later appearances at `(436,39)` as
implausible jumps away from what it wrongly trusted.

**The actual fix: tighten `max_area_frac`.** `_pick_best_blob`'s existing
`max_area_frac` cap (0.25, i.e. 25% of frame) was simply too loose to ever
disqualify blobs like this. Measured the *pre-shadow-strip* blob size
(ball+attached-shadow combined, before `_strip_shadow` trims it) across every
legitimate frame checked so far — 48 hand-picked frames plus this full
558-frame episode: the legitimate max is 9.7%. The frames-286-311 artifact
sustains 13.8-22% for 26 straight frames — a clearly different population,
not the tail of the same distribution. Changed `find_ball_mask`'s default
`max_area_frac` from 0.25 to **0.10** in `recolor.py` — comfortably above the
legitimate ceiling, comfortably below where the artifact lives.

Verified directly on frame 295 and your flagged frame 306
(`debug_check/verify_frame295_newcap.png`, `..._frame306_newcap.png`): the
mask now sits correctly on the ball's visible sliver at the top of frame in
both. Re-ran full validation: same 2/24 hard-empty frames per camera as
every round before (unrelated, geometric occlusion), zero large-background
masks, coverage stats essentially unchanged in aggregate (this was never
about how *much* got masked, only *what*). Full episode 25 re-scanned clean.
`sheets/*.png` and `videos/recolor_demo_ep025.mp4` regenerated with the fix.

Lesson worth stating plainly: I reached for a plausible-sounding physical
explanation (arm shadow) instead of dumping the actual candidate list first.
The second time, checking the raw numbers directly took a few minutes and
found it exactly. When a mask looks wrong, the raw per-candidate blob dump
is the fast path — should have been the first move both times, not the
second.

## Addendum 7 — replaced HSV thresholding with SAM2 video segmentation

You said the masking still wasn't good enough and to find better technology,
cost no object. Six addenda of patching `find_ball_mask` (shadow-stripping,
watershed, area caps, temporal jump rejection, post-drop cutoff) kept fixing
one instance of the same failure class without fixing the class: HSV
thresholding scores every frame independently, with no notion of "this is the
same ball as last frame" and no way to tell an orange ball from a warm-toned
wooden table except hue/brightness, which the two genuinely share. That's an
architectural ceiling, not a tuning problem.

**What changed:** installed CUDA-enabled PyTorch (this machine has an RTX 3060
Laptop GPU that was sitting behind a CPU-only torch wheel, unused) and Meta's
SAM2.1 (`base_plus` checkpoint, fits comfortably in 6GB VRAM). New scripts:
- `sam2_extract_episode.py` — decodes an episode's per-camera mp4s to JPEG
  frame directories (reads the dataset's parquet metadata directly; doesn't
  depend on the `lerobot` package, which isn't importable in this environment
  right now).
- `sam2_track_ball.py` — scans the first frames with the *old* `find_ball_mask`
  purely to get one rough seed box (the only thing the HSV code still
  contributes), hands that box to SAM2's video predictor on whichever frame
  first gives a plausible blob, then lets SAM2 propagate the mask through the
  entire episode using its own cross-frame memory attention. No manual
  clicking, no per-frame independent re-guessing.
- `make_video_sam2.py` — same 3-panel demo layout as `make_video.py`, fed by
  the precomputed SAM2 masks instead. Deliberately does NOT carry over
  `PositionTracker` or the post-drop masking cutoff from `make_video.py` --
  those were caller-side band-aids for HSV's lack of memory and lack of an
  "I don't see it" signal, and the point was to test whether SAM2 needs them.

**Result, full episode 25 (558 frames), both cameras, no temporal
post-processing of any kind:**
- Frame 295/306 — the exact frames addendum 6 spent the most effort on, where
  `find_ball_mask` locked onto a 61,033px table blob at (65,238) instead of the
  ball's real position around (436,39)/(574,23) — SAM2 centers on (468,43) at
  both frames. Correct, no shadow-guessing needed.
- **Zero frames out of 558, on either camera, exceed 15% coverage.** The
  large-background-blob failure (table reflections, lighting artifacts) that
  motivated `max_area_frac`, circularity scoring, and the S-floor tightening
  across addenda 3/4/6 didn't reappear once, without any of that logic being
  ported over.
- Grasp-phase occlusion (frame 173, gripper partly covering the ball): tracked
  correctly on both cameras with no special-casing.
- Post-drop (frame 354 onward): wrist mask stays locked on the ball's visible
  sliver through the release frame, then goes to "no ball" once it's actually
  out of frame (frame 557) -- the same "don't mask what you can't see" policy
  addendum 4 had to hand-code via the gripper channel, arrived at here as the
  model's own low-confidence signal instead. One partial miss found on
  inspection: side camera frame 557 has the ball faintly visible inside the
  bowl and SAM2 reports 0% there -- a real miss, but a fail-empty, not a
  fail-wrong-blob.
- Wrist coverage: min/median/max = 0.00/6.49/11.59%, 147/558 empty (mostly the
  genuinely-hard-to-see bowl phase). Side coverage: 0.03/0.19/0.31%, 0/558
  empty (ball is small at that distance but SAM2 never fully lost it).

**Cost of this:** ~47-53 minutes per camera per episode on this laptop 3060
(base_plus model, 1024x1024 internal resolution, forward-only propagation
since both episodes seeded at frame 0) -- slow enough that running this across
all 67 episodes is a real batch job (~60-70 GPU-hours), not something to
kick off casually. `sam2/__init__.py` warns its compiled CUDA post-processing
op isn't built (`cannot import name '_C'`) and falls back to a slower path;
building that extension would speed this up but wasn't done here.

Visual spot-check: `videos/recolor_demo_sam2_ep025.mp4` (same layout as the
HSV version, side by side comparable) and `debug_check/sam2_frame{0295,0173,
0354,0557}.png` (extracted stills at the frames discussed above).

## Files produced

- `extract_frames.py`, `analyze_hsv.py`, `sweep_fine.py`, `generate_sheets.py`,
  `make_video.py` — all scripts used above, safe to rerun (read-only w.r.t. the
  dataset).
- `frames/` — 48 extracted frames + `manifest.json`.
- `hsv_report.json` — full per-frame default-bound probe + coarse S-sweep data.
- `debug_check/` — targeted single-frame debug overlays referenced above.
- `sheets/` — the 4 contact sheets (mask overlays x2 cameras, all-colors x2
  cameras), regenerated with the watershed refinement.
- `videos/recolor_demo_ep025.mp4` — full-episode demo, both cameras, with
  watershed refinement applied.
- `sam2_extract_episode.py`, `sam2_track_ball.py`, `make_video_sam2.py`,
  `validate_sam2_ep25.py` — SAM2-based replacement pipeline (addendum 7).
- `sam2_frames/ep025/` — extracted JPEG frames + per-camera `*_sam2_masks.npz`
  (bit-packed per-frame masks) for episode 25.
- `videos/recolor_demo_sam2_ep025.mp4` — SAM2-based full-episode demo, same
  layout as the HSV version.
