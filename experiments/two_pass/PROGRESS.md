# Temporal consistency work: 22 Nov 2026

**Goal:** reduce flicker and improve temporal consistency of our training-free FateZero editor (SD1.4, inversion plus attention reuse), using only an image model plus add-ons. We did not use any video diffusion model.

**Result:** the method we locked in is **v4: keyframe propagation plus a masked second pass**. It works very well on rigid or shape-preserving objects (swan: 44% less flicker). It does not help when the object changes pose or moves fast (fox head turn, walking cat).

## Folder contents

| Path | What |
|---|---|
| `code_v4/` | Full code (copy of v3 plus everything new). The new files are `propagate.py`, `second_pass.py`, `flow_traj.py`, `keyframe_control.py`, `temporal_constraint.py` and `score_v4.py`; the hooks are in `run_extended.py` and `options.py`. |
| `notebooks/kaggle_propagate/` | Kaggle notebooks for each propagation version (root = v1, then `v2` … `v9`). `v8` is the final run on three videos plus scoring. `v9` was never run. |
| `notebooks/kaggle_flatten_test/` | FLATTEN (flow-guided attention) test |
| `notebooks/kaggle_temporal_constraint/` | Temporal-change constraint notebook (never run) |
| `results/v4_scores.md` | Metric table for fox, cat and swan |
| `results/videos/` | Side-by-side comparison videos, in the order they were produced (see the list below) |

The code dataset on Kaggle is `<kaggle-user>/fatezero-video-editing-code-v4`. The notebooks start with a guard cell, so open them in the editor and use **Run All**.

## The v4 method

1. **Plain FateZero edit** as before. Its middle frame becomes the **keyframe**.
2. **Pass 1, frame-by-frame copying.** We compute RAFT optical flow on the *source* video and keep a pixel only if it passes the forward/backward cycle check. Each pixel of each frame is taken:
   - from the keyframe, when the direct flow is reliable;
   - otherwise from the already-finished neighbouring frame (its status is carried along);
   - otherwise it is moved as one piece by a smoothed motion field (σ = 24 px).

   Pixels are never averaged, so nothing gets blurred. A light SD refinement then runs with the copied latents pinned.
3. **Pass 2, masked re-render.** The pass-1 video is partly inverted using only the *target* prompt (strength 0.5). Only the "bad" region (pixels that were not copied exactly, plus a 16 px margin) is re-rendered. Everything else follows the inversion trajectory (latent blend), and there is a final pixel paste. The keyframe is never changed.

## Everything we tried today

| Idea | Outcome |
|---|---|
| Multi-anchor cross-frame attention, temporal mask smoothing, pixel compositing | Small fixes, kept |
| **FLATTEN** flow-guided attention | Worse (more smearing) |
| Mask-based motion field ("path of each pixel") | No visible change |
| Temporal-change constraint (match how neighbouring frames change to the source) | Written, never run, replaced by propagation |
| Keyframe propagation v1–v3 (decasting, smooth fallback, pinned refinement) | Promising; the tiger head top was bad |
| ControlNet-depth keyframe (SD1.5 + Depth Anything V2) | Worse |
| **v4: second pass on the pass-1 video** | **Big improvement, locked in** |
| v5: fine-tuned v4 (bear + flower) | No visible difference from v4 |
| v6: second pass replaying attention FateZero-style | Much worse |
| v7a: sample-once coordinate chaining | Worse or no change |
| v7b: second keyframe | Worse |

## Scores (score_v4.py; baseline = plain FateZero from the same run)

| Video | Baseline flicker | v4 flicker | Source floor | Reduction | Detail | bg PSNR (base → v4) |
|---|---|---|---|---|---|---|
| swan → crystal swan | 14.90 | 8.31 | 9.82 | **44.2%** | 100.7% | 27.6 → 27.0 |
| fox → wolf | 41.39 | 38.02 | 13.35 | 8.1% | 107.4% | 32.9 → 32.2 |
| cat → ginger cat | 12.47 | 12.89 | 7.69 | −3.4% | 100.3% | 37.1 → 34.2 |

- **Flicker:** the foreground temporal error. It warps each frame onto the next with Farnebäck flow on the source, counts only pixels that pass a 1 px cycle check and are inside the mask at both ends, and reports the mean RGB residual (0–255).
- **Source floor:** the same flicker measure on the source video itself.
- **Detail:** band-pass energy as a percentage of the baseline.
- CLIP text and directional scores are almost unchanged; see `v4_scores.md`.
- On the swan, v4's flicker is even below the source's own floor.

We have no score_v4 numbers for bear and flower (those v5 runs didn't keep the baseline frames). Their v5 run log reported:
- **Flower:** warp error 1.51, versus 1.73 for the source, so it is essentially flicker-free.
- **Bear:** warp error 10.2, versus 5.2 for the source, so it still flickers around the head.

## Limitations

Propagation can only move the keyframe's content along the source video's motion. It fails when:
- the object shows structure that isn't in the keyframe (the fox turning its head gave a doubled muzzle);
- the motion is fast and jointed (the cat's legs disappeared, with white patches and 2.9 dB less background PSNR).

## Proposed next steps (not done yet)

1. Fall back to the plain FateZero frame wherever copying is unreliable, instead of filling from a stretched keyframe.
2. Add a new keyframe automatically when flow coverage drops below about 60%.
3. Only copy where the object is present in both frames.

Test these on the cat video first.

## Comparison videos (`results/videos/`, in the order produced)

These labels are reconstructed from the order the files were downloaded. Videos 4–12 are certain. The labels for 1–3 and 13–15 are best guesses: check the video title or first frame.

| File | Run |
|---|---|
| `comparison.mp4`, `(1)`–`(3)` | FLATTEN or motion-path tests |
| `(4)` | Keyframe propagation, first run |
| `(5)` | Propagation with the improved mask and decast |
| `(6)` | ControlNet-depth keyframe |
| `(7)` | **v4, second pass (best)** |
| `(8)`, `(9)` | v5 fine-tune (bear; flower) |
| `(10)` | v6, attention-replay second pass |
| `(11)` | v7b, second keyframe |
| `(12)` | v7a, sample-once chaining |
| `(13)`–`(15)` | v4 on fox, cat and swan (final scoring run) |
