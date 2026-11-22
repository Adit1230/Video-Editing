# Stable Diffusion 2.1 backend (and a CogVideoX baseline) on the bear → tiger clip

Same clip, prompts, masks, seed 0 and 20 steps as the SD1.4 studies; backend `sd21` (`sd2-community/stable-diffusion-2-1-base`), 16 native frames, 512 px.
The run list was the SD1.4 best performers plus diverse mechanisms. The original repo (commit 9cdf147) is a reference and the second video tile. None of the new
methods had been run on SD2.1 before; they ran without code changes. 50 tests pass in the pinned runtime.

## Results (2026-11-22, one clip, one seed)
Flicker reduction = foreground warp error on the same 16 frames against the SD2.1 baseline (37.41). Bear-coloured pixels and stripe contrast are the exploratory
residue measures, recalibrated on this backend's baseline tiger (36.3% and 7.07; the source bear is 98.4% and 2.98).

| Run | Flicker reduction | Bear-coloured pixels | Stripe contrast | CLIP target | Edge detail |
|---|---|---|---|---|---|
| clean .35 | 55.4% | 51.9% | 58.0% | 23.89 | 70.2% |
| flow_latent .25 | 49.9% | 42.4% | 58.9% | 23.44 | 67.3% |
| TokenFlow + attention maps | 47.6% | 77.0% | 58.9% | 23.14 | 76.7% |
| clean .35 first 80% + attention | 43.0% | 52.4% | 71.6% | 24.08 | 73.0% |
| confident .35 | 40.8% | 41.1% | 64.4% | 23.64 | 78.8% |
| keyframe .35 | 40.0% | 43.6% | 69.0% | 23.73 | 75.9% |
| TokenFlow k4 | 33.2% | 58.1% | 76.4% | 24.00 | 89.7% |
| Gaussian narrow (.15, .65, 1) | 29.1% | 39.6% | 79.1% | 23.60 | 83.8% |
| TokenFlow k8, strength .6 | 25.9% | 40.1% | 88.2% | 23.44 | 92.5% |
| single_mid | 24.0% | 36.4% | 82.0% | 23.45 | 89.9% |
| attention maps 1.0 | 15.0% | 37.0% | 95.1% | 23.86 | 98.7% |
| context self+ref+prev+next | 6.6% | 39.1% | 90.3% | 23.81 | 96.1% |
| original repo | 2.4% | 36.7% | 105.5% | 24.23 | 101.6% |
| baseline (self+ref+prev) | 0% | 36.3% | 100% | 23.93 | 100% |
| context self+ref | −11.3% | 38.0% | 111.2% | 24.32 | 101.4% |

## Reading it
1. **SD2.1 converts the bear to a tiger with the SD1.4 settings** (baseline CLIP target 23.93), so the setup is usable without retuning.
2. **The ordering of the plain methods carries over:** latent corrections cut the most flicker (clean .35 55.4%, against 53.9% on SD1.4), at the cost of residue.
3. **The best SD1.4 combination does not transfer.** TokenFlow + attention maps reached 24.0% with 45.7% bear pixels on SD1.4 but here reaches 47.6% with 77.0% bear pixels and 58.9% stripe contrast; the frames show a washed-out, low-contrast tiger. TokenFlow k4 alone also leaves more residue (58.1% bear pixels, against 42.7% on SD1.4).
4. **Mild methods look relatively better on SD2.1.** Gaussian narrow (29.1%, 39.6%, 79.1%), single_mid (24.0%, 36.4%, 82.0%) and TokenFlow k8 strength .6 (25.9%, 40.1%, 88.2%) cut a quarter or more of the flicker with little added residue. Attention-map blending reaches 15.0% (10.1% on SD1.4) with 95.1% stripe contrast. confident and keyframe give about 40% with moderate residue.
5. **The attention context matters.** Reference-only context (`self_reference`) is 11.3% worse than the baseline and the original repo is 2.4% better; self + reference + previous + next gives 6.6%.

## CogVideoX baseline (reported separately, not comparable)
CogVideoX-2B started from the repo's shipped `configs/improved_cogvideox_2b.json`, which was kept for 17 frames (4k+1), 320 px, 25 steps, 3 inversion iterations, fusion at blocks 0, 10 and 20 with automatic row budget (2000 rows), mask dilation 4, mask feather 3 and `mask_latent_blend` on. I then changed the task fields (bear prompts, video, `edit_words`, `clip_seconds` 1.67, `frame_stride` 1) and four settings to match the SD runs: `mask_backend` from `attention` (the shipped default) to `grounded_sam2` with prompt `bear`, `self_replace` 0.7 to 0.4, `cross_replace` 0.5 to 0.3 and `blend_dilate` 1 to 2. So it is the repo's backend with the shipped config adapted to this task, not the shipped settings unchanged. Masking is identical to the SD2.1 runs (see the table of settings below).
It ran in 269 s on one T4 and produced a tiger, with 120 self and 84 cross fusions recorded. Its flicker (26.72), CLIP target (26.17) and edge detail are not comparable to the SD2.1 rows:
different resolution, 17 frames at different timestamps, and a different video decoder. What can be said: the tiger keeps the scene layout (wall, log, rocks) and the bear's pose, but the whole frame is redrawn in a smoother,
lower-detail style (background PSNR 19.72 dB against about 24.3 for the SD2.1 runs), and the tiger inherits the bear's bulky shape. See `cogvideox_source_edit_mask_vs_sd21.png`
(columns: source, CogVideoX edit, mask, SD2.1 baseline). The temporal methods in this document do not apply to this backend. This is one run with default settings, not a tuned baseline.

**Masking and fusion settings, CogVideoX run vs SD2.1 runs.** Identical: `mask_backend` grounded_sam2, `mask_prompt` bear, `mask_instance` all, `mask_dilation` 4, `mask_feather` 3, `mask_track_stride` 1, `mask_threshold` 0.3, `mask_latent_blend` on with `blend_fraction` 1.0, `blend_dilate` 2, `blend_feather` 1, `mask_composite` off, `self_replace` 0.4, `cross_replace` 0.3. Different: resolution 320 against 512, steps 25 against 20, inversion iterations 3 against 2, 17 against 16 frames, and the fusion scope (3 joint-attention blocks with a 2000-row budget against every attention layer of at most 1024 tokens). Outside the mask, the mean absolute pixel change from the source was 19.4 for CogVideoX against 10.5 for the SD2.1 baseline (0–255 scale), measured at each run's own resolution. I did not test whether the VAE round trip alone explains that.

## Is the CogVideoX masking correct? (diagnostic, 2026-11-22)
Yes. The background changes because the CogVideoX source reconstruction is poor, not because the mask fails. Both backends were rerun with `reconstruct=True` (the engine now also saves
`reconstruction_frames/`), and `mask_diag.py` rebuilt the latent-grid blend weight exactly as the engine does. Outside the mask the engine resets the edit latent to the source trajectory at every step, so the edited
background should equal the decoded source reconstruction. Mean absolute difference (0–255 scale) and PSNR outside the latent mask:

| Pair (outside the mask) | CogVideoX, 320 px, 17 frames | SD2.1, 512 px, 16 frames |
|---|---|---|
| edit vs reconstruction (tests the masking) | 0.4 / 49.3 dB | 3.2 / 33.9 dB |
| reconstruction vs source (VAE + inversion error) | 16.1 / 20.7 dB | 9.1 / 24.8 dB |
| VAE round trip vs source (VAE alone) | 6.6 / 27.5 dB | 8.8 / 25.0 dB |
| reconstruction vs VAE round trip (inversion error alone) | 15.1 / 21.4 dB | 2.4 / 37.5 dB |

- **Masking:** on CogVideoX the edit differs from the reconstruction by 0.4 outside the mask, so the blend is applied correctly, including the temporal pooling. The latent mask covers 40.1% of pixels (pixel mask 23.4%), against 31.1% (22.0%) on SD2.1, because of the 4-frame max-pooling and the same 2-cell dilation on a coarser grid.
- **Cause of the changed background:** CogVideoX's reconstruction of the source (inversion at 25 steps, 3 iterations, guidance 1) is itself far from the source (16.1 against 9.1 on SD2.1). The video VAE alone accounts for only 6.6 of that. On SD2.1 the reconstruction is almost the VAE round trip (2.4 apart), so its inversion is accurate.
- **Why the whole clip looks edited:** the edit keeps the background identical to this poor reconstruction, which is smoother, recoloured and partly redrawn (rocks and wall), so the frame as a whole looks regenerated.
- **Options not yet tried:** `mask_composite=True` (paste the edited object onto the original frames in pixel space, at the cost of a possible seam), a higher resolution closer to the model's native 480×720, and more inversion steps or iterations to improve the reconstruction.
Files: `mask_diag.json`, `mask_diag_cog.png`, `mask_diag_sd.png` (source, latent mask, edit, then amplified differences).

## Caveats
One clip, one seed, proxy metrics. The residue measures were recalibrated on this backend's baseline but remain uncalibrated beyond the source bear and that baseline. The SD2.1 numbers use hyperparameters chosen on SD1.4 and were not retuned.

## Files
`sd21_comparison.mp4` (4×4 grid; **original repo is tile 2**; the CogVideoX tile is last), `sd21_comparison_slow_loop.mp4`, `sd21_frames_grid.png`, `sd21_tradeoff.png`, `sd21_summary.csv`, `sd21_report.html`,
in `kaggle_session_out/` and `experiments/sd21_bear/results/`; scripts in `experiments/sd21_bear/`.
