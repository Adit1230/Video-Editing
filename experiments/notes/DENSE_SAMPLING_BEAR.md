# Denser native sampling on the bear → tiger clip (same protocol as the flower run)

Question: does giving the editor 16 distinct native frames instead of 8, over the same time span, change flicker,
and do the motion-consistency methods still help? This repeats `DENSE_SAMPLING.md` (flower) on bear → tiger.

## Source clip
The FateZero release has only 8 bear frames, so the dense clip is rebuilt from the original DAVIS `bear` sequence
(DAVIS-2017 trainval 480p, 82 frames, nominal 24 fps).
- Template matching shows FateZero's 8 released frames are DAVIS bear frames 40, 45, ..., 75 (stride 5), cropped to the
  480×480 window at x=37 (match scores ≈ 0.004). The rebuilt crop agrees with the released frames to ~3/255 mean abs diff
  (resize/JPEG differences only).
- `builder: experiments/dense_bear/build_bear_clip.py` writes DAVIS frames 40–79 (40 native frames, same crop, near-lossless)
  as a 24 fps clip. `clip_seconds=1.67` covers all 40 frames.
- 8 frames = native indices 0,5,...,35 = exactly FateZero's frames. 16 frames = floor(i·2.5) = 0,2,5,7,...,35,37, so the
  even-indexed 16-frame samples are the 8-frame frames. No interpolation, no repeated frames.
- The 8-frame and 16-frame outputs span the same source interval. Nominal playback fps is 4.8 and 9.6 (24 fps source).

## Settings
Identical to the flower dense run except the task: SD1.4, 512px, 20 steps, 2 inversion iterations, seed 0, Grounded-SAM 2
(`bear`), guidance 7.5, self_replace 0.4, cross_replace 0.3, blend_dilate 2 (the bear settings of the earlier bear
experiments), streaming attention, `self_reference_previous`. Methods and strengths as in `dense_worker.py`.
`repo_head` is the unmodified commit 9cdf147 (sha256 verified, `legacy_reference` context).
Unlike the flower run, `baseline__08` was generated fresh (not reused). 11 GPU runs, all succeeded; 40 regression tests passed.
The 16-frame source indices are identical across all nine 16-frame runs; common-timestamp checks passed.

## Results (2026-11-20, one clip, one seed)
Foreground warp error is lower-is-better. "common8" evaluates each output at the same eight timestamps.
Reduction is against `baseline__16` on common8. Edge detail is relative to `baseline__16`.

| Run | Native fg error | Common-8 fg error | Reduction | Edge detail | Foreground change | CLIP dir. |
|---|---|---|---|---|---|---|
| repo_head__08 | 43.92 | 43.92 | 4.8% | 109.1% | 59.6 | 0.436 |
| baseline__08 | 44.81 | 44.81 | 2.9% | 99.5% | 60.3 | 0.428 |
| repo_head__16 | 38.00 | 39.57 | 14.3% | 99.1% | 59.9 | 0.424 |
| baseline__16 | 42.08 | 46.15 | 0.0% | 100.0% | 59.8 | 0.420 |
| flow_latent__16 | 20.15 | 24.31 | 47.3% | 65.3% | 48.3 | 0.426 |
| keyframe__16 | 27.25 | 29.71 | 35.6% | 76.6% | 52.3 | 0.427 |
| clean__16 | 19.41 | 22.46 | 51.3% | 77.5% | 49.3 | 0.419 |
| confident__16 | 27.45 | 31.59 | 31.6% | 82.0% | 52.1 | 0.421 |
| single_mid__16 | 32.80 | 37.22 | 19.4% | 87.6% | 55.2 | 0.424 |
| clean_early8__16 | 33.96 | 38.23 | 17.2% | 92.2% | 57.6 | 0.430 |
| confident_early12__16 | 35.19 | 40.12 | 13.1% | 93.4% | 57.2 | 0.427 |

## Reading it
- **Density alone:** at common timestamps the original repo goes 43.92 → 39.57 (about 9.9% lower) with 16 frames, while the
  modified baseline goes 44.81 → 46.15 (about 3.0% higher). Density helps the original (reference-only) attention here but
  not the self+reference+previous baseline. On the flower clip the same comparison was 0.8% lower and 4.4% higher, so the
  direction agrees and the size differs.
- **Corrections at 16 frames:** same ordering as the 8-frame bear screen. `clean` cuts common-8 error by 51.3% (43% below the
  16-frame original repo), `flow_latent` 47.3%, `keyframe` 35.6%, `confident` 31.6%, `single_mid` 19.4%. The early-only
  schedules help much less (17.2%, 13.1%) on bear, as on flower.
- **Cost:** the large reductions come with a smaller edit. Foreground change falls from 59.8 to about 49 for `clean` and
  `flow_latent`, and the edge proxy drops to 65-78% of baseline. The contact sheet (`dense_bear_contact_sheet.png`) shows
  the last `clean__16` frame with a ghosted head and tail. Edge detail is a proxy, not a ghosting score. `confident`,
  `single_mid` and the early variants keep more detail (82-93%) for smaller gains.
- **Caveat on the metric:** bear warp errors are ~40 against ~2-3 for the flower, because of larger motion; compare
  percentages, not raw values. One clip, one seed, flow-based proxies: do not read this as a general result. Inspect
  `dense_bear_comparison.mp4` for flicker, colour drift and ghosting.

## Files
`kaggle_session_out/dense_bear_comparison.mp4` (synchronized grid; source, original repo, baseline and all methods),
`dense_bear_report.html` / `dense-bear-results.ipynb` (embedded per-run videos), `dense_bear_contact_sheet.png`,
`dense_bear_summary.csv`. Copies of the data and videos are in `experiments/dense_bear/results/`. Scripts are generated from the flower
originals by `experiments/make_dense_bear.py`.
