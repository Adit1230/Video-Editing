# Strength sweeps, soft confidence and TokenFlow-style propagation (bear → tiger, 16 native frames)

Follow-up to `DENSE_SAMPLING_BEAR.md`. Same clip (DAVIS bear frames 40–79, 16 distinct native frames), prompts, mask,
seed 0, 20 steps, `self_reference_previous` baseline. Only the temporal method changes, so every 16-frame run is directly
comparable on the identical source frames. The 0.35-strength `clean`, `confident`, `flow_latent` runs and the baseline and
original-repo runs are reused from the dense study (identical settings). 18 new GPU runs, all succeeded. 44 regression
tests pass (40 earlier + 4 new for the new methods).

## What was added
- **Sweeps (item 1):** strengths for `flow_clean` (.15/.25/.35/.5), `flow_confident` (.35/.5/.7/1.0) and `flow_latent`
  (.15/.25/.35), plus schedules that leave the last denoising steps uncorrected (`motion_end` .8 and .6).
- **`flow_soft` (item 2):** like `flow_clean`, but each donor's per-pixel weight is a product of smooth terms instead of hard
  accept/reject tests: exp(-(e/τ)²) for forward-backward flow cycle error, source appearance error and residual
  disagreement, times soft (not thresholded) masks. τ values (flow 1.0, appearance 0.12, residual 1.0) are untuned defaults.
  Code: `MotionConsistency.soft_conf`, `soft_valid`.
- **`tokenflow` (item 4):** simplified TokenFlow (Geyer et al., 2023). Key frames (every `motion_key_interval`-th frame plus the
  last) keep the ordinary attention output. Every other frame replaces its self-attention output, at every self-attention
  layer and resolution, with the two surrounding key frames' outputs gathered through nearest-neighbour fields computed on
  SOURCE tokens of the same layer and step, weighted by temporal distance. Code: `MotionConsistency.tokenflow`. Differences
  from the paper: key frames use this pipeline's own context attention instead of joint extended attention, and the source
  tokens are the query projections (the existing stream hook), not the pre-attention hidden states.

## Results (2026-11-21, one clip, one seed)
Flicker = foreground warp error on the native 16 frames (lower is better); reduction is against `baseline`. Edge detail and
foreground change are shown as % of the baseline; both are proxies. Sorted by flicker reduction.

| Run | Method | Strength | Flicker | Reduction | Edge detail | Fg change | CLIP target | CLIP dir. |
|---|---|---|---|---|---|---|---|---|
| soft_s100 | flow_soft | 1.0 | 13.85 | 67.1% | 69.3% | 82.2% | 19.84 | 0.258 |
| clean_s50 | flow_clean | .5 | 15.49 | 63.2% | 73.4% | 80.3% | 23.09 | 0.376 |
| soft_s60 | flow_soft | .6 | 18.54 | 55.9% | 75.4% | 80.0% | 24.09 | 0.418 |
| confident_s100 | flow_confident | 1.0 | 19.37 | 54.0% | 80.4% | 82.0% | 24.33 | 0.408 |
| clean (ref) | flow_clean | .35 | 19.41 | 53.9% | 76.1% | 81.9% | 24.08 | 0.421 |
| flow_latent (ref) | flow_latent | .35 | 20.15 | 52.1% | 64.8% | 80.2% | 23.68 | 0.423 |
| clean_s25 | flow_clean | .25 | 21.30 | 49.4% | 72.2% | 81.2% | 23.56 | 0.420 |
| soft_s35 | flow_soft | .35 | 21.85 | 48.1% | 74.7% | 82.7% | 23.50 | 0.416 |
| confident_s70 | flow_confident | .7 | 21.97 | 47.8% | 80.8% | 81.9% | 24.10 | 0.411 |
| flow_latent_s25 | flow_latent | .25 | 22.68 | 46.1% | 69.1% | 83.1% | 23.59 | 0.425 |
| soft_s60_end80 | flow_soft, steps ≤ 80% | .6 | 23.54 | 44.1% | 83.2% | 86.0% | 23.44 | 0.421 |
| clean_end80 | flow_clean, steps ≤ 80% | .35 | 23.70 | 43.7% | 81.7% | 86.4% | 23.77 | 0.429 |
| confident_s50 | flow_confident | .5 | 23.92 | 43.2% | 80.0% | 84.6% | 23.60 | 0.415 |
| clean_s15 | flow_clean | .15 | 24.41 | 42.0% | 74.4% | 85.4% | 23.72 | 0.425 |
| flow_latent_s15 | flow_latent | .15 | 27.07 | 35.7% | 77.2% | 87.2% | 23.70 | 0.425 |
| confident (ref) | flow_confident | .35 | 27.45 | 34.8% | 81.6% | 86.6% | 23.52 | 0.417 |
| clean_end60 | flow_clean, steps ≤ 60% | .35 | 28.26 | 32.8% | 84.4% | 92.0% | 23.53 | 0.427 |
| tokenflow_k8 | tokenflow, keys every 8 | 1.0 | 33.48 | 20.5% | 94.1% | 93.4% | 23.97 | 0.427 |
| tokenflow_k4 | tokenflow, keys every 4 | 1.0 | 33.70 | 19.9% | 93.3% | 94.0% | 24.19 | 0.426 |
| tokenflow_k4_s60 | tokenflow | .6 | 35.81 | 14.9% | 96.0% | 97.3% | 24.26 | 0.423 |
| tokenflow_k4_e50 | tokenflow, steps ≤ 50% | 1.0 | 37.71 | 10.4% | 95.8% | 98.1% | 24.02 | 0.422 |
| repo_head (ref) | original repo | – | 38.00 | 9.7% | 98.5% | 99.4% | 23.77 | 0.424 |
| baseline | none | – | 42.08 | 0.0% | 100% | 100% | 24.02 | 0.420 |

Full columns (including common-eight-timestamp flicker and background PSNR) are in `improve_summary.csv`.
Chart: `improve_tradeoff.png`. Videos: `improve_comparison.mp4`, `improve_comparison_slow_loop.mp4`.

## Reading it
1. **Strength sweeps:** flicker falls steadily with strength but the edit weakens with it. `clean` at .5 and `flow_soft`
   at 1.0 reach 63-67% but are visibly degraded: stripes dissolve into fur, and CLIP target/direction fall (soft_s100:
   19.84 / 0.258, a partly failed edit). Treat those two flicker numbers as invalid for comparison. `confident` keeps edge
   detail near 80% at every strength, but its upper strengths (.7, 1.0) show smear in the contact sheet. The edge proxy does
   not capture this.
2. **Skipping the last steps** is the clearest gain: `clean_end80` (43.7% reduction, 81.7% edge, 86.4% fg change) beats lowering
   strength to reach a similar reduction (`clean_s15`: 42.0%, 74.4%, 85.4%; `clean_s25`: 49.4%, 72.2%, 81.2%). `clean_end60`
   keeps 92% of the foreground change for a 32.8% reduction.
3. **Soft confidence gives no clear win over `clean`.** At matched reduction the numbers are within a few points (soft_s60 55.9%
   / 75.4% vs clean .35 53.9% / 76.1%; soft_s60_end80 vs clean_end80 44.1% / 83.2% vs 43.7% / 81.7%), and soft's ghosting
   around the head and tail still shows. The untuned τ values may matter; I did not sweep them.
4. **TokenFlow-style** reduces flicker less (10-21%) but is the only family that keeps edge detail at 93-96% and foreground change at
   93-98%, with sharp stripes (visible in the contact sheet) and the best CLIP target scores (23.97-24.26 vs baseline 24.02).
   Key interval 8 was as good as 4 here. Weaker or shorter propagation (strength .6, steps ≤ 50%) trades flicker reduction for
   fidelity roughly linearly. It beats the original repo (9.7%) on flicker while matching its detail.
5. **Where they sit:** none dominates. TokenFlow-style sits at "mild reduction, almost no cost"; `clean`/`confident` with a skipped
   tail sit at "moderate reduction, ~15% less edit"; high-strength corrections buy more flicker reduction by weakening or
   smearing the edit. A natural next step is combining TokenFlow-style propagation with a `clean_end80`-type correction.

## Correction after visual review (user observation: lower-strength runs stay more bear-like)
Looking at frames 0, 5, 10 and 15 of the weaker corrections (`clean_s15`, `flow_latent_s15`, `clean_end60`, `confident` .35) shows
residual brown fur fuzz around the head, legs and tail and thinner, duller stripes than the baseline or the TokenFlow-style runs.
This changes how the table above should be read:
- **"Edge detail" and "foreground change kept" reward leftover bear fur**, since fur texture also has edges and a partly
  converted body still differs from the source. Points 2 and 3 above (skipping steps beats lowering strength; `clean_end80`/`clean_end60`
  keep 82-84% detail and 86-92% of the change) are therefore NOT established. Those runs may simply be less converted.
- A coarse CLIP bear-vs-tiger check (ViT-B/32 on whole frames) scored every run, baseline included, as tiger with probability ~1.0,
  so it cannot separate partial residue. The continuous CLIP target score is lower for several low-strength runs (clean_s15 23.72,
  clean_s25 23.56, flow_latent_s15 23.70, confident .35 23.52, clean_end60 23.53, against baseline 24.02), but not monotonically with
  strength, and `clean` .35 shows as much residue as `clean_s15` in the frames. The hypothesis is plausible but not confirmed.
- The TokenFlow-style runs look cleanly tiger with crisp stripes, so point 4 stands, with the caveat of weaker flicker reduction.
- A usable measure needs a foreground-masked texture and colour statistic (for example fraction of foreground pixels in the bear's
  brown range, stripe contrast, or distance to the baseline's tiger texture), computed with the saved masks. Not done yet.

## Caveats
One clip, one seed, flow-based proxies (flicker error from Farneback flow, edge detail from Laplacian). Edge detail is not a
ghosting score. The contact sheet shows only the last frame; inspect `improve_comparison_slow_loop.mp4` for temporal
artefacts before trusting any ranking. Methods were not tuned beyond the values listed.

## Files
`experiments/improve_bear/` (worker, evaluation script, results copy). Same files under `kaggle_session_out/improve_*`
(plus `improve_report.html` with embedded video and table). Code: `motion_consistency.py`, `options.py`, `run_extended.py`,
`backends.py`, tests in `test_motion_consistency.py`.
