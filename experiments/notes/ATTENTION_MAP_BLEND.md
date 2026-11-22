# Flow-warped attention-probability blending (`flow_attnmap`), bear → tiger, 16 native frames

Method proposed by the project owner: blend attention *probabilities* along the optical flow instead of blending latents.
If position i of frame t maps to u(i) in frame t' and position j maps to v = u(j), then the probability of (i, j) is
blended with that of (u(i), u(j)).

## Implementation (`motion_consistency.py`, hook in `backends.py`)
- **Self-attention maps** (`blend_self_maps`): for frame t and each adjacent frame t' = t±1,
  `A_t(i,j) <- A_t(i,j) + λ·mask(i)·Σ c_t' (T_t'(i,j) − A_t(i,j)) / (1 + Σ c_t')`, where `T_t'(i,j)` is the neighbour's
  own-frame probability at `(u(i), u(j))` (nearest-neighbour gather, one flow map for both axes), rescaled so each row keeps the
  mass frame t puts on key positions the flow can vouch for. Only the own-frame key block is blended; the reference/previous
  context blocks are left as they are. Rows keep their total own-block mass, so no renormalisation is needed.
- **Cross-attention maps** (`blend_cross_maps`): the same with the key axis replaced by the text tokens,
  `A_t(i,k) <- blend with A_t'(u(i), k)`. Rows stay normalised.
- **Gating:** an entry is blended only if the flow is valid (inside the frame, forward/backward cycle error below
  `motion_flow_threshold`) for the endpoints involved, weighted by the warped donor mask and restricted to the receiver's foreground
  mask. Elsewhere the original probability is kept.
- **Placement:** explicit probabilities are computed for the conditional (CFG) frames only, after the existing source-map
  replay (FateZero-style fusion), then blended, then multiplied by V. Unconditional frames use the normal attention. The method is
  applied in the edit pass at layers with at most 1024 tokens (32×32 and smaller); the 64×64 layers are untouched.
- Options: `motion_method='flow_attnmap'`, `motion_attnmap` in {cross, self, both}, `motion_strength` = λ,
  `motion_attnmap_max_tokens` (default 1024). Tests: `test_motion_consistency.py` (row-mass preservation, identity cases,
  warp-consistent maps unchanged, reduction to ordinary attention without flow support). 48 tests pass in the pinned runtime.

## Setup
Same clip (DAVIS bear frames 40–79, 16 distinct native frames), prompts, masks, seed 0 and 20 steps as the earlier bear studies. This was a
new Kaggle session, so the baseline and reference methods were rerun for a fair comparison. The baseline flicker (42.08) and the
reference reductions (clean 53.9%, confident 34.8%, tokenflow 19.9%) reproduce the earlier session's numbers exactly.

New foreground measures (both exploratory proxies, calibrated on the source bear and the baseline tiger):
- `bear_pixel_percent`: share of foreground pixels within Lab distance 10 of the source bear's colour palette (12 k-means colours).
  Source bear 98.4%, baseline tiger 40.8% (dark stripes and shadows overlap the bear palette, so read it relatively).
- `stripe_contrast`: band-pass (σ2 − σ6) luminance energy in the foreground. Source bear 2.98, baseline tiger 8.09.

## Results (2026-11-21, one clip, one seed)
Flicker reduction is foreground warp error on the native 16 frames against the baseline.

| Run | Flicker | Reduction | Bear-coloured px | Stripe contrast (% of baseline) | CLIP target | Edge detail |
|---|---|---|---|---|---|---|
| clean .35 | 19.41 | 53.9% | 49.4% | 56.2% | 24.08 | 76.1% |
| confident .35 | 27.45 | 34.8% | 43.8% | 69.3% | 23.52 | 81.6% |
| tokenflow k4 | 33.70 | 19.9% | 42.7% | 92.4% | 24.19 | 93.3% |
| attn both 1.0 | 37.82 | 10.1% | 40.8% | 99.8% | 24.12 | 100.4% |
| attn self 1.0 | 38.33 | 8.9% | 40.9% | 99.8% | 24.14 | 100.3% |
| attn both .6 | 38.86 | 7.7% | 40.4% | 100.6% | 24.20 | 100.6% |
| attn self .6 | 39.45 | 6.3% | 40.4% | 101.0% | 24.13 | 100.6% |
| attn self .35 | 40.82 | 3.0% | 40.5% | 100.4% | 24.12 | 100.1% |
| attn cross 1.0 | 41.44 | 1.5% | 39.6% | 101.3% | 24.05 | 101.3% |
| attn cross .5 | 41.69 | 0.9% | 40.0% | 100.9% | 24.05 | 100.8% |
| baseline | 42.08 | 0.0% | 40.8% | 100.0% | 24.02 | 100.0% |

Full columns (common-eight-timestamp flicker, directional CLIP, background PSNR) are in `attnmap_summary.csv`.

## Reading it
1. **Attention-map blending is safe but weak here.** Flicker falls by at most 10.1% (both maps, λ = 1), self maps alone 8.9% and
   cross maps alone 1.5%. Tiger-ness is unchanged: bear-coloured pixels stay at 40-41%, stripe contrast at 100%, CLIP target
   at or slightly above the baseline, and the frames look like the baseline's crisp tiger. Reduction grows with λ and the
   self maps carry almost all of it. Cross maps contribute little; I did not test why (the source-map replay already constrains them in the early steps, which may matter).
2. **The new measures back your observation about the latent corrections.** `clean` .35 has 49.4% bear-coloured pixels
   (baseline 40.8%) and only 56% of the baseline's stripe contrast; `confident` .35 has 43.8% and 69%. The frames show the same smeared
   orange fur. So the large flicker reductions of the latent methods come with a less converted tiger. This corrects the earlier
   edge-detail reading: those proxies rewarded leftover fur. The TokenFlow-style run keeps 92% stripe contrast and 42.7% bear pixels,
   much closer to the baseline.
3. **Where attention-map blending sits:** it reduces flicker the least of the methods tried, but costs nothing in conversion. It is
   a safe add-on candidate, not a fix on its own.
4. **Why it is weak is not tested.** Possible causes: only the 32×32 and smaller layers are blended (the 64×64 layers carry fine
   texture); only the conditional branch is blended; the output still comes from each frame's own values, and the maps are gathered with nearest-neighbour
   rounding at low resolution; flow is estimated on the source, not the tiger. None of these has been isolated.

## Not yet measured
The earlier strength sweeps (clean/confident at .15-.5, end-skipped schedules) were not rerun with the new bear-pixel and stripe measures,
so "lower strength stays more bear-like" is unverified here. Only the .35 points were rerun.

## Files
`attnmap_comparison.mp4` (grid: source, baseline, clean, confident, tokenflow and the seven attention-map runs, 16 native frames),
`attnmap_comparison_slow_loop.mp4`, `attnmap_frames_grid.png` (frames 0/5/10/15 of every run), `attnmap_tradeoff.png`,
`attnmap_summary.csv`, `attnmap_report.html`. In `kaggle_session_out/` and `experiments/attnmap_bear/results/`; scripts in `experiments/attnmap_bear/`.
