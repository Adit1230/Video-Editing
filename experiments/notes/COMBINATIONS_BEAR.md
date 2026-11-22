# Combinations of latent correction, attention-map blending and TokenFlow-style propagation (bear → tiger, 16 frames)

Same clip, prompts, masks, seed 0 and 20 steps as the earlier bear studies. The three mechanisms are now switchable independently:
a latent method (`motion_method`: flow_clean, flow_confident, ...), flow-warped attention-map blending (`attnmap_kind`, `attnmap_strength`,
`attnmap_start/end`) and TokenFlow-style propagation (`tokenflow_strength`, `motion_key_interval`, `tokenflow_start/end`). The legacy method names
`flow_attnmap` and `tokenflow` still work. The unmodified original-repo run (commit 9cdf147, sha256 verified) is a reference in every
comparison and is the second tile of every video. Reference runs (baseline, clean, confident, tokenflow k4, attention both 1.0) come from the previous experiment in the same session.
Shared setting: the flow validity threshold is the latent method's own `motion_flow_threshold`, so attention maps in a combination use that threshold
(1.5 for clean, 0.5 for confident), not the 1.0 used for attention-only runs.

## A bug found and fixed during this experiment
The first batch of the five TokenFlow combinations read the TokenFlow strength from `motion_strength` instead of `tokenflow_strength`, so TokenFlow ran at the latent
strength (and not at all in `tokenflow_attn`, where it is 0). I found it because `tokenflow_attn` was nearly pixel-identical to attention-only (mean abs
difference 0.38 vs 8.05 from TokenFlow-only). Those five runs were discarded (kept on the machine under `combo_invalid_tokenflow_strength_bug`) and rerun
after the fix. The unit tests that should have caught it were vacuous (values linear in the frame index, strength 1.0 in the fixture). They now use quadratic
values, a latent strength of 0 and a zero-strength control, and fail on the old code. All numbers below are from the corrected runs. The other five
combinations and the original-repo run do not use TokenFlow and were not affected. 50 tests pass in the pinned runtime.

## Results (2026-11-21, one clip, one seed)
Flicker reduction = foreground warp error on the native 16 frames against the baseline. Bear-coloured pixels (lower = less bear; the baseline tiger
sits at 40.8% and the source bear at 98.4%) and stripe contrast (% of baseline, higher = more tiger) are the exploratory residue measures.

| Run | Latent | Attn maps | TokenFlow | Flicker reduction | Bear px | Stripe contrast | CLIP target | Edge detail |
|---|---|---|---|---|---|---|---|---|
| tokenflow + clean .25 + attn | clean .25 | both 1.0 | 1.0 | 56.1% | 58.1% | 50.2% | 23.58 | 69.1% |
| tokenflow + confident .5 | confident .5 | | 1.0 | 55.7% | 57.6% | 45.4% | 23.69 | 71.5% |
| tokenflow + clean .25 | clean .25 | | 1.0 | 55.0% | 55.3% | 52.9% | 23.58 | 69.2% |
| clean .35 + attn | clean .35 | both 1.0 | | 54.0% | 52.1% | 54.8% | 24.08 | 76.5% |
| clean .35 (reference) | clean .35 | | | 53.9% | 49.4% | 56.2% | 24.08 | 76.1% |
| tokenflow + clean .35, steps ≤ 80% | clean .35 | | 1.0 | 52.4% | 58.2% | 54.7% | 23.70 | 77.6% |
| clean .25 + attn | clean .25 | both 1.0 | | 50.2% | 47.2% | 60.0% | 23.75 | 72.1% |
| confident .5 + attn | confident .5 | both 1.0 | | 46.6% | 47.2% | 56.6% | 23.86 | 78.5% |
| clean .35, steps ≤ 80% + attn | clean .35 | both 1.0 | | 43.5% | 49.5% | 65.6% | 23.76 | 81.9% |
| confident .35 (reference) | confident .35 | | | 34.8% | 43.8% | 69.3% | 23.52 | 81.6% |
| tokenflow + attn | | both 1.0 | 1.0 | 24.0% | 45.7% | 85.8% | 24.17 | 90.2% |
| tokenflow k4 (reference) | | | 1.0 | 19.9% | 42.7% | 92.4% | 24.19 | 93.3% |
| attn both 1.0 (reference) | | both 1.0 | | 10.1% | 40.8% | 99.8% | 24.12 | 100.4% |
| original repo (reference) | | | | 9.7% | 39.1% | 101.3% | 23.77 | 98.5% |
| baseline | | | | 0.0% | 40.8% | 100.0% | 24.02 | 100.0% |

## Reading it
1. **Every combination that includes a latent correction ends up more bear-like than the baseline** (bear-coloured pixels 47-58% against 40.8%, stripe contrast
   45-66% of the baseline), and the frames show the same smeared orange fur with brown remnants at the head and legs. Flicker reduction and residue
   rise together across these runs. None escapes the trade-off.
2. **Attention maps add little on top of a latent correction.** The direct pairs: `clean .35` vs `clean .35 + attn` give 53.9% vs 54.0% flicker reduction with bear
   pixels 49.4% vs 52.1% (no gain); `tokenflow + clean .25` vs `+ attn` gives 55.0% vs 56.1% with bear pixels 55.3% vs 58.1%. The extra flicker reduction is about 0 to 1 point and the
   residue cost 2-3 points. One seed, so these small differences are within what I would expect from noise.
3. **TokenFlow-style plus a latent correction** reaches the highest flicker reductions (52-56%) but with the most residue (bear pixels 55-58%, stripe contrast 45-55%).
   It buys roughly 5 points of flicker reduction over `clean .25` alone in the earlier session's number (49.4%, not rerun here, so treat as indicative) at a clear cost in tiger-ness.
4. **TokenFlow-style plus attention maps is the only combination that keeps the tiger**: 24.0% flicker reduction (TokenFlow alone 19.9%, attention alone 10.1%) with 85.8% stripe
   contrast, 45.7% bear pixels and CLIP target 24.17. Against TokenFlow alone it gains 4.1 points of flicker reduction for 6.6 points of stripe contrast. This lies roughly on
   the line between TokenFlow-only and `confident .35` (reduction 34.8%, stripe 69.3%), so it is not clearly better than an intermediate setting of the existing methods.
5. **The original repo** (9.7% reduction, tiger fully intact) matches attention-map blending alone in flicker (10.1%), so attention-map blending alone gives about the same
   flicker reduction as the original repo here. I did not test whether the two work through the same mechanism.

## Caveats
One clip, one seed, flow-based proxies. The bear-pixel measure has a floor near 41% even for a real tiger. Controls for a few combinations (`clean .25` alone, `confident .5` alone, `clean .35, steps ≤ 80%` alone)
were not rerun in this session; their earlier-session values are only indicative. Inspect `combo_comparison_slow_loop.mp4` for temporal artefacts.

## Files
`combo_comparison.mp4` (4×4 grid: source, **repo_head**, baseline, clean, confident, tokenflow k4, attn both 1.0 and the nine combinations), `combo_comparison_slow_loop.mp4`,
`combo_frames_grid.png` (frames 0/5/10/15 of every run), `combo_tradeoff.png`, `combo_summary.csv`, `combo_report.html`, in `kaggle_session_out/` and
`experiments/combo_bear/results/`; scripts in `experiments/combo_bear/`.
