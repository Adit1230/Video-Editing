# CogVideoX masked bear → tiger edits: source path, rows and blocks (2026-11-22)

Five runs, one clip (17 frames, 320 px), seed 0. Common settings: 25 steps, 3 fixed-point inversion iterations, guidance 7.5 with negative prompt = source prompt,
Grounded-SAM 2 mask ("bear"), `mask_latent_blend` on (`blend_dilate` 2, `blend_feather` 1), `self_replace` 0.4, `cross_replace` 0.3. Only `source_trajectory`, `attention_max_queries` and `attention_layers` differ.
The mask covers 23.4% of pixels; on the latent grid (4-frame temporal pooling, 2-cell dilation, feather) it covers 40.1%.

| Run | Source path | Blocks | Rows | Flicker (fg warp) | vs run 1 | Outside-mask PSNR vs source | Foreground change | CLIP target / directional |
|---|---|---|---|---|---|---|---|---|
| 1. original | replay | 3 | auto (2000) | 26.72 | 0% | 20.7 dB | 63.0 | 26.17 / 0.368 |
| 2. inversion trajectory | stored inversion states | 3 | auto (2000) | 34.85 | −30.4% | 27.5 dB | 63.1 | 26.00 / 0.331 |
| 3. replay, all rows | replay | 3 | 2000 requested | 26.72 | 0% | 20.7 dB | 63.0 | 26.17 / 0.368 |
| 4. inversion, all rows | stored inversion states | 3 | 2000 requested | 34.85 | −30.4% | 27.5 dB | 63.1 | 26.00 / 0.331 |
| 5. inversion, all rows, all 30 blocks | stored inversion states | 30 | 2000 requested | **17.30** | **+35.3%** | 27.5 dB | 43.1 | 25.36 / 0.368 |

VAE-only ceiling for the outside-mask PSNR: 27.5 dB (decode of the stored clean latent). Residue measures (bear-coloured pixels / stripe contrast as % of run 1): 51.6% / 100 (run 1), 50.9% / 84 (runs 2, 4), 67.5% / 84 (run 5).

## Findings
1. **"All rows" changes nothing at this size.** Runs 3 and 4 are pixel-identical to runs 1 and 2 (maximum pixel difference 0.0). The automatic budget already stores all 2000 rows (5 latent frames × 20 × 20) and run reports show `effective_native_max_queries` 2000 for every run. It would matter at higher resolution.
2. **The inversion trajectory fixes the background.** Outside the mask the edit matches the source to the VAE ceiling (27.5 dB, against 20.7 dB for replay): the wall, rocks and log are the real ones, where the replay runs redrew them.
3. **With only 3 blocks fused, the object gets worse.** Runs 2 and 4 show grid-like lattice artifacts and haze around the tiger's body, leopard-like spots on the legs, and flicker is 30% worse than the original. Fusing true-trajectory attention in 3 of 30 blocks while the rest run free appears to give inconsistent features inside the mask. The mechanism was not isolated.
4. **All 30 blocks fix both.** Run 5 keeps the real background (27.5 dB), has a coherent tiger that follows the bear's pose and walk, and the lowest flicker (17.30, 35.3% below the original).
5. **Costs of run 5:** the edit is weaker. Foreground change falls from 63 to 43 and CLIP target from 26.17 to 25.36 (directional unchanged at 0.368); the tiger is paler, and by the bear-pixel measure more of its pixels sit near the bear palette (67.5% against 51.6%). Run time is about 200 s, with about 8 GB of attention per step spilled to RAM and disk.
6. **Caveats:** one clip and one seed; fusion windows are the repo's (first 40% self, 30% cross); the original's background drift is partly a feature the earlier runs inherited, not a mask failure (see `COGVIDEOX_RECON.md`).

Files: `cog_edit_comparison.mp4`, `cog_edit_comparison_slow_loop.mp4`, `cog_edit_frames_grid.png`, `cog_edit_still.png`, `cog_edit_summary.json` in `kaggle_session_out/` and `experiments/cog_edit/results/`; scripts in `experiments/cog_edit/`.
