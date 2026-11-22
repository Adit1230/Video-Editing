# Fixing CogVideoX reconstruction (bear clip, 17 frames, 320 px)

Context: the CogVideoX baseline redrew the whole frame (see `SD21_BEAR.md`). The mask was correct; the source reconstruction was poor (18.7 dB PSNR against the source, while the video VAE alone allows about 26.2 dB).
All runs here are null edits: target prompt = source prompt, no masks, no latent blending, seed 0, 25 steps, SD-style paired source/edit denoise. PSNR is over all 17 frames against the source frames.

## Are inversion and forward the same function? Yes, by construction
Inversion and the source-path denoise both call `source_prediction`: source prompt, guidance 1, no negative prompt, DDIM eta 0, the same scheduler arithmetic. The null-edit versions use guidance 1 as well,
except version E, which keeps the repo's edit settings (guidance 7.5 with the negative prompt set to the source prompt). The edit path matches the source path exactly when no fusion is active (edit vs reconstruction difference 0.00).
So the poor reconstruction was not a settings mismatch.

## What did not fix it (plain replay reconstruction, PSNR vs source)
| Change | PSNR |
|---|---|
| original: 25 steps, 3 fixed-point iterations | 18.65 dB |
| 1 / 2 / 8 iterations (relaxation 1) | 18.22 / 14.32 / 15.99 dB |
| 8 iterations, relaxation 0.5 | 19.80 dB |
| 16 iterations, relaxation 0.5 (residual 2e-4) | 18.48 dB |
| 50 steps, 4 iterations | 20.01 dB |
| denoiser in fp32 | 18.66 dB |
| attention recording hook switched off | 18.65 dB |
| Anderson-accelerated fixed point (m = 4), relaxation 1 / 0.5 | 18.51 / 18.70 dB |

## Why: the replay is chaotic
`inversion_trace_*.json` record, per inversion step, how much each fixed-point iteration changes the latent, and how far the replay latent drifts from the stored inversion latent at each noise level.
The inversion residual shrinks (down to about 1e-5 with Anderson), yet the replay deviation always grows by about 1.3 to 1.4 times per step, from 0.2% after the first step to about 24 to 30% of the latent norm at the end. Any tiny residual is amplified roughly a
thousandfold over 25 steps, so no feasible solver precision removes it. In the repo's stream mode the "source" attention comes from this replay path, so blending it into a null edit changes nothing, since both paths drift together.

## The fix: anchor the edit path to the inversion trajectory (`source_trajectory='inversion'`)
New option (stream mode only). The engine stores the latent at every inversion step (about 13 MB, saved with the inversion cache) and the source pass evaluates the model on those stored states at every step, instead of on a drifting replay. Source attention
maps and the latent used for background blending then come from the true trajectory. This is the same idea as the repo's existing `attention_storage='disk'` mode (which records the maps during inversion and stores a latent per step), without storing the maps: they are recomputed by one forward pass on each stored latent, so there is no disk volume, head limit or row limit. Disk mode was not run for comparison.

What this does and does not fix: a plain model replay with no stored states (versions A and C) still drifts to 18.65 dB, so the inversion itself is not made exact. What is fixed is the edit function: version F (target = source, all blocks and rows fused from the true trajectory) reproduces the source at 26.03 dB. Version B is not evidence of a fix, see its row. Versions C to F all ran with `source_trajectory='inversion'` (checked in the saved requests); the F-control confirms the mode is what makes F work. Also added: `inversion_anderson` (Anderson-accelerated solver, off by default), `inversion_trace` (diagnostics), `transformer_dtype` (CogVideoX fp32), and guidance of exactly 1 is now allowed for edits.

## Versions (all with `source_trajectory='inversion'`, 3 iterations, relaxation 1)
| Version | Edit-path output vs source | Notes |
|---|---|---|
| A. reconstruction by replay (old) | 18.65 dB | drifted: redrawn wall and rocks, odd texture on the bear |
| B. "reconstruction" from inversion states | 26.17 dB | by construction, not a result: with the forced source path the returned source latent is simply the stored clean latent, so this equals the VAE-only round trip and says nothing about the model or the inversion |
| C. null edit, no blending | 18.65 dB | free-running edit path still drifts |
| D. attention blending, blocks 0, 10, 20, all rows, every step | 20.11 dB | partial anchoring |
| E. repo edit function, target = source (guidance 7.5, negative prompt = source, fusion over first 40% / 30% of steps) | 17.66 dB, visibly garbled | worse than free running |
| E2. as E but guidance 1 | 19.94 dB | guidance 7.5 is what garbles E |
| D2. as D, rows requested explicitly (all rows) | 20.11 dB | identical to D: at 320 px the default already stores every row (2000 of 2000) |
| F. attention blending, all 30 blocks, all rows, every step | **26.03 dB** | edit path reproduces the source (edit vs reconstruction 1.96); the video's tile F |
| F-control. as F but `source_trajectory='replay'` (the old source path) | 18.64 dB | edit == replay reconstruction (difference 0.03): all-block fusion alone does nothing; F's gain comes from the inversion-state source path |

- **Rows:** requesting all rows changes nothing at this size, because the automatic budget already keeps all 2000 video-token rows (5 latent frames × 20 × 20). It would matter at higher resolution.
- **Blocks:** anchoring only 3 of 30 blocks is not enough; all 30 reproduces the source almost exactly (26.03 against the 26.17 VAE ceiling). Stored attention for all blocks is about 8 GB per step, spilled to RAM and disk by the streaming cache; the run took 214 s.
- **Guidance:** with guidance 7.5 and fusion applied only to the conditional branch, the conditional and negative-prompt branches no longer match, and the difference is multiplied by 7.5. That is the likely mechanism behind E; E2 confirms guidance is the cause, but the mechanism itself was not isolated.

## Bugs caught while doing this
- My first versions D, D2 and F were built without the null-edit settings, so they ran with the repo's default flower prompts, flower edit words and latent blending on. I noticed because D and D2 were identical and worse than C. They were discarded and rerun with the correct settings; the numbers above are from the reruns.
- Two CogVideoX processes at once exceed the 32 GB host memory limit (the kernel kills both at the decode step, `oom_kill` in the cgroup), so CogVideoX runs must go one at a time.
- A stale process held GPU memory twice, after a worker was killed without its child; I killed children by PID after that.

## Not yet tested
Real edits (bear to tiger, masked) with `source_trajectory='inversion'`; the effect of all-block fusion on how freely the object can change; other clips and seeds; the resolution closer to the model's native 480×720.
