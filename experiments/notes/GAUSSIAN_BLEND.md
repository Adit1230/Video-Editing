# Gaussian temporal latent blending

`gaussian_strength` (default 0, disabled) interpolates the edit residual toward a Gaussian temporal convolution. At a denoising step, residual = edited latent minus the source latent at that same noise level. Source motion remains unsmoothed. Frame axis only; diffusion noise levels are never averaged together. Both stream and replay denoising are supported.

For offsets -radius .. radius, weights are exp(-offset²/(2 sigma²)), normalized over available masked donor frames. Truncated endpoints do not wrap. Mask the received update as well, then apply the existing source/background preservation. No optical-flow alignment is used, so large motion can still blur details or cause ghosts. This is an experimental option, disabled by default.

Configuration: `gaussian_strength` in [0,1], `gaussian_sigma` > 0, `gaussian_radius` integer 1..8; `gaussian_start` / `gaussian_end` select an inclusive fraction of denoising steps, early noisy to late clean. Source inversion is unchanged and can be reused across weight settings.

Quick screening: bear → tiger, eight 512 px frames, 20 DDIM steps, two inversion iterations, seed 0; fixed GroundedSAM2 masks, self/reference/previous attention. Baseline plus narrow weak (strength .15, sigma .65, radius 1), medium weak (.15,1,1), medium strong (.35,1,1), wide weak (.15,1,2), and medium early (.35,1,1; end .6). These reduced-budget results must not be compared directly to the earlier 30-step attention sweep. Measure foreground flow residual alongside foreground change, CLIP alignment and background PSNR; inspect side-by-side videos for loss of detail and edit strength.

Interior-frame effective residual weights for a fully foreground pixel (after strength interpolation):

| Setting | Offsets -2, -1, 0, +1, +2 |
| --- | --- |
| narrow weak | 0, .0285, .9430, .0285, 0 |
| medium weak | 0, .0411, .9178, .0411, 0 |
| medium strong / early | 0, .0959, .8082, .0959, 0 |
| wide weak | .0082, .0366, .9104, .0366, .0082 |

Weights renormalize for masked donors and truncated clip boundaries. These are applied repeatedly at selected denoising steps, not once to decoded output frames.

## Observed quick-screen results (2026-11-19)

| Setting | Foreground flow residual ↓ | Reduction | Foreground change reduction | CLIP direction ↑ |
| --- | --- | --- | --- | --- |
| baseline | 40.32 | 0.0% | 0.0% | 0.4386 |
| narrow_weak | 30.84 | 23.5% | 14.1% | 0.4459 |
| medium_weak | 28.72 | 28.8% | 17.6% | 0.4445 |
| medium_strong | 25.09 | 37.8% | 24.9% | 0.4439 |
| wide_weak | 27.39 | 32.1% | 20.3% | 0.4415 |
| medium_early | 34.15 | 15.3% | 9.6% | 0.4425 |

Strong smoothing improves temporal error most, but reduces edit magnitude about 25%; narrow weak is a conservative candidate (23.5% lower temporal error, 14.1% lower edit magnitude). Target CLIP stays near 23.8 for both baseline and narrow/strong. Early-only smoothing is less effective and has lower CLIP adjacent-frame consistency than baseline. Single eight-frame clip, one seed, no flow alignment: this does not establish a general flicker fix. All six runs succeeded on a Tesla T4; all 30 focused/regression tests passed. Source inversion was reused after the first run. Per-job times: 253s baseline including initial model preparation, 109–112s per variant.
