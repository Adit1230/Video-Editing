# Denser native sampling, fixed duration

The released bear and fox folders contain only eight source images, so they cannot supply more distinct native samples. Use the MDN flower video (29.970fps) over the same configured one-second opening interval as before. Compare 8 and 16 distinct samples, with 512px resolution and 20 denoising steps unchanged. No interpolation or clip-duration extension. The existing image backend supports up to 16 frames; this test stays within that limit.

Original repo: unmodified git snapshot 9cdf147, exported with git archive. Run its modern backend in the same pinned environment and matched task settings (GroundedSAM2, recoloring profile, guidance7.5, source inversion2 iterations, seed0, streaming, channel threshold640). This is original project code under controlled settings, not a claim to reproduce original paper defaults. Modified baseline uses self/reference/previous spatial attention and no motion correction.

16-frame methods: original-repo snapshot; modified baseline; flow_latent; keyframe; clean; confident; single_mid; clean during first8 steps; confident during first12. All denoise for20 steps. Original-repo8 is freshly generated; the unchanged 8-frame modified baseline is reused from the immediately preceding experiment. Other method settings unchanged.

Native adjacent-frame residuals naturally change when temporal gaps shrink. Also evaluate every 16-frame output at its even-indexed eight samples, asserting that source indices exactly match the 8-frame runs. Compute all-model metrics at those common timestamps. This isolates output changes from merely shorter evaluation intervals. Verify unique source-frame counts and playback FPS in dense_sampling_audit.json.

The synchronized video renders at the 16-frame output FPS. The original8 and baseline8 panels hold each generated frame for two display ticks; this is playback synchronization only, not input interpolation or additional generated samples. Individual players preserve each output's own FPS. Original source16 is also included. One short clip and seed: inspect flicker, color, geometry and ghosting alongside metric proxies.

The configured one-second interval contains floor(native_fps) source frames, so both densities have the same actual playback duration, approximately 0.968 seconds for this 29.970fps file. The audit records exact FPS and source indices. Reference/keyframe positions follow each implementation's frame-count-dependent middle-frame rule; original-snapshot code was not patched to change that behavior.

## Results (2026-11-20)

Ten new GPU runs succeeded; reused the prior unchanged 8-frame modified baseline. All eleven outputs have distinct source indices and the identical playback duration 0.9676333333s. The 16-frame even-indexed samples match all eight source timestamps exactly. Source frames and masks passed common-grid metric checks. Correction-update counts match the requested schedules.

| Output | Native foreground error ↓ | Common-eight-timestamp error ↓ | Edge proxy vs dense baseline |
| --- | --- | --- | --- |
| repo_head__08 | 2.744 | 2.744 | 97.1% |
| baseline__08 | 2.907 | 2.907 | 98.6% |
| repo_head__16 | 2.207 | 2.720 | 97.5% |
| baseline__16 | 2.353 | 3.034 | 100.0% |
| flow_latent__16 | 1.967 | 2.585 | 99.6% |
| keyframe__16 | 2.015 | 2.589 | 98.7% |
| clean__16 | 1.946 | 2.536 | 100.3% |
| confident__16 | 1.949 | 2.540 | 99.7% |
| single_mid__16 | 2.083 | 2.679 | 99.9% |
| clean_early8__16 | 2.179 | 2.862 | 100.7% |
| confident_early12__16 | 2.076 | 2.722 | 100.2% |

Denser native-rate error drops partly because source-frame gaps shrink. At common timestamps, original repo changes only 2.744→2.720 (~0.8% lower), while modified baseline changes 2.907→3.034 (~4.4% worse). This clip does not show an automatic intrinsic consistency gain from density alone. Among 16-frame modifications, clean/confident have common-grid errors 2.536/2.540, about 16.4% below the dense modified baseline and 6.8% below the dense original repo. Edge proxies stay near baseline. Early-only correction improves less on this recoloring clip. Original repo remains competitive; the modified-attention baseline by itself is worse on the matched-gap foreground metric. These small, single-seed differences are not universal conclusions. Inspect native-rate videos and individual source/edit comparisons.
