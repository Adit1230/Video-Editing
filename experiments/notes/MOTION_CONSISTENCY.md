# Motion-consistency screening

These optional inference-time interventions extend the existing SD image backend. They are not full reproductions of FLATTEN, TokenFlow, or Rerender A Video. All are disabled by default (`motion_method: none`), require stream mode, preserve the configured self-attention, and never alter source inversion.

- `flow_latent`: Gaussian aggregation of neighboring **edit residuals**, warped with RAFT-small source flow. Reject out-of-bounds / forward-backward inconsistent correspondences; mask both donors and receivers. This tests alignment versus ordinary Gaussian blending.
- `flow_attention`: add an attention branch over self and aligned reference/previous/next tokens on grids up to 32×32. Each query follows source motion; unreliable donors are masked. Interpolate its output with ordinary attention inside the source edit mask, independently in each guidance group. Existing spatial self-attention remains available. This is a trajectory-attention experiment inspired by FLATTEN.
- `feature`: capture source query features at each denoising step; compute mutual nearest-neighbor matches with cosine similarity > .8; propagate current edited attention outputs through these correspondences. Apply at 4×4–16×16 upsampling attention grids. Matching comes from source features, not evolving edited appearances. No optical flow is used. This is a source-feature propagation experiment inspired by TokenFlow, without its full keyframe sampling/injection procedure.
- `keyframe`: anchor frames 0, middle, and last; propagate their edit residuals into intermediate frames using direct RAFT correspondences and inverse temporal-distance weights. Anchor residuals are unchanged by this operation, though the diffusion model still updates all frames. This tests keyframe anchoring, not Rerender's patch-based synthesis or independently optimized keyframe images.

Common parameters: `motion_strength` in [0,1], `motion_start` / `motion_end` denoising fractions, `motion_sigma` for aligned Gaussian, `motion_flow_threshold` forward-backward agreement in the 256px RAFT grid (default 1.5), `motion_feature_threshold` cosine threshold (default .8). Flow is estimated at 256px and coordinates are scaled to each latent/feature grid. No-flow / invalid-match regions retain the original edited state. Exposed object geometry can differ from source geometry; alignment is not guaranteed there.

Screen: one eight-frame 512px bear→tiger clip, 20 DDIM steps, two inversion iterations, seed 0, same GroundedSAM2 masks and self/reference/previous context. Baseline + narrow Gaussian (.15/.65/radius1) + flow latent (.35) + flow attention (.25) + feature propagation (.35) + keyframe propagation (.35). Separate inversion caches per GPU permit parallel runs; same source inversion is reused within each worker. All comparisons use newly generated baseline outputs. This is a low-budget method screen, not a hyperparameter search or general benchmark.

Evaluate foreground occlusion-filtered Farneback residual (distinct from RAFT correspondence), whole-frame residual, CLIP target/direction, foreground magnitude and background PSNR. Lower residual alone can reward loss of detail or a failed edit. Save source/edit videos, synchronized grid and embedded results notebook. Report actual update counts so a method cannot silently pass without being applied.

## GPU results (2026-11-19)

The six-method screen was followed by two matched-weight checks: unaligned Gaussian at strength .35, sigma 1, radius 1; and aligned blending at strength .15, sigma .65, radius 1. The reproducible notebook runs all eight configurations.

| Configuration | Foreground temporal error ↓ | Reduction vs baseline | Edit magnitude retained | CLIP direction ↑ |
| --- | --- | --- | --- | --- |
| baseline | 40.32 | 0.0% | 100.0% | 0.4386 |
| gaussian | 30.84 | 23.5% | 85.9% | 0.4459 |
| gaussian_strong | 25.09 | 37.8% | 75.1% | 0.4439 |
| flow_weak | 28.79 | 28.6% | 87.8% | 0.4451 |
| flow_latent | 18.37 | 54.4% | 76.9% | 0.4431 |
| flow_attention | 41.96 | -4.1% | 93.5% | 0.4380 |
| feature | 40.02 | 0.8% | 100.1% | 0.4402 |
| keyframe | 27.67 | 31.4% | 85.6% | 0.4382 |

Flow-aligned residual blending gives the strongest numerical result: 54.4% lower foreground residual at strength .35, but only 76.9% of baseline edit magnitude. Target CLIP remains 23.85 versus baseline 23.80. Matching the Gaussian weights isolates a useful alignment gain: 25.09→18.37 (26.8% lower error relative to the unaligned strong control), with slightly more edit magnitude retained (76.9% vs 75.1%). Strong aligned output still has visibly softened neck/stripe detail in inspected comparison frames.

Weak aligned blending (.15, sigma .65) is the conservative candidate: 28.79 residual (28.6% below baseline), 87.8% edit magnitude retained, target CLIP 23.75. The corresponding unaligned weak control gives 30.84 and retains 85.9%. Flow attention worsens foreground residual by 4.1%; low-resolution feature propagation changes it by only 0.8%. Keyframe residual anchoring reduces residual by 31.4%, but adjacent-frame CLIP consistency falls to 97.01 from 97.92; it is not an unqualified winner.

All eight runs succeeded on two Tesla T4 GPUs. All 37 focused/regression tests passed. Source inversion latents from the separate GPU caches were byte-identical (SHA256 recorded in experiments/motion_inversion_hashes.json). Feature matching applied 60 interventions with an average mutual-match validity of about 71.8%; flow attention applied 220 interventions; each latent/keyframe blend applied 20 updates. Baseline and weak Gaussian reproduce the previous experiment metrics exactly. Defaults remain unchanged; methods require explicit configuration. These observations apply to one short clip and seed and the lightweight variants documented above, not the original full paper systems or a general benchmark.
