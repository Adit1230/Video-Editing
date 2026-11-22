# Fox-to-wolf consistency screen (2026-11-20)

Same six variants and settings as the bear-to-tiger object edit: unblended baseline, flow_latent, keyframe, clean-prediction correction, confident correction, and fixed single donor over the middle denoising steps. Source prompt: a white fox sitting in the grass. Target: a grey wolf sitting in the grass. Eight released FateZero fox frames encoded at 8fps, 512px, 20 DDIM steps, two inversion iterations, seed0. Shared GroundedSAM2 fox mask; self_replace .4, cross_replace .3, blend_dilate2; self/reference/previous attention. Source inversion reused within each of two T4 workers. No model code changes or parameter tuning.

Compare temporal residual with edit magnitude, CLIP alignment, background preservation and edge-detail proxy. The proxy is mean absolute Laplacian on an eroded shared foreground mask and is affected by fur texture and contrast; it cannot establish absence of ghosting. Original source plus all six edited variants appear in the synchronized comparison. Results are limited to one short clip and one seed.

## Results

All six runs succeeded. All method parameters were verified against the bear object-edit requests; only clip inputs and output locations changed.

| Variant | Temporal error ↓ | Reduction | Edge detail relative to baseline | Edit magnitude retained |
| --- | --- | --- | --- | --- |
| baseline | 35.210 | 0.0% | 100.0% | 100.0% |
| flow_latent | 23.328 | 33.7% | 77.7% | 97.4% |
| keyframe | 29.382 | 16.5% | 90.6% | 98.9% |
| clean | 21.403 | 39.2% | 76.9% | 97.5% |
| confident | 25.066 | 28.8% | 77.2% | 96.5% |
| single_mid | 25.295 | 28.2% | 80.7% | 96.0% |

Clean correction has the lowest foreground temporal error, but it and flow_latent retain only about 77% of baseline edge detail. Keyframe propagation retains the most edge detail among modified variants (90.6%) but improves temporal error only 16.5%. Single-mid retains 80.7% detail and improves error 28.2%. Confident correction does not clearly dominate flow_latent on these metrics. No universal winner: inspect the videos for geometry, blur and ghosts. Single short clip and seed; metrics are proxies. No default settings changed.
