# Flower consistency screen (2026-11-20)

Same six variants and motion/denoising settings as the preceding bear experiment. Eight frames of the MDN red-flower video, 512px, 20 DDIM steps, two inversion iterations, seed0. Shared GroundedSAM2 mask. Clip-specific settings: source/target prompts red→blue flower bud on green stem with purple-edged leaves; edit words flower/bud; self_replace .7, cross_replace .5, blend_dilate1 (recoloring profile). Other settings verified identical to the corresponding bear requests. Both T4 GPUs used; all six runs succeeded. No model code changed.

| Variant | Foreground temporal error ↓ | Reduction | Edge-detail measure relative to baseline |
| --- | --- | --- | --- |
| baseline | 2.907 | 0.0% | 100.0% |
| flow_latent | 2.446 | 15.9% | 100.7% |
| keyframe | 2.634 | 9.4% | 100.6% |
| clean | 2.413 | 17.0% | 101.8% |
| confident | 2.430 | 16.4% | 99.9% |
| single_mid | 2.597 | 10.7% | 101.7% |

Clean/confident/flow_latent yield similar small improvements with approximately unchanged edge-detail measures. These are one-clip, one-seed observations; their small differences do not establish a clear winner. Edge detail measures foreground absolute Laplacian and is affected by color/contrast; it is not a direct sharpness or ghosting score. Aggregate foreground hue includes foliage and should not be used to judge bud recoloring. Inspected comparison frames show a blue bud for all variants. See synchronized video, original-source panel, and individual source/edit players in flower_report.html / flower-results.ipynb on Kaggle.
