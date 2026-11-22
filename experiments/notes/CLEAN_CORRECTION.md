# Clean-prediction anti-ghosting experiment

Opt-in stream-mode methods: `flow_clean`, `flow_confident`, `flow_single`. All use the same source RAFT flow as the existing aligned latent blend. They correct source-relative predicted clean latents rather than the noisy next-step state. With deterministic DDIM and the model's original noise direction retained, the corrected next state is `prev_sample + sqrt(alpha_previous) * (corrected_x0 - predicted_x0)`. Source and edited clean predictions are taken from the same denoising timestep. Existing source/background preservation follows the correction.

- `flow_clean`: aligned Gaussian residual averaging of clean predictions; strength .35, sigma 1, all steps.
- `flow_confident`: same, but cycle threshold .5 pixels at the 256px flow grid, source RGB mean absolute discrepancy < .08 on [0,1], donor/receiver mask > .95, and clean residual RMS disagreement < .75 latent units. Invalid correspondences keep the local prediction. All steps.
- `flow_single`: confidence gates above plus one source-selected donor per pixel, fixed throughout denoising. Strength .35; only 20–70% of steps. This configuration combines donor selection and scheduling, so their individual effects are not isolated.

Compare against freshly generated unblended baseline, original flow_latent (.35, sigma1, all steps), and keyframe residual propagation (.35, all steps). Include original source footage as an additional visual panel. Eight frames, 512px, 20 DDIM steps, two inversion iterations, seed0, fixed GroundedSAM2 masks, self/reference/previous attention. These are pipeline interventions, not paper reproductions. Passing confidence tests does not guarantee that source flow aligns the generated object's geometry; clean prediction correction can still blur. Temporal error and edit magnitude are insufficient to establish visual improvement: inspect the synchronized video for ghosts, sharpness and shape stability.

## Results (2026-11-20)

All six runs succeeded on two T4 GPUs. All 40 focused/regression tests passed. Original control metrics reproduce the prior experiment exactly.

| Configuration | Foreground temporal error ↓ | Reduction | Edit magnitude retained | Edge detail retained |
| --- | --- | --- | --- | --- |
| baseline | 40.32 | 0.0% | 100.0% | 100.0% |
| flow_latent | 18.37 | 54.4% | 76.9% | 57.5% |
| keyframe | 27.67 | 31.4% | 85.6% | 74.6% |
| clean | 17.55 | 56.5% | 75.8% | 67.3% |
| confident | 27.73 | 31.2% | 88.2% | 80.5% |
| single_mid | 31.07 | 22.9% | 89.8% | 83.7% |

Edge detail is mean absolute Laplacian within an eroded fixed foreground mask, relative to the unblended edit. It responds to texture and contrast as well as sharpness and is not a direct ghosting score. Clean correction improves error/detail versus flow_latent numerically, but retains only 67.3% of baseline edge detail; it is not blur-free. Confident correction offers similar temporal error to keyframe (27.73 vs 27.67) with more edge detail (80.5% vs 74.6%) and edit magnitude (88.2% vs 85.6%). Single-mid retains the most detail among these corrections (83.7%) but suppresses flicker less (22.9% error reduction). No universal winner: review the video. These are one-clip, one-seed screening results. Defaults are unchanged.
