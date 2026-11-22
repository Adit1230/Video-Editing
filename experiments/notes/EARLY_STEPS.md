# Initial denoising-step correction sweep

No model code changes. The existing inclusive motion_start/motion_end schedule is set to start=0 and end=(N-1)/(20-1), so exactly the first N denoising updates receive correction, for N=4,8,12. All runs still denoise for 20 steps and preserve the prior source-attention replacement schedule. Actual intervention counters must equal N.

Candidate selection represents stability and detail tradeoffs from prior screens: bear clean/confident; fox clean/keyframe; flower clean/flow_latent. Methods use the same strengths (.35), sigma1, confidence gates, masks, prompts, guidance, seed0, 512px resolution and eight source frames as their previous clip-specific runs. There are 18 new scheduled variants and three fresh unblended baselines. Prior 20-step metrics and embedded source/edit videos are reused, with fresh baseline metric agreement required before reporting the historical controls. Reference payload is experiments/early_reference_payload.json.

Each clip gets a nine-panel synchronized comparison: baseline, then first4/8/12/all20 for each of two methods. Source/edit players and metric tables are embedded in the report/notebook. Edge detail is absolute foreground Laplacian relative to baseline, not a direct ghosting score. One clip per edit and one seed; evaluate detail, edit strength and visible ghosts alongside temporal residual.

## Observations (2026-11-20)

All 21 new runs completed. Every scheduled run had exactly N recorded correction updates. Three fresh baselines matched the prior control metrics within 0.01, validating reuse of six historical 20-step control measurements and their videos. No new model code was introduced.

| Clip | Method | Corrected steps | Temporal error ↓ | Reduction vs baseline | Edge-detail proxy retained | Edit magnitude retained |
| --- | --- | --- | --- | --- | --- | --- |
| bear | baseline | 0 | 40.322 | 0.0% | 100.0% | 100.0% |
| bear | clean | 4 | 38.870 | 3.6% | 98.9% | 99.1% |
| bear | clean | 8 | 33.567 | 16.8% | 87.7% | 94.0% |
| bear | clean | 12 | 26.757 | 33.6% | 74.8% | 85.9% |
| bear | clean | 20 | 17.552 | 56.5% | 67.3% | 75.8% |
| bear | confident | 4 | 39.583 | 1.8% | 98.2% | 98.7% |
| bear | confident | 8 | 36.886 | 8.5% | 94.2% | 98.3% |
| bear | confident | 12 | 34.105 | 15.4% | 90.6% | 96.0% |
| bear | confident | 20 | 27.731 | 31.2% | 80.5% | 88.2% |
| fox | baseline | 0 | 35.210 | 0.0% | 100.0% | 100.0% |
| fox | clean | 4 | 32.599 | 7.4% | 102.3% | 100.6% |
| fox | clean | 8 | 28.562 | 18.9% | 95.4% | 100.1% |
| fox | clean | 12 | 24.565 | 30.2% | 83.9% | 98.9% |
| fox | clean | 20 | 21.403 | 39.2% | 76.9% | 97.5% |
| fox | keyframe | 4 | 34.205 | 2.9% | 102.4% | 100.5% |
| fox | keyframe | 8 | 33.032 | 6.2% | 104.4% | 100.4% |
| fox | keyframe | 12 | 31.476 | 10.6% | 101.5% | 100.0% |
| fox | keyframe | 20 | 29.382 | 16.5% | 90.6% | 98.9% |
| flower | baseline | 0 | 2.907 | 0.0% | 100.0% | 100.0% |
| flower | clean | 4 | 2.845 | 2.1% | 100.9% | 99.8% |
| flower | clean | 8 | 2.744 | 5.6% | 101.3% | 99.8% |
| flower | clean | 12 | 2.605 | 10.4% | 101.6% | 99.1% |
| flower | clean | 20 | 2.413 | 17.0% | 101.8% | 97.9% |
| flower | flow_latent | 4 | 2.889 | 0.6% | 100.4% | 100.0% |
| flower | flow_latent | 8 | 2.801 | 3.6% | 100.9% | 100.0% |
| flower | flow_latent | 12 | 2.702 | 7.0% | 101.0% | 99.6% |
| flower | flow_latent | 20 | 2.446 | 15.9% | 100.7% | 98.6% |

Earlier cutoffs recover detail at a substantial cost in temporal consistency. Four-step correction gives only 0.6–7.4% temporal-error reductions. Promising quality/stability compromises: bear confident first12 (15.4% lower error, 90.6% edge detail, 96.0% edit magnitude), versus full20 (31.2%, 80.5%, 88.2%); fox clean first8 (18.9% lower error, 95.4% edge detail, 100.1% edit magnitude), versus full20 (39.2%, 76.9%, 97.5%). Fox keyframe first12 retains 101.5% edge proxy with only 10.6% lower temporal error. Flower has no meaningful detail penalty under full-duration correction; full20 remains numerically preferable (clean17.0% error reduction vs first12 10.4%).

These are screening candidates, not universal best settings or proof of ghost-free results. Edge contrast is affected by texture/color; inspect all three synchronized videos and source/edit players. Single seed, eight frames per clip. Existing base attention/replacement schedules are identical across cutoffs.
