# Spatial self-attention with temporal context

`self_attention_context` supports `self`, `self_reference`, `self_previous`,
`self_next`, `self_reference_previous`, `self_reference_next`,
`self_previous_next`, and `self_reference_previous_next` for SD1.4 and SD2.1.
Every new mode retains current-frame K,V at every spatial self-attention layer.
Additional frames contribute concatenated K,V to the same softmax. Q remains
current-frame Q. Reference means the earlier middle frame, `(frames-1)//2`.
Contexts are deduplicated per query frame. Missing boundary neighbors are omitted;
there is no wraparound. Padding is masked before softmax. CFG branches and batch
items never share frame contexts. Cross-attention and temporal adapters are unchanged.

`legacy_reference` reproduces the previous threshold-based behavior for comparison:
channels >= `sparse_least_channel` use only reference K,V; other layers use self K,V.
The channel threshold applies only to that baseline. The default new mode is
`self_reference`; the ablation must determine whether another mode is preferable.
These controls do not alter CogVideoX's native joint attention.

The context is part of inversion-cache identity. Cache preflight accounts for
expanded key counts; query chunking bounds fallback and recorded score tensors.
Source-attention replay uses the same context ordering as target attention.

Run `python builders/build_temporal_experiment.py` to regenerate the notebook.
It reads the attached IE643_GPT_data snapshot, overlays the exact edited code,
installs the isolated pinned Python/CUDA runtime and runs regression checks before
inference. The overlay is exported in `experiment_code` in notebook outputs.

The initial GPU study uses three localized edits, eight frames, 512px, 30 DDIM
steps, three fixed-point inversion iterations, seed 0. Each clip has the old
baseline plus all eight new modes, with identical prompts and edit controls.
Grounded SAM2 source masks are reused and must match across variants. Recorded
source attention uses all heads up to 1024 spatial queries; higher resolutions
still perform the configured self/neighbor attention without probability replay.
Each mode has its own inversion: changing context changes the denoiser itself.

`temporal_metrics.py` reports foreground/background RGB residuals after source-flow
warping, requiring forward/backward flow agreement and valid mask membership at
both endpoints. Lower foreground residual suggests less localized flicker, but
weak or failed edits can also score well. Evaluate it alongside CLIP directional
alignment, target alignment, foreground change, background PSNR and the existing
whole-frame temporal metrics. Farneback flow is approximate and not a learned
perceptual metric. The initial study has one seed and short clips; its results
cannot establish general superiority without further testing.

Notebook outputs include `temporal_ablation_metrics.csv`, per-clip metric JSON,
per-run configs/reports/logs/frames/videos, embedded side-by-side video comparisons,
and average baseline-relative metric deltas across clips. Video tiles contain
source on the left and edited video on the right.
