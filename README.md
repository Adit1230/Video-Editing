# Video Editing: text-guided video editing with diffusion inversion

Edit a short video from a text description: invert the clip into Stable Diffusion, then regenerate it from the
edited description while reusing the source's attention, so the structure, motion and background stay put.
Training-free. A Gradio interface lets you upload a video, type the original and edited descriptions, and get the
edited clip with quality metrics.

**Final method (v4): temporal consistency.** For local edits, the edited middle frame is copied to every other
frame along the source video's optical flow, and only the regions that cannot be copied are redrawn by a masked
second diffusion pass. This cuts foreground flicker by 44-66 % on objects that keep their shape (bear to tiger
-65.9 %, flower -54.5 %, swan -44.2 %) without losing detail or text alignment. It is on by default in the app.

**Frame context.** In every SD self-attention layer each frame attends to itself, the middle reference frame and
the previous frame (`self_attention_context='self_reference_previous'`). The same context is used for inversion,
source replay, the edit and both passes. It was chosen by the ablation in `experiments/notes/TEMPORAL_ABLATION.md`,
and the app can switch it (*Frame context*). Choose *Normal (previous method)* to run the earlier process
(reference-only sharing at all layers, `configs/normal_sd14.json`), which produced the v4 scores below.

## What is in this folder

| Folder | Contents |
|---|---|
| `code/` | The final implementation: editing engine, streaming attention, backends (SD1.4, SD2.1, CogVideoX-2B), masks (attention, Grounded-SAM 2, hybrid), metrics, the Gradio app (`app.py`), configs and tests. Start with `code/README.md`. |
| `notebooks/` | The Kaggle notebooks that were run: the interface (`video-editing-app-v3`), the two demo sweeps, the flower run, and the v4 temporal-consistency runs (`video-editing-v4-*`). |
| `builders/` | The scripts that generate those notebooks, plus the example specification (`examples_app_v3.json`). |
| `results/` | Every output and metric from the runs: videos, frames, per-run metrics and reports, sweep grids, and `all_metrics.csv`. `results/v4_temporal/` holds the final-method videos and scores. |
| `experiments/` | The ablation studies behind the final method (frame context, motion consistency, Gaussian blending, clean prediction, dense sampling, attention-map blending, TokenFlow-style propagation, SD2.1, CogVideoX, and the two-pass study). It holds their scripts, notebooks, notes, results and the code snapshots they ran on. Not imported by `code/`. See `experiments/README.md`. |
| `caption_gen/` | A standalone helper that turns an editing instruction (and optionally the video, via a small VLM) into source/target prompts and mask words. `caption_gen/comparison/` compares the generated prompts with hand-written ones (`caption_gen/PROMPT_GENERATION.md`). |

## Reproduce

1. Upload `code/` to Kaggle as a private dataset (the notebooks expect the name `fatezero-video-editing-code-v3`).
2. Open a notebook from `notebooks/`, set **GPU T4** and **Internet on**, and click **Run All**.
   - The interface notebook prints a public link and a username/password.
   - The demo sweep and flower notebooks save their outputs under `/kaggle/working`.
3. To regenerate a notebook, run its builder in `builders/`. The builders use the bundled
   `builders/examples_app_v3.json` and `builders/build_demo_sweeps.py` paths.

Local tests that need no GPU (run from `code/`): `test_options.py`, `test_inversion.py`, `test_improvements.py`,
`test_temporal_context.py`, `test_frame_selection.py` and `test_cache_manager.py` (Linux; it uses `fcntl`).
The experiment-module tests are in `experiments/modules/`, and `caption_gen/test_parser.py` tests the prompt parser. The GPU tests are in `code/selftest_extended.py` and `code/test_stream_performance.py`.

## Results

Metrics are in `results/all_metrics.csv` (one row per run). The main ones:

- **CLIP text alignment**: how well the edited frames match the edited description (higher is better).
- **CLIP directional similarity**: whether the change points in the direction the text asks for (higher is better).
- **Warp error**: flicker between frames after following the source motion (lower is better). The source video's own
  warp error is the floor: about 1.7 for the flower clip, 5 to 27 for the others.
- **Background PSNR**: how well everything outside the edit region is kept (higher is better).
- **Reconstruction PSNR**: how faithfully the inversion rebuilds the source (higher is better).

Highlights:

| Edit | Folder | Notes |
|---|---|---|
| Red bud → blue bud | `results/flower_blue_reconstruction/` | Reconstruction 35.6 dB, background 36.3 dB, warp error 2.4 (source 1.7) |
| Black kitten → ginger | `results/showcase/`, `results/demo_sweep/local/` | Grounded-SAM 2 mask, background 37.1 dB |
| Black swan → crystal swan | `results/showcase/` | Grounded-SAM 2 mask |
| Bear → tiger | `results/showcase/`, `results/demo_sweep/local/` | Grounded-SAM 2 mask, strongest CLIP directional score (0.43) |
| Sunflower → Van Gogh | `results/showcase/`, `results/demo_sweep/style/` | Style edit, layout kept |
| Rabbit → pokemon, surfer → ukiyo-e, lily → Monet, flower → watercolor | `results/showcase/`, `results/demo_sweep/style/` | Style edits |

Edits that failed and are not in the showcase: robotic dog, bus recolour, black swan → cartoon, train → Shinkai.

Demo sweep: 32 edits (19 local, 13 style) on FateZero's own demo clips, run with the v2 code. The interface test
edits were run with v3, and their metrics match the sweep to about 0.02.

## Temporal consistency (final method, v4)

Plain diffusion-inversion editing flickers: the image model invents stripes, faces and edges anew in every frame.
v4 fixes this by copying one edit through time instead of regenerating it:

1. **Keyframe.** Run the edit above and keep only its middle frame.
2. **Pass 1, flow propagation (`code/propagate.py`).** RAFT optical flow on the *source* video, with a
   forward-backward cycle check (1.5 px). Each object pixel takes exactly one value: from the keyframe if that link
   is reliable, else from the already finished neighbour frame, else moved with a smoothed motion field. Values are
   never averaged. A light diffusion pass removes seams while copied latents stay pinned.
3. **Pass 2, masked re-render (`code/second_pass.py`).** The pass-1 video is inverted half-way with the edited
   description only. Denoising redraws just the pixels pass 1 could not copy (plus a 16 px margin); everything else
   is reset to its inversion trajectory after every step, so it is reproduced exactly.

Scores (`code/score_v4.py`; baseline = the plain edit from the same run; flicker = foreground warp error):

| Clip | Plain edit | v4 | Source video | Flicker change | Detail kept | CLIP text (plain / v4) |
|---|---|---|---|---|---|---|
| Bear → tiger | 39.95 | **13.62** | 6.24 | **-65.9 %** | 101 % | 23.90 / 23.74 |
| Red → blue flower | 3.52 | **1.60** | 1.94 | **-54.5 %** | 100 % | 28.75 / 29.26 |
| Black swan → crystal swan | 14.90 | **8.31** | 9.82 | **-44.2 %** | 101 % | 27.99 / 27.89 |
| Fox → wolf | 41.39 | 38.02 | 13.35 | -8.1 % | 107 % | 24.88 / 24.15 |
| Kitten → ginger cat | 12.47 | 12.89 | 7.69 | +3.4 % | 100 % | 25.85 / 25.91 |

It does not help when the object turns to show a view the keyframe never had (fox head turn) or with fast
articulated motion (the kitten's legs). Approaches tried and dropped on the way (FLATTEN-style flow attention, a
mask motion field, a depth-ControlNet keyframe, an attention-replay second pass, a second keyframe) are documented
in `experiments/two_pass/`. In the app, untick *Temporal consistency* to get the plain edit.

## Notes and limits

- **Sources:** `code/REFERENCES.md` lists the papers and code each part comes from, and which parts are our own.
- **Speed:** a Standard-quality edit takes about 4–6 minutes on a T4 with the v3 streaming attention cache (v2 took 9–11). Temporal consistency adds about 1–2 minutes.
- **Memory:** the v3 attention cache peaks near 12.5 GiB of the T4's 14.5 GiB. It falls back to CPU memory if the GPU runs out.
- **Pretrained models are not included.** The code downloads Stable Diffusion 1.4 (and optionally 2.1, CogVideoX-2B, SAM 2 and Grounding DINO) from Hugging Face.
- **Tuning:** the defaults for each edit type are in `code/app.py` (`EDIT_TYPES`). They come from the sweeps above, not from a formal benchmark.
- **Videos:** the outputs are short clips (8 frames, about 1 second). Warping still appears on moving camera shots; deep-layer sharing reduces it only slightly.
- **Not included:** the teammate's original `FateZero_Kaggle.ipynb` package notebook, the superseded v1 code (`fatezero_code/`), and the Kaggle credentials.
