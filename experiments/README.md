# Experiments

This folder holds the studies behind the final method. The core editor in `code/` never imports anything from here.

The final method in `code/` is a FateZero edit with self + reference + previous frame context, followed by keyframe
propagation (`propagate.py`) and a masked second pass (`second_pass.py`). Everything below is kept for
reproducibility and for the report. Each study is one clip and one seed unless its note says otherwise.

## Layout

| Path | Contents |
|---|---|
| `notes/` | One write-up per study (setup, metrics, conclusions) |
| `code/` | Worker, coordinator, eval and mosaic scripts for each study (Kaggle) |
| `notebooks/` | Kaggle notebooks for the earlier studies, plus `build_temporal_experiment.py` |
| `modules/` | Experiment-only modules (`motion_consistency`, `temporal_blend`, `temporal_metrics`) and their tests |
| `results/` | Metrics, summary tables and comparison videos; `earlier_experiments/` holds the first screens |
| `code_snapshots/temporal_study/` | The code version that the temporal studies ran on. It still has the motion, Gaussian, attention-map and TokenFlow hooks. |
| `code_snapshots/two_pass_v4/` | The code version that the two-pass study ran on. It still has its experimental options. |
| `two_pass/` | The two-pass (v4) study: `PROGRESS.md`, `v4_scores.md`, comparison videos, notebooks and the modules that were dropped |

## Running the scripts

The scripts were written for Kaggle. They read the code from `FZ_CODE` (default `/tmp/fz_code`) and write to
`/kaggle/working`.

- Most studies use options that exist only in the temporal-study snapshot (`motion_*`, `gaussian_*`,
  `flow_attnmap`, `tokenflow_*`). Copy `code_snapshots/temporal_study/` to `FZ_CODE` before running them.
- The scripts that use only frame contexts, `source_trajectory`, `inversion_anderson` or `transformer_dtype`
  also run against `code/`.
- The notebooks find the code dataset by looking for `launch.py`, and they skip any path under `experiments/`.
  Attach the code folder you want to run.

Tests, run from `experiments/modules/`:

```
python test_temporal_blend.py
python test_motion_consistency.py
```

`test_motion_consistency.py` and `temporal_metrics.py` add `code_snapshots/temporal_study` to `sys.path`
themselves. On Windows, `cache_manager` needs the Linux-only `fcntl`, so run those two on Linux or Kaggle.

## Studies

| Study | Note | Scripts | Results |
|---|---|---|---|
| Frame context in self-attention (self / reference / previous / next). This chose the default **self + reference + previous**. | `notes/TEMPORAL_ABLATION.md` | `notebooks/temporal-attention-ablation.ipynb`, `notebooks/build_temporal_experiment.py`; test in `code/test_temporal_context.py` | in the note |
| Motion-consistency latent correction | `notes/MOTION_CONSISTENCY.md` | `code/motion_*.py`, `notebooks/motion-consistency-screen.ipynb`, `modules/motion_consistency.py` | `results/earlier_experiments/motion_*.json` |
| Gaussian temporal latent blending | `notes/GAUSSIAN_BLEND.md` | `code/gaussian_*.py`, `notebooks/gaussian-latent-ablation.ipynb`, `modules/temporal_blend.py` | `results/earlier_experiments/gaussian_results.json` |
| Clean-prediction anti-ghosting | `notes/CLEAN_CORRECTION.md` | `code/clean_*.py`, `notebooks/clean-prediction-comparison.ipynb` | `results/earlier_experiments/clean_results.json` |
| Early denoising-step correction | `notes/EARLY_STEPS.md` | `code/early_*.py`, `notebooks/early-step-sweep.ipynb` | `results/earlier_experiments/early_*.json` |
| Denser native frame sampling (flower) | `notes/DENSE_SAMPLING.md` | `code/dense_*.py`, `code/make_dense_bear.py`, `notebooks/dense-sampling-comparison.ipynb` | `results/earlier_experiments/dense_*` |
| Denser sampling (bear → tiger) | `notes/DENSE_SAMPLING_BEAR.md` | `code/dense_bear/` | `results/dense_bear/` |
| Flower consistency screen | `notes/FLOWER_COMPARISON.md` | `code/flower_*.py`, `notebooks/flower-consistency-comparison.ipynb` | `results/earlier_experiments/flower_*.json` |
| Fox → wolf consistency screen | `notes/FOX_COMPARISON.md` | `code/fox_*.py`, `notebooks/fox-consistency-comparison.ipynb` | `results/earlier_experiments/fox_*.json` |
| Strength sweeps, soft confidence, TokenFlow-style propagation | `notes/IMPROVE_BEAR.md` | `code/improve_bear/` | `results/improve_bear/` |
| Flow-warped attention-map blending | `notes/ATTENTION_MAP_BLEND.md` | `code/attnmap_bear/` | `results/attnmap_bear/` |
| Combinations of the above | `notes/COMBINATIONS_BEAR.md` | `code/combo_bear/` | `results/combo_bear/` |
| Stable Diffusion 2.1 backend (and a CogVideoX baseline) | `notes/SD21_BEAR.md` | `code/sd21_bear/` | `results/sd21_bear/` |
| CogVideoX reconstruction (inversion trace, Anderson acceleration) | `notes/COGVIDEOX_RECON.md` | `code/cog_recon/` | `results/cog_recon/` |
| CogVideoX masked edits | `notes/COGVIDEOX_EDIT.md` | `code/cog_edit/` | `results/cog_edit/` |
| **Two-pass temporal consistency (final method, v4)** | `two_pass/PROGRESS.md` | `two_pass/notebooks/propagate*/` (v1–v6), `two_pass/notebooks/flatten_test/`, `two_pass/notebooks/temporal_constraint/` | `two_pass/v4_scores.md`, `two_pass/comparison_videos/`, `../results/v4_temporal/` |
| Prompt generation from instructions | `../caption_gen/PROMPT_GENERATION.md` | `../caption_gen/comparison/` | `../caption_gen/comparison/results/` |

## Two-pass study: dropped modules

`two_pass/` keeps the add-ons that were tried during the v4 work and then removed from `code/` because they did not
help:

- `flow_traj.py`: FLATTEN-style flow-guided attention and mask motion paths. It caused more smearing.
- `keyframe_control.py`: depth-ControlNet keyframe. It made results worse.
- `temporal_constraint.py`: change-matching optimisation. It was never run.

Their options (`flow_attention`, `keyframe_control`, `keyframe_decast`, `second_keyframe`,
`second_pass_mode='attention'`, `propagate_sample_once`, `temporal_constraint`) exist only in
`code_snapshots/two_pass_v4/`.

`PROGRESS.md` was written before this layout existed. Its `code_v4/` is now `code_snapshots/two_pass_v4/`, its
`notebooks/kaggle_*` folders are now `two_pass/notebooks/*`, and its `results/videos/` is now
`two_pass/comparison_videos/`.
