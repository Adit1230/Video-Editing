"""Regenerate the fixed evaluation masks on a fresh Kaggle session (usage: python make_eval_masks.py --gpu 1).

The head-method comparison scores every run with the SAME Grounded-SAM 2 "bear" masks. Those masks were a by-product of the earlier
`prompt_runs/p0_reference_hand_written__16` run (improved SD1.4 baseline, hand-written prompts, same clip/frames/seed). A mask-only run does not
write masks/, so this repeats that exact run (config copied from prompt_gen_worker.py, p0 job). Evaluation use only; the head-method edits
use their own attention masks.
"""
import os, json, subprocess, time, argparse
from pathlib import Path
PROJECT = Path(os.environ.get('FZ_CODE','/tmp/fz_code')); WORK = Path('/kaggle/working'); python = Path('/tmp/video_editing_runtime/modern_venv/bin/python')
ap = argparse.ArgumentParser(); ap.add_argument('--gpu', default='1'); gpu = ap.parse_args().gpu
out = WORK / 'prompt_runs' / 'p0_reference_hand_written__16'; out.mkdir(parents=True, exist_ok=True)
if (out / 'DONE').exists():
    print('SKIP (already done)'); raise SystemExit
env = os.environ.copy(); env.update(PYTHONNOUSERSITE='1', TOKENIZERS_PARALLELISM='false', HF_HOME='/tmp/video_editing_runtime/huggingface', CUDA_VISIBLE_DEVICES=gpu,
                                    PYTHONUNBUFFERED='1', SAM2_BUILD_CUDA='0'); env.pop('PYTHONPATH', None)
c = json.loads((PROJECT / 'configs/improved_sd14.json').read_text())
c.update(video_path='/kaggle/working/clips/bear_dense.mp4', video_url='', clip_seconds=1.67, start_frame=0, frame_stride=1, frames=16, size=512, steps=20, inversion_iterations=2, seed=0,
         source_prompt='a brown bear walking on the rock against a wall', target_prompt='a tiger walking on the rock against a wall', edit_words=['bear'],
         mask_backend='grounded_sam2', mask_prompt='bear', self_replace=.4, cross_replace=.3, guidance=7.5, blend_dilate=2, self_attention_context='self_reference_previous',
         cache_path='/tmp/fz_motion_cache_' + gpu, mask_cache_path='/tmp/fz_mask_cache', keep_cache=True, reuse_cache=True, cache_keep_runs=2, attention_storage='stream',
         attention_heads=0, attention_max_queries=1024, attention_query_chunk=128, cache_reserve_gib=2., stream_cache_gpu_gib=1., stream_gpu_reserve_gib=5.,
         output_dir=str(out), reconstruct=False, runtime='modern', gaussian_strength=0., gaussian_sigma=.65, gaussian_radius=1, motion_method='none', motion_strength=0., motion_sigma=1.)
(out / 'request.json').write_text(json.dumps(c, indent=2)); started = time.time(); print('START eval-mask run, GPU', gpu, flush=True)
with (out / 'log.txt').open('w') as log:
    p = subprocess.run([str(python), str(PROJECT / 'launch.py'), '--config', str(out / 'request.json')], cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
if p.returncode:
    print((out / 'log.txt').read_text()[-6000:], flush=True); raise SystemExit(1)
(out / 'DONE').write_text(str(time.time())); print('MASKS_DONE', round(time.time() - started), 'seconds', len(list((out / 'masks').glob('*.png'))), 'masks', flush=True)
