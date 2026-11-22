"""Prompt-generation comparison with the CLEAN REPO-HEAD editing method (runs on the Kaggle machine).

Editing method = the repo head's own settings (edit_profile 'original': self_replace .5, cross_replace .3, no negative-prompt inversion,
no latent blend, no blend dilate/feather, mask from the SOURCE cross-attention of `edit_words`, fixed-point inversion, 2 iterations,
zero temporal bias, sparse_least_channel 640) with ONE change: self_attention_context = 'self_reference_previous'
(self + reference + previous frame). That option exists only in the working tree (HEAD 9cdf147 has no such option), so the working-tree
code is used with every other new option left at its off default.
NOT applied: Grounded-SAM 2 masks, mask latent blending, blend dilation, improved profile, negative-prompt inversion, motion/flow methods,
Gaussian blending, TokenFlow, attention-map blending, early-step restriction, clean correction, source-trajectory/Anderson changes.
Shared with the earlier experiments (infrastructure / protocol, not techniques): SD1.4, 16 native frames, 512 px, 20 steps, seed 0, guidance 7.5,
stream attention storage with all heads.

edit_words (the mask words) come from each prompt generator, so a bad generator also gets a bad mask, which is the real pipeline.
Naive empty-source runs are not included: the repo head rejects an empty source prompt and enabling it would be a code change.

Usage:  python prompt_gen_head_worker.py --check                       (validate configs, print non-default technique keys, no GPU)
        python prompt_gen_head_worker.py --gpu 0 --jobs h0_... h3_vlm
"""
import os, json, subprocess, time, sys, argparse, re
from pathlib import Path
PROJECT = Path(os.environ.get('FZ_CODE','/tmp/fz_code')); WORK = Path('/kaggle/working'); RUNS = WORK / 'head_runs'
python = Path('/tmp/video_editing_runtime/modern_venv/bin/python')
SOURCE_HAND = 'a brown bear walking on the rock against a wall'
TARGET_HAND = 'a tiger walking on the rock against a wall'
JOBS = ['h0_reference_hand_written', 'h3_vlm', 'h3b_vlm_per_frame', 'h4_regex']


def generated(name):
    return json.loads((WORK / name).read_text())


def words_in(prompt, words):
    """Mask words must occur in the source prompt (the repo head tokenises edit_words against it)."""
    have = set(re.findall(r"[a-z0-9']+", prompt.lower()))
    out = []
    for w in words:
        if w.lower() in have and w.lower() not in out:
            out.append(w.lower())
    return out


def prompts(name):
    if name == 'h0_reference_hand_written':
        return dict(source_prompt=SOURCE_HAND, target_prompt=TARGET_HAND, edit_words=['bear'])
    d = generated({'h3_vlm': 'vlm_v2_prompts.json', 'h3b_vlm_per_frame': 'vlm_v2_perframe_prompts.json', 'h4_regex': 'regex_v2_prompts.json'}[name])
    return dict(source_prompt=d['source_prompt'], target_prompt=d['target_prompt'], edit_words=words_in(d['source_prompt'], d['mask_words']['source']))


def build(name, gpu, out):
    c = json.loads((PROJECT / 'configs/original.json').read_text())      # repo-head 'original' profile defaults
    c.update(prompts(name))
    c.update(video_path='/kaggle/working/clips/bear_dense.mp4', video_url='', clip_seconds=1.67, start_frame=0, frame_stride=1, frames=16, size=512,
             steps=20, seed=0, guidance=7.5, mask_backend='attention', mask_prompt=' '.join(c['edit_words']) or 'bear',
             self_attention_context='self_reference_previous', runtime='modern',
             cache_path='/tmp/fz_head_cache_' + gpu, keep_cache=True, reuse_cache=True, cache_keep_runs=2,
             attention_storage='stream', attention_heads=0, attention_max_queries=1024, attention_query_chunk=128,
             cache_reserve_gib=2., stream_cache_gpu_gib=1., stream_gpu_reserve_gib=5., output_dir=str(out), reconstruct=False)
    return c


TECHNIQUE_KEYS = ('edit_profile', 'self_replace', 'cross_replace', 'negative_prompt_inversion', 'mask_latent_blend', 'blend_dilate', 'blend_feather',
                  'sparse_least_channel', 'zero_temporal_bias', 'mask_backend', 'inversion_method', 'inversion_iterations', 'inversion_anderson',
                  'source_trajectory', 'self_attention_context', 'motion_method', 'gaussian_strength', 'attnmap_kind', 'tokenflow_strength',
                  'negative_prompt', 'mask_threshold', 'blend_threshold', 'guidance')


def check(jobs):
    sys.path.insert(0, str(PROJECT))
    from options import normalized_config, validate_options
    for name in jobs:
        c = normalized_config(build(name, '0', RUNS / name))
        validate_options(c)
        print(name, '| source:', repr(c['source_prompt']), '| target:', repr(c['target_prompt']), '| edit_words:', c['edit_words'])
        print('   ', {k: c.get(k) for k in TECHNIQUE_KEYS})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gpu', default='0'); ap.add_argument('--jobs', nargs='+', default=JOBS)
    ap.add_argument('--check', action='store_true'); args = ap.parse_args(); gpu = args.gpu
    if args.check:
        check(args.jobs); return
    RUNS.mkdir(exist_ok=True)
    env = os.environ.copy(); env.update(PYTHONNOUSERSITE='1', TOKENIZERS_PARALLELISM='false', HF_HOME='/tmp/video_editing_runtime/huggingface', CUDA_VISIBLE_DEVICES=gpu,
                                        PYTHONUNBUFFERED='1', SAM2_BUILD_CUDA='0'); env.pop('PYTHONPATH', None)
    for name in args.jobs:
        out = RUNS / f'{name}__16'
        if (out / 'DONE').exists():
            print('SKIP', name, flush=True); continue
        out.mkdir(exist_ok=True)
        c = build(name, gpu, out); request = out / 'request.json'; request.write_text(json.dumps(c, indent=2))
        started = time.time(); print('START', name, 'GPU', gpu, 'edit_words', c['edit_words'], flush=True)
        with (out / 'log.txt').open('w') as log:
            p = subprocess.run([str(python), str(PROJECT / 'launch.py'), '--config', str(request)], cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if p.returncode:
            print((out / 'log.txt').read_text()[-6000:], flush=True); raise RuntimeError(name)
        print('DONE', name, round(time.time() - started), 'seconds', flush=True)
        (out / 'DONE').write_text(str(time.time()))
    print('WORKER_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
