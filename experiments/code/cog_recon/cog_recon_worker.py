"""CogVideoX reconstruction experiments (bear clip, 17 frames, 320 px).

Every job is a 'null edit': target prompt == source prompt, no masks, no latent blending. The source-path reconstruction
(reconstruction_frames/) and the edit-path output (edited_frames/) are both saved so each can be compared with the source.
Inversion and the source-path denoise share one function (source prediction: source prompt, guidance 1, no negative prompt), so
their conditioning is identical by construction; the edit path is made to match it (guidance 1, or negative prompt = source prompt).
"""
import os,json,subprocess,time,sys,argparse
from pathlib import Path
PROJECT=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));RUNS=Path('/kaggle/working/cog_recon_runs');RUNS.mkdir(exist_ok=True)
python=Path('/tmp/video_editing_runtime/modern_venv/bin/python')
SRC='a brown bear walking on the rock against a wall'
NULL=dict(source_prompt=SRC,target_prompt=SRC,edit_words=[],mask_backend='attention',mask_latent_blend=False,guidance=1.,negative_prompt_inversion=False,
          self_replace=0.,cross_replace=0.,reconstruct=True,blend_dilate=0)
ALL_BLOCKS=list(range(30))
CONFIGS={
 # stage 1: does inversion accuracy (fixed-point iterations, steps) fix the reconstruction? plain reconstruction, no fusion at all
 # convergence traces: relative update size of every fixed-point iteration, per inversion step (inversion_trace.json)
 'trace_it8':dict(NULL,inversion_iterations=8,inversion_trace=True),'trace_it8_r05':dict(NULL,inversion_iterations=8,inversion_relaxation=.5,inversion_trace=True),
 # fp32 denoiser: is the reconstruction limited by fp16 rounding? (text encoder and VAE unchanged)
 'plain_fp32_it3':dict(NULL,transformer_dtype='float32',inversion_iterations=3),
 'plain_fp32_it4_r05':dict(NULL,transformer_dtype='float32',inversion_iterations=4,inversion_relaxation=.5),
 # attention hook disabled entirely: inversion and replay then use the identical stock attention path
 'plain_noattn_it3':dict(NULL,cache_attention=False,inversion_iterations=3),
 # drift of the replay from the inversion path, per noise level (inversion_trace.json -> replay_deviation)
 'trace_it3':dict(NULL,inversion_iterations=3,inversion_trace=True),'trace_it3_r05':dict(NULL,inversion_iterations=3,inversion_relaxation=.5,inversion_trace=True),
 # converge the inversion: heavily damped fixed-point iteration with many iterations
 'plain_it16_r05':dict(NULL,inversion_iterations=16,inversion_relaxation=.5,inversion_trace=True),
 'plain_it12_r07':dict(NULL,inversion_iterations=12,inversion_relaxation=.7,inversion_trace=True),
 # Anderson-accelerated fixed-point inversion (mixes the last m residuals)
 'anderson4_it8':dict(NULL,inversion_iterations=8,inversion_anderson=4,inversion_trace=True),
 'anderson4_it8_r05':dict(NULL,inversion_iterations=8,inversion_anderson=4,inversion_relaxation=.5,inversion_trace=True),
 'plain_it1':dict(NULL,inversion_iterations=1),'plain_it2':dict(NULL,inversion_iterations=2),
 'plain_it8':dict(NULL,inversion_iterations=8),'plain_it16':dict(NULL,inversion_iterations=16),'plain_s50_it4':dict(NULL,steps=50,inversion_iterations=4),
}
def add_versions(extra_base):
    """Stage 2 versions on top of the chosen inversion settings (extra_base)."""
    fuse=dict(NULL,**extra_base,self_replace=1.,cross_replace=1.)   # NULL carries the bear prompts, no masks, no latent blending, guidance 1
    CONFIGS.update({
     'v1_plain':dict(NULL,**extra_base),
     'v2_attn_blend':dict(fuse),                                                   # source attention blended in at every step, guidance 1, no masks
     'v3_repo_edit_null':dict(NULL,**extra_base,guidance=7.5,negative_prompt_inversion=True,self_replace=.4,cross_replace=.3),  # repo edit settings, target == source
     'v3b_repo_fractions_g1':dict(NULL,**extra_base,self_replace=.4,cross_replace=.3),   # as v3 but guidance 1 (no classifier-free guidance): isolates the effect of CFG
     'v5_replay_control':dict(NULL,source_trajectory='replay',self_replace=1.,cross_replace=1.,attention_layers=ALL_BLOCKS),   # control for v5: same fusion, old replay source path
     'v4_all_rows':dict(fuse,attention_max_queries=17*20*20),                      # rows requested explicitly
     'v5_all_blocks_all_rows':dict(fuse,attention_layers=ALL_BLOCKS),              # every block, every row
    })
if os.environ.get('COG_BASE'):add_versions(json.loads(os.environ['COG_BASE']))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--gpu',default='0');ap.add_argument('--jobs',nargs='+',default=list(CONFIGS));args=ap.parse_args();gpu=args.gpu
    env=os.environ.copy();env.update(PYTHONNOUSERSITE='1',TOKENIZERS_PARALLELISM='false',HF_HOME='/tmp/video_editing_runtime/huggingface',CUDA_VISIBLE_DEVICES=gpu,PYTHONUNBUFFERED='1',SAM2_BUILD_CUDA='0');env.pop('PYTHONPATH',None)
    for name in args.jobs:
        out=RUNS/f'{name}__17'
        if (out/'DONE').exists():print('SKIP',name,flush=True);continue
        out.mkdir(exist_ok=True)
        c=json.loads((PROJECT/'configs/improved_cogvideox_2b.json').read_text())
        c.update(video_path='/kaggle/working/clips/bear_dense.mp4',video_url='',clip_seconds=1.67,start_frame=0,frame_stride=1,frames=17,seed=0,
                 cache_path='/tmp/fz_motion_cache_'+gpu,mask_cache_path='/tmp/fz_mask_cache',output_dir=str(out))
        c.update(CONFIGS[name])
        (out/'request.json').write_text(json.dumps(c,indent=2))
        started=time.time();print('START',name,'GPU',gpu,flush=True)
        with (out/'log.txt').open('w') as log:
            p=subprocess.run([str(python),str(PROJECT/'launch.py'),'--config',str(out/'request.json')],cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:print((out/'log.txt').read_text()[-4000:],flush=True);raise RuntimeError(name)
        print('DONE',name,round(time.time()-started),'seconds',flush=True);(out/'DONE').write_text(str(time.time()))
    print('WORKER_COMPLETE',flush=True)
if __name__=='__main__':main()
