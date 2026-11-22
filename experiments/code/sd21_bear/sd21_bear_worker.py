import os,json,subprocess,time,sys,argparse
from pathlib import Path
PROJECT=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));WORK=Path('/kaggle/working');RUNS=WORK/'sd21_runs';RUNS.mkdir(exist_ok=True)
python=Path('/tmp/video_editing_runtime/modern_venv/bin/python')
# name: (motion_method, strength, extra config). Strength 0.35 reference points already exist in sd21_runs
# (clean__16, confident__16, flow_latent__16 use identical settings, frames and seed) and are reused, not rerun.
J=lambda m,s,**k:(m,s,k)
A=dict(attnmap_kind='both',attnmap_strength=1.)    # flow-warped self+cross attention-map blending, lambda 1
TF=dict(tokenflow_strength=1.,motion_key_interval=4)   # TokenFlow-style propagation, keys every 4 frames
CONFIGS={
 # references
 'baseline':J('none',0.),'repo_head':J('none',0.),    # repo_head = unmodified commit 9cdf147, always kept as a reference
 # best performing on SD1.4
 'tokenflow_attn':J('none',0.,**TF,**A),'tokenflow':J('none',0.,**TF),'attn_both':J('none',0.,**A),
 'confident35':J('flow_confident',.35,motion_flow_threshold=.5),'clean35':J('flow_clean',.35),
 'clean35e80_attn':J('flow_clean',.35,motion_end=.8,**A),
 # diverse mechanisms
 'gaussian_narrow':J('none',0.,gaussian_strength=.15,gaussian_sigma=.65,gaussian_radius=1),
 'flow_latent25':J('flow_latent',.25),'keyframe35':J('keyframe',.35),
 'single_mid':J('flow_single',.35,motion_start=.2,motion_end=.7,motion_flow_threshold=.5),
 'tokenflow_k8_s60':J('none',0.,tokenflow_strength=.6,motion_key_interval=8),
 # native video model baseline: CogVideoX-2B with its own config defaults (17 frames = 4k+1, 320 px, 25 steps, 3 inversion iterations)
 'cogvideox_baseline':J('none',0.),
 # diagnostics: same as the baselines but also decode and save the source reconstruction
 'cogvideox_recon':J('none',0.),'sd21_recon':J('none',0.,reconstruct=True),
 'ctx_self_reference':J('none',0.,self_attention_context='self_reference'),
 'ctx_self_reference_previous_next':J('none',0.,self_attention_context='self_reference_previous_next'),
}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--gpu',default='0');ap.add_argument('--jobs',nargs='+',default=list(CONFIGS));ap.add_argument('--frames',type=int,default=16);ap.add_argument('--prepare',action='store_true');args=ap.parse_args();gpu=args.gpu
 env=os.environ.copy();env.update(PYTHONNOUSERSITE='1',TOKENIZERS_PARALLELISM='false',HF_HOME='/tmp/video_editing_runtime/huggingface',CUDA_VISIBLE_DEVICES=gpu,PYTHONUNBUFFERED='1',SAM2_BUILD_CUDA='0');env.pop('PYTHONPATH',None)
 for name in args.jobs:
  method,strength,extra=CONFIGS[name];nframes=17 if name.startswith('cogvideox') else args.frames;out=RUNS/f'{name}__{nframes:02d}'
  if (out/'DONE').exists() and not args.prepare:print('SKIP',name,flush=True);continue
  out.mkdir(exist_ok=True)
  c=json.loads((PROJECT/'configs/improved_sd21.json').read_text())
  c.update(video_path='/kaggle/working/clips/bear_dense.mp4',video_url='',clip_seconds=1.67,start_frame=0,frame_stride=1,frames=args.frames,size=512,steps=20,inversion_iterations=2,seed=0,source_prompt='a brown bear walking on the rock against a wall',target_prompt='a tiger walking on the rock against a wall',edit_words=['bear'],mask_backend='grounded_sam2',mask_prompt='bear',self_replace=.4,cross_replace=.3,guidance=7.5,blend_dilate=2,self_attention_context='self_reference_previous',cache_path='/tmp/fz_motion_cache_'+gpu,mask_cache_path='/tmp/fz_mask_cache',keep_cache=True,reuse_cache=True,cache_keep_runs=2,attention_storage='stream',attention_heads=0,attention_max_queries=1024,attention_query_chunk=128,cache_reserve_gib=2.,stream_cache_gpu_gib=1.,stream_gpu_reserve_gib=5.,output_dir=str(out),reconstruct=False,runtime='modern',gaussian_strength=0.,gaussian_sigma=.65,gaussian_radius=1,motion_method=method,motion_strength=strength,motion_sigma=1.)
  c.update(extra)
  if name.startswith('cogvideox'):
   c=json.loads((PROJECT/'configs/improved_cogvideox_2b.json').read_text())
   c.update(video_path='/kaggle/working/clips/bear_dense.mp4',video_url='',clip_seconds=1.67,start_frame=0,frame_stride=1,frames=17,seed=0,
    source_prompt='a brown bear walking on the rock against a wall',target_prompt='a tiger walking on the rock against a wall',edit_words=['bear'],
    mask_backend='grounded_sam2',mask_prompt='bear',self_replace=.4,cross_replace=.3,blend_dilate=2,cache_path='/tmp/fz_motion_cache_'+gpu,
    mask_cache_path='/tmp/fz_mask_cache',output_dir=str(out),reconstruct=(name=='cogvideox_recon'))
  project=Path('/kaggle/working/repo_head_snapshot/code') if name=='repo_head' else PROJECT
  if name=='repo_head':c.update(self_attention_context='legacy_reference')
  if args.prepare:c.update(mask_only=True,motion_method='none')
  request=out/('mask_request.json' if args.prepare else 'request.json');request.write_text(json.dumps(c,indent=2))
  started=time.time();print('START',name,nframes,'GPU',gpu,flush=True)
  with (out/('mask_log.txt' if args.prepare else 'log.txt')).open('w') as log:
   p=subprocess.run([str(python),str(project/'launch.py'),'--config',str(request)],cwd=project,env=env,stdout=log,stderr=subprocess.STDOUT)
  if p.returncode:print((out/('mask_log.txt' if args.prepare else 'log.txt')).read_text()[-6000:],flush=True);raise RuntimeError(name)
  print('DONE',name,nframes,round(time.time()-started),'seconds',flush=True)
  if not args.prepare:(out/'DONE').write_text(str(time.time()))
 print('WORKER_COMPLETE',flush=True)
if __name__=='__main__':main()
