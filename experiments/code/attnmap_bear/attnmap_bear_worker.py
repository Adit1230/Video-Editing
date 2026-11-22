import os,json,subprocess,time,sys,argparse
from pathlib import Path
PROJECT=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));WORK=Path('/kaggle/working');RUNS=WORK/'attnmap_runs';RUNS.mkdir(exist_ok=True)
python=Path('/tmp/video_editing_runtime/modern_venv/bin/python')
# name: (motion_method, strength, extra config). Strength 0.35 reference points already exist in attnmap_runs
# (clean__16, confident__16, flow_latent__16 use identical settings, frames and seed) and are reused, not rerun.
J=lambda m,s,**k:(m,s,k)
CONFIGS={
 # references (same settings as the earlier 16-frame bear study; rerun on this session for a fair comparison)
 'baseline':J('none',0.),'clean':J('flow_clean',.35),'confident':J('flow_confident',.35,motion_flow_threshold=.5),
 'tokenflow_k4':J('tokenflow',1.,motion_key_interval=4),
 # flow-warped attention-probability blending. A_t(i,j) <- A_t(i,j) + lam*(A_t'(u(i),u(j)) - A_t(i,j)) (self), A_t'(u(i),k) (cross)
 'attn_cross_s50':J('flow_attnmap',.5,motion_attnmap='cross',motion_flow_threshold=1.),'attn_cross_s100':J('flow_attnmap',1.,motion_attnmap='cross',motion_flow_threshold=1.),
 'attn_self_s35':J('flow_attnmap',.35,motion_attnmap='self',motion_flow_threshold=1.),'attn_self_s60':J('flow_attnmap',.6,motion_attnmap='self',motion_flow_threshold=1.),
 'attn_self_s100':J('flow_attnmap',1.,motion_attnmap='self',motion_flow_threshold=1.),
 'attn_both_s60':J('flow_attnmap',.6,motion_attnmap='both',motion_flow_threshold=1.),'attn_both_s100':J('flow_attnmap',1.,motion_attnmap='both',motion_flow_threshold=1.),
}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--gpu',default='0');ap.add_argument('--jobs',nargs='+',default=list(CONFIGS));ap.add_argument('--frames',type=int,default=16);ap.add_argument('--prepare',action='store_true');args=ap.parse_args();gpu=args.gpu
 env=os.environ.copy();env.update(PYTHONNOUSERSITE='1',TOKENIZERS_PARALLELISM='false',HF_HOME='/tmp/video_editing_runtime/huggingface',CUDA_VISIBLE_DEVICES=gpu,PYTHONUNBUFFERED='1',SAM2_BUILD_CUDA='0');env.pop('PYTHONPATH',None)
 for name in args.jobs:
  method,strength,extra=CONFIGS[name];out=RUNS/f'{name}__{args.frames:02d}'
  if (out/'DONE').exists() and not args.prepare:print('SKIP',name,flush=True);continue
  out.mkdir(exist_ok=True)
  c=json.loads((PROJECT/'configs/improved_sd14.json').read_text())
  c.update(video_path='/kaggle/working/clips/bear_dense.mp4',video_url='',clip_seconds=1.67,start_frame=0,frame_stride=1,frames=args.frames,size=512,steps=20,inversion_iterations=2,seed=0,source_prompt='a brown bear walking on the rock against a wall',target_prompt='a tiger walking on the rock against a wall',edit_words=['bear'],mask_backend='grounded_sam2',mask_prompt='bear',self_replace=.4,cross_replace=.3,guidance=7.5,blend_dilate=2,self_attention_context='self_reference_previous',cache_path='/tmp/fz_motion_cache_'+gpu,mask_cache_path='/tmp/fz_mask_cache',keep_cache=True,reuse_cache=True,cache_keep_runs=2,attention_storage='stream',attention_heads=0,attention_max_queries=1024,attention_query_chunk=128,cache_reserve_gib=2.,stream_cache_gpu_gib=1.,stream_gpu_reserve_gib=5.,output_dir=str(out),reconstruct=False,runtime='modern',gaussian_strength=0.,gaussian_sigma=.65,gaussian_radius=1,motion_method=method,motion_strength=strength,motion_sigma=1.)
  c.update(extra)
  if args.prepare:c.update(mask_only=True,motion_method='none')
  request=out/('mask_request.json' if args.prepare else 'request.json');request.write_text(json.dumps(c,indent=2))
  started=time.time();print('START',name,args.frames,'GPU',gpu,flush=True)
  with (out/('mask_log.txt' if args.prepare else 'log.txt')).open('w') as log:
   p=subprocess.run([str(python),str(PROJECT/'launch.py'),'--config',str(request)],cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT)
  if p.returncode:print((out/('mask_log.txt' if args.prepare else 'log.txt')).read_text()[-6000:],flush=True);raise RuntimeError(name)
  print('DONE',name,args.frames,round(time.time()-started),'seconds',flush=True)
  if not args.prepare:(out/'DONE').write_text(str(time.time()))
 print('WORKER_COMPLETE',flush=True)
if __name__=='__main__':main()
