import os,json,subprocess,time,sys,argparse
from pathlib import Path
PROJECT=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));WORK=Path('/kaggle/working');RUNS=WORK/'improve_runs';RUNS.mkdir(exist_ok=True)
python=Path('/tmp/video_editing_runtime/modern_venv/bin/python')
# name: (motion_method, strength, extra config). Strength 0.35 reference points already exist in improve_runs
# (clean__16, confident__16, flow_latent__16 use identical settings, frames and seed) and are reused, not rerun.
J=lambda m,s,**k:(m,s,k)
CONFIGS={
 # 1. strength sweeps
 'clean_s15':J('flow_clean',.15),'clean_s25':J('flow_clean',.25),'clean_s50':J('flow_clean',.5),
 'confident_s50':J('flow_confident',.5,motion_flow_threshold=.5),'confident_s70':J('flow_confident',.7,motion_flow_threshold=.5),'confident_s100':J('flow_confident',1.,motion_flow_threshold=.5),
 'flow_latent_s15':J('flow_latent',.15),'flow_latent_s25':J('flow_latent',.25),
 # schedules: leave the last denoising steps uncorrected (motion_end is a fraction of the schedule)
 'clean_end80':J('flow_clean',.35,motion_end=.8),'clean_end60':J('flow_clean',.35,motion_end=.6),
 # 2. soft per-pixel confidence
 'soft_s35':J('flow_soft',.35,motion_flow_threshold=1.),'soft_s60':J('flow_soft',.6,motion_flow_threshold=1.),'soft_s100':J('flow_soft',1.,motion_flow_threshold=1.),
 'soft_s60_end80':J('flow_soft',.6,motion_flow_threshold=1.,motion_end=.8),
 # 4. TokenFlow-style propagation of self-attention outputs
 'tokenflow_k4':J('tokenflow',1.,motion_key_interval=4),'tokenflow_k4_s60':J('tokenflow',.6,motion_key_interval=4),
 'tokenflow_k4_e50':J('tokenflow',1.,motion_key_interval=4,motion_end=.5),'tokenflow_k8':J('tokenflow',1.,motion_key_interval=8),
}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--gpu',default='0');ap.add_argument('--jobs',nargs='+',default=list(CONFIGS));ap.add_argument('--frames',type=int,default=16);args=ap.parse_args();gpu=args.gpu
 env=os.environ.copy();env.update(PYTHONNOUSERSITE='1',TOKENIZERS_PARALLELISM='false',HF_HOME='/tmp/video_editing_runtime/huggingface',CUDA_VISIBLE_DEVICES=gpu,PYTHONUNBUFFERED='1',SAM2_BUILD_CUDA='0');env.pop('PYTHONPATH',None)
 for name in args.jobs:
  method,strength,extra=CONFIGS[name];out=RUNS/f'{name}__{args.frames:02d}'
  if (out/'DONE').exists():print('SKIP',name,flush=True);continue
  out.mkdir(exist_ok=True)
  c=json.loads((PROJECT/'configs/improved_sd14.json').read_text())
  c.update(video_path='/kaggle/working/clips/bear_dense.mp4',video_url='',clip_seconds=1.67,start_frame=0,frame_stride=1,frames=args.frames,size=512,steps=20,inversion_iterations=2,seed=0,source_prompt='a brown bear walking on the rock against a wall',target_prompt='a tiger walking on the rock against a wall',edit_words=['bear'],mask_backend='grounded_sam2',mask_prompt='bear',self_replace=.4,cross_replace=.3,guidance=7.5,blend_dilate=2,self_attention_context='self_reference_previous',cache_path='/tmp/fz_motion_cache_'+gpu,mask_cache_path='/tmp/fz_mask_cache',keep_cache=True,reuse_cache=True,cache_keep_runs=2,attention_storage='stream',attention_heads=0,attention_max_queries=1024,attention_query_chunk=128,cache_reserve_gib=2.,stream_cache_gpu_gib=1.,stream_gpu_reserve_gib=5.,output_dir=str(out),reconstruct=False,runtime='modern',gaussian_strength=0.,gaussian_sigma=.65,gaussian_radius=1,motion_method=method,motion_strength=strength,motion_sigma=1.)
  c.update(extra)
  request=out/'request.json';request.write_text(json.dumps(c,indent=2))
  started=time.time();print('START',name,args.frames,'GPU',gpu,flush=True)
  with (out/'log.txt').open('w') as log:
   p=subprocess.run([str(python),str(PROJECT/'launch.py'),'--config',str(request)],cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT)
  if p.returncode:print((out/'log.txt').read_text()[-6000:],flush=True);raise RuntimeError(name)
  print('DONE',name,args.frames,round(time.time()-started),'seconds',flush=True)
  (out/'DONE').write_text(str(time.time()))
 print('WORKER_COMPLETE',flush=True)
if __name__=='__main__':main()
