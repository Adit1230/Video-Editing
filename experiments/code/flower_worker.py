import os,json,subprocess,time,sys,argparse
from pathlib import Path
PROJECT=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));WORK=Path('/kaggle/working');RUNS=WORK/'flower_runs';RUNS.mkdir(exist_ok=True)
python=Path('/tmp/video_editing_runtime/modern_venv/bin/python')
CONFIGS={'baseline':('none',0.),'flow_latent':('flow_latent',.35),'keyframe':('keyframe',.35),'clean':('flow_clean',.35),'confident':('flow_confident',.35),'single_mid':('flow_single',.35)}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--gpu',default='0');ap.add_argument('--jobs',nargs='+',default=list(CONFIGS));ap.add_argument('--prepare',action='store_true');args=ap.parse_args();gpu=args.gpu
 env=os.environ.copy();env.update(PYTHONNOUSERSITE='1',TOKENIZERS_PARALLELISM='false',HF_HOME='/tmp/video_editing_runtime/huggingface',CUDA_VISIBLE_DEVICES=gpu,PYTHONUNBUFFERED='1',SAM2_BUILD_CUDA='0');env.pop('PYTHONPATH',None)
 for name in args.jobs:
  method,strength=CONFIGS[name];out=RUNS/name;out.mkdir(exist_ok=True)
  c=json.loads((PROJECT/'configs/improved_sd14.json').read_text())
  c.update(video_path='/kaggle/working/clips/flower.mp4',video_url='',clip_seconds=1.,start_frame=0,frame_stride=1,frames=8,size=512,steps=20,inversion_iterations=2,seed=0,source_prompt='a red flower bud on a green stem with purple-edged leaves, blurred garden background',target_prompt='a blue flower bud on a green stem with purple-edged leaves, blurred garden background',edit_words=['flower','bud'],mask_backend='grounded_sam2',mask_prompt='flower bud',self_replace=.7,cross_replace=.5,guidance=7.5,blend_dilate=1,self_attention_context='self_reference_previous',cache_path='/tmp/fz_motion_cache_'+gpu,mask_cache_path='/tmp/fz_mask_cache',keep_cache=True,reuse_cache=True,cache_keep_runs=2,attention_storage='stream',attention_heads=0,attention_max_queries=1024,attention_query_chunk=128,cache_reserve_gib=2.,stream_cache_gpu_gib=1.,stream_gpu_reserve_gib=5.,output_dir=str(out),reconstruct=False,runtime='modern',gaussian_strength=.35 if name=='gaussian_strong' else (.15 if name=='gaussian' else 0.),gaussian_sigma=1. if name=='gaussian_strong' else .65,gaussian_radius=1,motion_method=method,motion_strength=strength,motion_sigma=.65 if name=='flow_weak' else 1.)
  if name in ('confident','single_mid'):c.update(motion_flow_threshold=.5)
  if name=='single_mid':c.update(motion_start=.2,motion_end=.7)
  if args.prepare:c.update(mask_only=True,motion_method='none')
  request=out/('mask_request.json' if args.prepare else 'request.json');request.write_text(json.dumps(c,indent=2))
  started=time.time();print('START',name,'GPU',gpu,flush=True)
  with (out/('mask_log.txt' if args.prepare else 'log.txt')).open('w') as log:
   p=subprocess.run([str(python),str(PROJECT/'launch.py'),'--config',str(request)],cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT)
  if p.returncode:print((out/('mask_log.txt' if args.prepare else 'log.txt')).read_text()[-6000:],flush=True);raise RuntimeError(name)
  print('DONE',name,round(time.time()-started),'seconds',flush=True)
  if not args.prepare:(out/'DONE').write_text(str(time.time()))
 print('WORKER_COMPLETE',flush=True)
if __name__=='__main__':main()
