import os,json,subprocess,time,sys
from pathlib import Path
PROJECT=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));WORK=Path('/kaggle/working');RUNS=WORK/'gaussian_runs';RUNS.mkdir(exist_ok=True)
python=Path('/tmp/video_editing_runtime/modern_venv/bin/python')
ENV=os.environ.copy();ENV.update(PYTHONNOUSERSITE='1',TOKENIZERS_PARALLELISM='false',HF_HOME='/tmp/video_editing_runtime/huggingface',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1',SAM2_BUILD_CUDA='0');ENV.pop('PYTHONPATH',None)
subprocess.run([str(python),'-m','unittest','test_temporal_blend','test_temporal_context','test_options','test_improvements','test_inversion','test_cache_manager'],cwd=PROJECT,env=ENV,check=True)
configs=[('baseline',0.,1.,1,0.,1.),('narrow_weak',.15,.65,1,0.,1.),('medium_weak',.15,1.,1,0.,1.),('medium_strong',.35,1.,1,0.,1.),('wide_weak',.15,1.,2,0.,1.),('medium_early',.35,1.,1,0.,.6)]
completed=[]
for name,strength,sigma,radius,start,end in configs:
 out=RUNS/name;out.mkdir(exist_ok=True)
 c=json.loads((PROJECT/'configs/improved_sd14.json').read_text())
 c.update(video_path='/kaggle/working/clips/bear.mp4',video_url='',clip_seconds=1.,start_frame=0,frame_stride=1,frames=8,size=512,steps=20,inversion_iterations=2,seed=0,source_prompt='a brown bear walking on the rock against a wall',target_prompt='a tiger walking on the rock against a wall',edit_words=['bear'],mask_backend='grounded_sam2',mask_prompt='bear',self_replace=.4,cross_replace=.3,guidance=7.5,blend_dilate=2,self_attention_context='self_reference_previous',cache_path='/tmp/fz_gaussian_cache',mask_cache_path='/tmp/fz_mask_cache',keep_cache=True,reuse_cache=True,cache_keep_runs=2,attention_storage='stream',attention_heads=0,attention_max_queries=1024,attention_query_chunk=128,cache_reserve_gib=2.,stream_cache_gpu_gib=1.,stream_gpu_reserve_gib=5.,output_dir=str(out),reconstruct=False,runtime='modern',gaussian_strength=strength,gaussian_sigma=sigma,gaussian_radius=radius,gaussian_start=start,gaussian_end=end)
 (out/'request.json').write_text(json.dumps(c,indent=2));t=time.time();print('START',name,flush=True)
 with (out/'log.txt').open('w') as log:p=subprocess.run([str(python),str(PROJECT/'launch.py'),'--config',str(out/'request.json')],cwd=PROJECT,env=ENV,stdout=log,stderr=subprocess.STDOUT)
 if p.returncode:print((out/'log.txt').read_text()[-6000:],flush=True);raise RuntimeError(name)
 completed.append(str(out));print('DONE',name,round(time.time()-t),flush=True)
 (WORK/'gaussian_progress.json').write_text(json.dumps(completed))
for mod in ('metrics','temporal_metrics'):
 p=subprocess.run([str(python),str(PROJECT/(mod+'.py')),*completed,'--output',str(WORK/('gaussian_'+mod+'.json'))],cwd=PROJECT,env=ENV,check=True)
print('GAUSSIAN_COMPLETE',flush=True)
subprocess.run([sys.executable,str(WORK/'gaussian_report.py')],check=True)
