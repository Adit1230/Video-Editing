import os,sys,json,subprocess,time
from pathlib import Path
W=Path('/kaggle/working');P=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));py='/tmp/video_editing_runtime/modern_venv/bin/python'
env=os.environ.copy();env.update(HF_HOME='/tmp/video_editing_runtime/huggingface',PYTHONNOUSERSITE='1',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1');env.pop('PYTHONPATH',None)
PAIRS={'bear':['clean','confident'],'fox':['clean','keyframe'],'flower':['clean','flow_latent']}
# Warm each shared mask before parallel use.
for clip in PAIRS:
 subprocess.run([sys.executable,str(W/'early_worker.py'),'--clip',clip,'--cutoff','0','--jobs','baseline','--prepare'],check=True)
workers=[]
for gpu in (0,1):
 jobs=[]
 for clip,methods in PAIRS.items():
  if gpu==(1 if clip=='fox' else 0):jobs.append((clip,'baseline',0))
  jobs.extend((clip,methods[gpu],n) for n in (4,8,12))
 script='import subprocess,sys\n'
 for clip,method,n in jobs:script+=f'subprocess.run([sys.executable,{str(W/"early_worker.py")!r},"--gpu",{str(gpu)!r},"--clip",{clip!r},"--cutoff",{str(n)!r},"--jobs",{method!r}],check=True)\n'
 (W/f'early_gpu{gpu}.py').write_text(script);log=(W/f'early_gpu{gpu}.log').open('w');workers.append(subprocess.Popen([sys.executable,str(W/f'early_gpu{gpu}.py')],stdout=log,stderr=subprocess.STDOUT))
while any(p.poll() is None for p in workers):time.sleep(5)
assert all(p.returncode==0 for p in workers),[p.returncode for p in workers]
for clip in PAIRS:
 runs=sorted((W/'early_runs').glob(clip+'__*'))
 runs=[p for p in runs if (p/'DONE').exists()]
 assert len(runs)==7,(clip,len(runs))
 for mod in ('metrics','temporal_metrics'):
  subprocess.run([py,str(P/(mod+'.py')),*map(str,runs),'--output',str(W/f'early_{clip}_{mod}.json')],cwd=P,env=env,check=True)
subprocess.run([sys.executable,str(W/'early_report.py')],check=True)
print('EARLY_COMPLETE',flush=True)
