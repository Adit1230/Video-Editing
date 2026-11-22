import os,sys,subprocess,time,zipfile,json
from pathlib import Path
W=Path('/kaggle/working');P=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));py='/tmp/video_editing_runtime/modern_venv/bin/python'
zipfile.ZipFile(W/'repo_head.zip').extractall(W/'repo_head_snapshot')
subprocess.run([sys.executable,str(W/'dense_bear_worker.py'),'--frames','16','--prepare','--jobs','baseline'],check=True)
workers=[]
assignments=[[("baseline",16),("flow_latent",16),("keyframe",16),("clean",16),("confident",16)],[("repo_head",16),("single_mid",16),("clean_early8",16),("confident_early12",16),("repo_head",8),("baseline",8)]]
for gpu,jobs in enumerate(assignments):
 code='import subprocess,sys\n'
 for name,n in jobs:code+=f'subprocess.run([sys.executable,{str(W/"dense_bear_worker.py")!r},"--gpu",{str(gpu)!r},"--frames",{str(n)!r},"--jobs",{name!r}],check=True)\n'
 (W/f'dense_bear_gpu{gpu}.py').write_text(code);log=(W/f'dense_bear_gpu{gpu}.log').open('w');workers.append(subprocess.Popen([sys.executable,str(W/f'dense_bear_gpu{gpu}.py')],stdout=log,stderr=subprocess.STDOUT))
while any(p.poll() is None for p in workers):time.sleep(5)
assert all(p.returncode==0 for p in workers),[p.returncode for p in workers]
for n in (8,16):
 runs=sorted(p for p in (W/'dense_bear_runs').glob(f'*__{n:02d}') if (p/'DONE').exists())
 for module in ('metrics','temporal_metrics'):
  env=os.environ.copy();env.update(HF_HOME='/tmp/video_editing_runtime/huggingface',CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1');env.pop('PYTHONPATH',None)
  subprocess.run([py,str(P/(module+'.py')),*map(str,runs),'--output',str(W/f'dense_bear_{n}_{module}.json')],cwd=P,env=env,check=True)
subprocess.run([sys.executable,str(W/'dense_bear_report.py')],check=True)
print('DENSE_COMPLETE',flush=True)
