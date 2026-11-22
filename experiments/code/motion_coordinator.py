import os,subprocess,sys,time
from pathlib import Path
W=Path('/kaggle/working');python=Path('/tmp/video_editing_runtime/modern_venv/bin/python');P=Path(os.environ.get('FZ_CODE','/tmp/fz_code'))
env=os.environ.copy();env.update(PYTHONNOUSERSITE='1',HF_HOME='/tmp/video_editing_runtime/huggingface',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1');env.pop('PYTHONPATH',None)
workers=[]
for gpu,jobs in [('0',['baseline','gaussian','gaussian_strong','flow_latent']),('1',['flow_attention','feature','keyframe','flow_weak'])]:
 log=(W/f'motion_gpu{gpu}.log').open('w');p=subprocess.Popen([sys.executable,str(W/'motion_worker.py'),'--gpu',gpu,'--jobs',*jobs],stdout=log,stderr=subprocess.STDOUT);workers.append(p)
while any(p.poll() is None for p in workers):time.sleep(5)
assert all(p.returncode==0 for p in workers), [(p.pid,p.returncode) for p in workers]
runs=[str(W/'motion_runs'/name) for name in ['baseline','gaussian','gaussian_strong','flow_weak','flow_latent','flow_attention','feature','keyframe']]
for mod in ('metrics','temporal_metrics'):
 subprocess.run([str(python),str(P/(mod+'.py')),*runs,'--output',str(W/('motion_'+mod+'.json'))],cwd=P,env=env,check=True)
subprocess.run([sys.executable,str(W/'motion_report.py')],check=True)
print('MOTION_COMPLETE',flush=True)
