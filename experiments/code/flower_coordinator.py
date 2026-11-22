import os,subprocess,sys,time
from pathlib import Path
W=Path('/kaggle/working');python=Path('/tmp/video_editing_runtime/modern_venv/bin/python');P=Path(os.environ.get('FZ_CODE','/tmp/fz_code'))
env=os.environ.copy();env.update(PYTHONNOUSERSITE='1',HF_HOME='/tmp/video_editing_runtime/huggingface',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1');env.pop('PYTHONPATH',None)
workers=[]
for gpu,jobs in [('0',['baseline','flow_latent','keyframe']),('1',['clean','confident','single_mid'])]:
 log=(W/f'flower_gpu{gpu}.log').open('w');p=subprocess.Popen([sys.executable,str(W/'flower_worker.py'),'--gpu',gpu,'--jobs',*jobs],stdout=log,stderr=subprocess.STDOUT);workers.append(p)
while any(p.poll() is None for p in workers):time.sleep(5)
assert all(p.returncode==0 for p in workers), [(p.pid,p.returncode) for p in workers]
runs=[str(W/'flower_runs'/name) for name in ['baseline','flow_latent','keyframe','clean','confident','single_mid']]
for mod in ('metrics','temporal_metrics'):
 subprocess.run([str(python),str(P/(mod+'.py')),*runs,'--output',str(W/('flower_'+mod+'.json'))],cwd=P,env=env,check=True)
subprocess.run([sys.executable,str(W/'flower_report.py')],check=True)
print('MOTION_COMPLETE',flush=True)
