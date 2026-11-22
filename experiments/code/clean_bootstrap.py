import os,sys,subprocess,shutil
from pathlib import Path
W=Path('/kaggle/working');P=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));py='/tmp/video_editing_runtime/modern_venv/bin/python'
source=next(p.parent for p in Path('/kaggle/input').rglob('launch.py') if (p.parent/'motion_consistency.py').exists())
shutil.copytree(source,P,dirs_exist_ok=True)
for name in ('clean_worker.py','clean_coordinator.py','clean_report.py','clean_mosaic.py','clean_detail.py'):
 shutil.copy(source.parent/'experiments'/name,W/name)
env=os.environ.copy();env.update(HF_HOME='/tmp/video_editing_runtime/huggingface',PYTHONNOUSERSITE='1',CUDA_VISIBLE_DEVICES='0');env.pop('PYTHONPATH',None)
subprocess.run([py,'-m','unittest','test_motion_consistency','test_temporal_blend','test_temporal_context','test_options','test_improvements','test_inversion','test_cache_manager'],cwd=P,env=env,check=True)
subprocess.run([sys.executable,str(W/'clean_worker.py'),'--prepare','--jobs','baseline'],check=True)
subprocess.run([sys.executable,str(W/'clean_coordinator.py')],check=True)
print('CLEAN_COMPLETE',flush=True)
