import json,shutil,subprocess,os
from pathlib import Path
W=Path('/kaggle/working');P=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));py='/tmp/video_editing_runtime/modern_venv/bin/python';C=W/'dense_bear_common8';C.mkdir(exist_ok=True)
base=json.loads((W/'dense_bear_runs/baseline__08/run_report.json').read_text());indices=base['source_frame_indices'];audit={}
for run in sorted((W/'dense_bear_runs').iterdir()):
 if not (run/'DONE').exists():continue
 r=json.loads((run/'run_report.json').read_text());n=len(r['source_frame_indices']);select=list(range(0,16,2)) if n==16 else list(range(8))
 assert [r['source_frame_indices'][i] for i in select]==indices,(run.name,r['source_frame_indices'],indices)
 out=C/run.name;out.mkdir(exist_ok=True)
 for folder in ('source_frames','edited_frames','masks'):
  dest=out/folder;dest.mkdir(exist_ok=True);files=sorted((run/folder).glob('*.png'));assert len(files)==n
  for j,i in enumerate(select):shutil.copy(files[i],dest/f'{j:05d}.png')
 shutil.copy(run/'run_report.json',out/'run_report.json');audit[run.name]=dict(source_indices=r['source_frame_indices'],selected_indices=select,fps=r['fps'],frame_count=n)
(W/'dense_bear_sampling_audit.json').write_text(json.dumps(audit,indent=2))
env=os.environ.copy();env.update(HF_HOME='/tmp/video_editing_runtime/huggingface',CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1');env.pop('PYTHONPATH',None)
# Detail comparisons also use the common eight timestamps.
import cv2,numpy as np
from PIL import Image
edges={}
for run in sorted(C.iterdir()):
 values=[]
 for image,mask in zip(sorted((run/'edited_frames').glob('*.png')),sorted((run/'masks').glob('*.png'))):
  a=np.asarray(Image.open(image).convert('L')).astype(np.float32);m=cv2.erode((np.asarray(Image.open(mask).convert('L'))>128).astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool);values.append(float(np.abs(cv2.Laplacian(a,cv2.CV_32F))[m].mean()))
 edges[run.name]=float(np.mean(values))
(W/'dense_bear_common8_detail.json').write_text(json.dumps(edges,indent=2))
for mod in ('metrics','temporal_metrics'):
 subprocess.run([py,str(P/(mod+'.py')),*map(str,sorted(C.iterdir())),'--output',str(W/f'dense_bear_common8_{mod}.json')],cwd=P,env=env,check=True)
