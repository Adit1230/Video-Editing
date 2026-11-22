import json
from pathlib import Path
import cv2,numpy as np
from PIL import Image
W=Path('/kaggle/working');names=['baseline','flow_latent','keyframe','clean','confident','single_mid'];rows={}
for name in names:
 p=W/'flower_runs'/name;values=[]
 for frame,mask in zip(sorted((p/'edited_frames').glob('*.png')),sorted((p/'masks').glob('*.png'))):
  image=np.array(Image.open(frame).convert('L')).astype(np.float32)
  m=cv2.erode((np.array(Image.open(mask).convert('L'))>128).astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
  lap=np.abs(cv2.Laplacian(image,cv2.CV_32F))
  values.append(float(lap[m].mean()))
 rows[name]={'foreground_laplacian':float(np.mean(values))}
base=rows['baseline']['foreground_laplacian']
for r in rows.values():r['edge_detail_retained_percent']=100*r['foreground_laplacian']/base
(W/'flower_detail.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows))
