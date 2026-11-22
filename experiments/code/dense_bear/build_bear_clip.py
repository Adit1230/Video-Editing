"""Build the native-rate bear clip: DAVIS 'bear' frames 40-79, cropped like FateZero's released frames.

FateZero's 8 released bear frames are DAVIS bear frames 40,45,...,75, cropped to the 480x480 window at x=37
(verified by template matching). This clip keeps all 40 native frames in that span at 24 fps, so 8 frames
(stride 5) reproduce FateZero's frames and 16 frames add distinct native frames in between. No interpolation.
"""
import subprocess,sys
from pathlib import Path
import numpy as np,imageio.v2 as imageio
from PIL import Image
src=sorted(Path('/tmp/davis_bear').glob('*.jpg'));assert len(src)==82
out=Path('/kaggle/working/clips');out.mkdir(exist_ok=True)
with imageio.get_writer(str(out/'bear_dense.mp4'),fps=24,codec='libx264',pixelformat='yuv420p',macro_block_size=None,ffmpeg_params=['-crf','0']) as w:
    for i in range(40,80):w.append_data(np.asarray(Image.open(src[i]).convert('RGB').crop((37,0,517,480))))
import cv2
cap=cv2.VideoCapture(str(out/'bear_dense.mp4'));print('fps',cap.get(cv2.CAP_PROP_FPS),'frames',cap.get(cv2.CAP_PROP_FRAME_COUNT))
fz=sorted(Path('/tmp/fz_data/attribute/bear_tiger_lion_leopard').glob('*.png'));frames=[]
while True:
    ok,f=cap.read()
    if not ok:break
    frames.append(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
errs=[]
for k,f in enumerate(fz):
    a=np.asarray(Image.open(f).convert('RGB').resize((480,480),Image.LANCZOS),dtype=np.float32);errs.append(float(np.abs(a-frames[5*k]).mean()))
print('mean abs diff vs FateZero frames (0-255):',[round(e,2) for e in errs])
