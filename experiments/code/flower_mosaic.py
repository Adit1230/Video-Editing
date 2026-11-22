from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as imageio
import numpy as np
W=Path('/kaggle/working');names=['source','baseline','flow_latent','keyframe','clean','confident','single_mid']
try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
except OSError:font=ImageFont.load_default()
with imageio.get_writer(str(W/'flower_comparison.mp4'),fps=8,codec='libx264',quality=8,pixelformat='yuv420p',macro_block_size=None) as v:
 for i in range(8):
  canvas=Image.new('RGB',(1280,688),'white');d=ImageDraw.Draw(canvas)
  for j,name in enumerate(names):
   files=sorted((W/'flower_runs'/('baseline' if name=='source' else name)/('source_frames' if name=='source' else 'edited_frames')).glob('*.png'))
   x=(j%4)*320;y=(j//4)*344
   d.text((x+5,y+2),name,fill='black',font=font)
   canvas.paste(Image.open(files[i]).convert('RGB').resize((320,320),Image.Resampling.LANCZOS),(x,y+24))
  v.append_data(np.asarray(canvas))
canvas.save(W/'flower_contact_sheet.png')
