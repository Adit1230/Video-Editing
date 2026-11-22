import sys,json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont
W=Path('/kaggle/working');clip=sys.argv[1];items=json.loads((W/f'early_{clip}_mosaic.json').read_text())
try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
except OSError:font=ImageFont.load_default(size=16)
decoded=[imageio.mimread(x['video'],memtest=False) for x in items]
with imageio.get_writer(str(W/f'early_{clip}_comparison.mp4'),fps=8,codec='libx264',quality=8,pixelformat='yuv420p',macro_block_size=None) as writer:
 for frame in range(8):
  canvas=Image.new('RGB',(960,1032),'white');d=ImageDraw.Draw(canvas)
  for j,(item,reader) in enumerate(zip(items,decoded)):
   a=reader[frame];im=Image.fromarray(a[:,a.shape[1]//2:]).resize((320,320),Image.Resampling.LANCZOS);x=(j%3)*320;y=(j//3)*344;canvas.paste(im,(x,y+24));d.text((x+4,y+3),item['label'],font=font,fill='black')
  writer.append_data(np.asarray(canvas))
canvas.save(W/f'early_{clip}_contact_sheet.png')

