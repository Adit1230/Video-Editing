from pathlib import Path
import json,numpy as np,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
W=Path('/kaggle/working');names=['source16','repo_head__08','baseline__08','repo_head__16','baseline__16','flow_latent__16','keyframe__16','clean__16','confident__16','single_mid__16','clean_early8__16','confident_early12__16']
audit=json.loads((W/'dense_bear_sampling_audit.json').read_text());font=ImageFont.load_default(size=15);fps=audit['baseline__16']['fps']
with imageio.get_writer(str(W/'dense_bear_comparison.mp4'),fps=fps,codec='libx264',quality=8,pixelformat='yuv420p',macro_block_size=None) as writer:
 for i in range(16):
  canvas=Image.new('RGB',(1280,1032),'white');d=ImageDraw.Draw(canvas)
  for j,name in enumerate(names):
   run='baseline__16' if name=='source16' else name;folder='source_frames' if name=='source16' else 'edited_frames';files=sorted((W/'dense_bear_runs'/run/folder).glob('*.png'));k=i//2 if len(files)==8 else i;x=(j%4)*320;y=(j//4)*344
   canvas.paste(Image.open(files[k]).convert('RGB').resize((320,320),Image.Resampling.LANCZOS),(x,y+24));d.text((x+3,y+3),name,font=font,fill='black')
  writer.append_data(np.asarray(canvas))
canvas.save(W/'dense_bear_contact_sheet.png')
