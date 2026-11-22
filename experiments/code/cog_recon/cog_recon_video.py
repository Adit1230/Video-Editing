"""Comparison video for the CogVideoX reconstruction versions: source and every reconstruction / null-edit output, 17 native frames."""
import json,math
from pathlib import Path
import numpy as np,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
R=Path('/kaggle/working/cog_recon_runs');S=Path('/kaggle/working/sd21_runs');OUT=Path('/kaggle/working');font=ImageFont.load_default(size=13)
def load(d,sub):return np.stack([np.asarray(Image.open(f).convert('RGB')) for f in sorted((d/sub).glob('*.png'))])
v1,v2,v3,v5=(R/n for n in ('v1_plain__17','v2_attn_blend__17','v3_repo_edit_null__17','v5_all_blocks_all_rows__17'))
src=load(v1,'source_frames')
def psnr(a,b):return 10*math.log10(255**2/max(float(((a.astype(np.float32)-b.astype(np.float32))**2).mean()),1e-9))
tiles=[('source',src),
 ('A. reconstruction, replay (as before)',load(S/'cogvideox_recon__17','reconstruction_frames')),
 ('B. reconstruction, inversion states (fix)',load(v1,'reconstruction_frames')),
 ('C. null edit, no blending (free run)',load(v1,'edited_frames')),
 ('D. attention blending, blocks 0/10/20, all rows',load(v2,'edited_frames')),
 ("E. repo edit function, target = source",load(v3,'edited_frames')),
 ('F. attention blending, ALL blocks, all rows',load(v5,'edited_frames'))]
fps=json.loads((v1/'run_report.json').read_text())['fps'];T=320;cols=4;rows=2
labels=[f'{n}  [{psnr(a,src):.1f} dB]' if n!='source' else n for n,a in tiles]
with __import__('imageio').get_writer(str(OUT/'cog_recon_versions.mp4'),fps=fps,codec='libx264',quality=9,pixelformat='yuv420p',macro_block_size=None) as w:
    for i in range(len(src)):
        c=Image.new('RGB',(T*cols,(T+36)*rows),'white');d=ImageDraw.Draw(c)
        for k,((n,a),lab) in enumerate(zip(tiles,labels)):
            x=(k%cols)*T;y=(k//cols)*(T+36)
            words=lab.split('  [');d.text((x+3,y+2),words[0],font=font,fill='black')
            if len(words)>1:d.text((x+3,y+18),'PSNR vs source (all frames): '+words[1].rstrip(']'),font=font,fill='black')
            c.paste(Image.fromarray(a[i]).resize((T,T),Image.Resampling.LANCZOS),(x,y+36))
        w.append_data(np.asarray(c))
        if i==len(src)//2:c.save(OUT/'cog_recon_versions_still.png')
print('VIDEO_DONE',[l for l in labels])
