"""Side-by-side videos of source | VAE round trip | source reconstruction (no edit) for CogVideoX and SD2.1."""
import json,math
from pathlib import Path
import numpy as np,torch,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from diffusers import AutoencoderKLCogVideoX,AutoencoderKL
RUNS=Path('/kaggle/working/sd21_runs');OUT=Path('/kaggle/working');font=ImageFont.load_default(size=14)
def load(d,sub):return np.stack([np.asarray(Image.open(f).convert('RGB')) for f in sorted((d/sub).glob('*.png'))])
def roundtrip(backend,src):
    x=torch.from_numpy(src.astype(np.float32)).permute(3,0,1,2)[None].cuda()/127.5-1
    with torch.inference_mode():
        if backend=='cog':
            vae=AutoencoderKLCogVideoX.from_pretrained('THUDM/CogVideoX-2b',subfolder='vae',revision='1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01',torch_dtype=torch.float32).cuda().eval()
            vae.enable_slicing();vae.enable_tiling(tile_sample_min_height=max(64,vae.tile_sample_min_height),tile_sample_min_width=max(64,vae.tile_sample_min_width))
            y=vae.decode(vae.encode(x).latent_dist.mode()).sample;arr=y[0].permute(1,2,3,0)
        else:
            vae=AutoencoderKL.from_pretrained('sd2-community/stable-diffusion-2-1-base',subfolder='vae',torch_dtype=torch.float32).cuda().eval()
            arr=torch.cat([vae.decode(vae.encode(f).latent_dist.mode()).sample for f in x[0].permute(1,0,2,3).split(1)]).permute(0,2,3,1)
    del vae;torch.cuda.empty_cache()
    return ((arr.clamp(-1,1)+1)*127.5).round().cpu().numpy().astype('uint8')
for name,backend,label in (('cogvideox_recon__17','cog','CogVideoX-2B'),('sd21_recon__16','sd','Stable Diffusion 2.1')):
    d=RUNS/name;src=load(d,'source_frames');rec=load(d,'reconstruction_frames');rt=roundtrip(backend,src)
    fps=json.loads((d/'run_report.json').read_text())['fps'];T=360
    panels=[('source',src),('VAE round trip only',rt),('reconstruction (inversion + denoise, no edit)',rec)]
    path=OUT/f'reconstruction_{backend}.mp4'
    with imageio.get_writer(str(path),fps=fps,codec='libx264',quality=9,pixelformat='yuv420p',macro_block_size=None) as w:
        for i in range(len(src)):
            c=Image.new('RGB',(T*3,T+22),'white');dr=ImageDraw.Draw(c);dr.text((4,3),label,font=font,fill='black')
            for k,(txt,arr) in enumerate(panels):
                c.paste(Image.fromarray(arr[i]).resize((T,T),Image.Resampling.LANCZOS),(k*T,22));dr.text((k*T+(4 if k else 130),3),txt if k else '',font=font,fill='black')
            # label strip above each panel
            for k,(txt,_) in enumerate(panels):dr.text((k*T+4,3) if k else (260,3),txt,font=font,fill='black')
            w.append_data(np.asarray(c))
            if i==len(src)//2:c.save(OUT/f'reconstruction_{backend}_still.png')
    print(name,len(src),'frames',fps,'fps')
print('RECON_VIDEOS_DONE')
