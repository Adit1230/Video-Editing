"""Diagnose background preservation: is the mask applied correctly, and where does background change come from?

For a run saved with reconstruct=True the edit and the source reconstruction come from the same paired trajectory, and
outside the latent mask the engine resets the edit latent to the source latent at every step. So outside the mask:
  edit vs reconstruction  -> should be ~0 (only decoder bleed near the mask)        => tests the masking
  reconstruction vs source -> VAE round trip + inversion error, independent of masks   => the floor for the background
  VAE round trip vs source -> the VAE alone                                          => splits the floor
Run with the pinned venv python on a GPU machine.
"""
import sys,json,math,os
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F,cv2
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,os.environ.get('FZ_CODE','/tmp/fz_code'))
from attention_ext import mask_grid
RUNS=Path('/kaggle/working/sd21_runs');OUT=Path('/kaggle/working');font=ImageFont.load_default(size=13)
def load(d,sub):return np.stack([np.asarray(Image.open(f).convert('RGB')) for f in sorted((d/sub).glob('*.png'))]).astype(np.float32)
def psnr(a,b,region):
    m=region[...,None].repeat(3,-1);mse=float(((a-b)**2)[m].mean());return 10*math.log10(255**2/max(mse,1e-9))
def mad(a,b,region):
    m=region[...,None].repeat(3,-1);return float(np.abs(a-b)[m].mean())
def latent_weight(masks,req,backend,n,H):
    f_lat=(n-1)//4+1 if backend=='cog' else n;h=H//8;grid=(f_lat,h,h)
    w=mask_grid(masks,grid)                                   # external mask on the latent grid (temporal max-pool for video)
    r=req.get('blend_dilate',0)
    if r:w=F.max_pool2d(w[:,None],2*r+1,1,r)[:,0]
    w=mask_grid(w[:,None],grid)
    r=req.get('blend_feather',0)
    if r:w=F.avg_pool2d(w[:,None],2*r+1,1,r,count_include_pad=False)[:,0]
    return w.clamp(0,1),grid
def vae_roundtrip(backend,src):
    from diffusers import AutoencoderKLCogVideoX,AutoencoderKL
    x=torch.from_numpy(src).permute(3,0,1,2)[None].cuda()/127.5-1
    with torch.inference_mode():
        if backend=='cog':
            vae=AutoencoderKLCogVideoX.from_pretrained('THUDM/CogVideoX-2b',subfolder='vae',revision='1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01',torch_dtype=torch.float32).cuda().eval()
            vae.enable_slicing();vae.enable_tiling(tile_sample_min_height=max(64,vae.tile_sample_min_height),tile_sample_min_width=max(64,vae.tile_sample_min_width))
            y=vae.decode(vae.encode(x).latent_dist.mode()).sample
            return ((y[0].permute(1,2,3,0).clamp(-1,1)+1)*127.5).round().cpu().numpy()
        vae=AutoencoderKL.from_pretrained('sd2-community/stable-diffusion-2-1-base',subfolder='vae',torch_dtype=torch.float32).cuda().eval()
        frames=[]
        for f in x[0].permute(1,0,2,3).split(1):frames.append(vae.decode(vae.encode(f).latent_dist.mode()).sample)
        return ((torch.cat(frames).permute(0,2,3,1).clamp(-1,1)+1)*127.5).round().cpu().numpy()
report={}
for name,backend in (('cogvideox_recon__17','cog'),('sd21_recon__16','sd')):
    d=RUNS/name
    if not (d/'DONE').exists():print('missing',name);continue
    req=json.loads((d/'request.json').read_text())
    src,edit,rec=load(d,'source_frames'),load(d,'edited_frames'),load(d,'reconstruction_frames')
    masks=torch.from_numpy(np.stack([np.asarray(Image.open(f).convert('L')) for f in sorted((d/'masks').glob('*.png'))]).astype(np.float32)/255)[:,None]
    n,H=src.shape[0],src.shape[1]
    w,grid=latent_weight(masks,req,backend,n,H)
    idx=[0 if i==0 else 1+(i-1)//4 for i in range(n)] if backend=='cog' else list(range(n))
    wp=F.interpolate(w[idx][:,None],size=(H,H),mode='bilinear',align_corners=False)[:,0].numpy()
    inside=wp>0.5;outside=wp<0.01
    far=np.stack([cv2.erode(o.astype(np.uint8),np.ones((17,17),np.uint8)).astype(bool) for o in outside])   # >8 px from any blended pixel
    rt=vae_roundtrip(backend,src)
    info=dict(frames=n,size=H,latent_grid=list(grid),pixel_mask_coverage=float((masks[:,0].numpy()>0.5).mean()),latent_weight_inside_fraction=float(inside.mean()),
              outside_fraction=float(outside.mean()),far_outside_fraction=float(far.mean()))
    pairs={'reconstruction_vs_source':(rec,src),'edit_vs_reconstruction':(edit,rec),'edit_vs_source':(edit,src),'vae_roundtrip_vs_source':(rt,src),'reconstruction_vs_vae_roundtrip':(rec,rt)}
    for k,(a,b) in pairs.items():
        info[k]={reg:dict(mean_abs_diff=mad(a,b,m),psnr_db=psnr(a,b,m)) for reg,m in (('inside',inside),('outside',outside),('far_outside',far))}
    report[name]=info
    i=n//2;tiles=[('source',src[i]),('latent mask',np.repeat((wp[i]*255)[...,None],3,-1)),('edit',edit[i]),('|edit-recon| x4',np.clip(np.abs(edit[i]-rec[i])*4,0,255)),
                  ('|recon-source| x4',np.clip(np.abs(rec[i]-src[i])*4,0,255)),('|vae-source| x4',np.clip(np.abs(rt[i]-src[i])*4,0,255))]
    T=320;canvas=Image.new('RGB',(T*len(tiles),T+18),'white');dr=ImageDraw.Draw(canvas)
    for k,(label,arr) in enumerate(tiles):
        canvas.paste(Image.fromarray(arr.astype('uint8')).resize((T,T)),(k*T,18));dr.text((k*T+3,2),label,font=font,fill='black')
    canvas.save(OUT/f'mask_diag_{backend}.png')
    print(name,json.dumps(info,indent=1),flush=True)
(OUT/'mask_diag.json').write_text(json.dumps(report,indent=1));print('DIAG_DONE')
