"""PSNR of CogVideoX reconstructions against the source frames (whole frame), with the VAE round trip as the ceiling."""
import json,math,sys
from pathlib import Path
import numpy as np,torch
from PIL import Image
RUNS=Path('/kaggle/working/cog_recon_runs')
def load(d,sub):return np.stack([np.asarray(Image.open(f).convert('RGB')) for f in sorted((d/sub).glob('*.png'))]).astype(np.float32)
def psnr(a,b):return 10*math.log10(255**2/max(float(((a-b)**2).mean()),1e-9))
def mad(a,b):return float(np.abs(a-b).mean())
rows=[];names=sys.argv[1:] or sorted(p.name for p in RUNS.glob('*__17') if (p/'DONE').exists())
src=None;rt=None
for n in names:
    d=RUNS/n if (RUNS/n).exists() else Path('/kaggle/working/sd21_runs')/n
    s=load(d,'source_frames');src=s if src is None else src
    r=load(d,'reconstruction_frames') if (d/'reconstruction_frames').exists() else None;e=load(d,'edited_frames')
    row=dict(run=n.replace('__17',''),steps=json.loads((d/'request.json').read_text())['steps'],iterations=json.loads((d/'request.json').read_text())['inversion_iterations'])
    if r is not None:row.update(recon_vs_source_psnr=psnr(r,s),recon_vs_source_mad=mad(r,s),edit_vs_recon_mad=mad(e,r))
    row.update(edit_vs_source_psnr=psnr(e,s),edit_vs_source_mad=mad(e,s));rows.append(row)
Path('/kaggle/working/cog_recon_eval.json').write_text(json.dumps(rows,indent=1))
print('%-26s %5s %4s | %14s %12s | %12s | %14s'%('run','steps','its','recon PSNR/MAD','edit-recon MAD','edit PSNR','edit MAD'))
for r in rows:print('%-26s %5s %4s | %14s %12s | %12s | %14s'%(r['run'],r['steps'],r['iterations'],('%.2f / %.1f'%(r['recon_vs_source_psnr'],r['recon_vs_source_mad'])) if 'recon_vs_source_psnr' in r else '-',('%.2f'%r['edit_vs_recon_mad']) if 'edit_vs_recon_mad' in r else '-','%.2f'%r['edit_vs_source_psnr'],'%.1f'%r['edit_vs_source_mad']))
