"""Evaluate the five CogVideoX masked-edit variants (run with the pinned venv python on the Kaggle machine).

Per run: flicker (foreground warp error) and its reduction against e1, CLIP target/directional, foreground change, background PSNR,
edge detail and the two residue measures (bear-coloured pixels, stripe contrast, calibrated on the source bear), and the change of the
output outside the latent-grid mask (mean abs difference and PSNR against the source frames). Also checks whether the 'all rows' runs
are pixel-identical to the matching default runs, and writes a comparison video and a frames grid.
"""
import json,math,subprocess,os,sys,csv
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F,cv2,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,os.environ.get('FZ_CODE','/tmp/fz_code'))
from attention_ext import mask_grid
W=Path('/kaggle/working');R=W/'cog_edit_runs';P=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));py='/tmp/video_editing_runtime/modern_venv/bin/python'
names=['e1_original','e2_inversion','e3_replay_allrows','e4_inversion_allrows','e5_inversion_allrows_allblocks']
runs={n:R/f'{n}__17' for n in names if (R/f'{n}__17'/'DONE').exists()}
env=os.environ.copy();env.update(HF_HOME='/tmp/video_editing_runtime/huggingface',CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1');env.pop('PYTHONPATH',None)
def load(d,sub):return np.stack([np.asarray(Image.open(f).convert('RGB')) for f in sorted((d/sub).glob('*.png'))]).astype(np.float32)
def psnr(a,b,m=None):
    d=(a-b)**2
    mse=float(d.mean()) if m is None else float(d[m[...,None].repeat(3,-1)].mean());return 10*math.log10(255**2/max(mse,1e-9))
def mad(a,b,m=None):
    d=np.abs(a-b);return float(d.mean()) if m is None else float(d[m[...,None].repeat(3,-1)].mean())
d0=runs['e1_original'];src=load(d0,'source_frames');n,H=src.shape[0],src.shape[1]
for k,d in runs.items():assert np.array_equal(load(d,'source_frames'),src),k
req={k:json.loads((d/'request.json').read_text()) for k,d in runs.items()};rep={k:json.loads((d/'run_report.json').read_text()) for k,d in runs.items()}
edit={k:load(d,'edited_frames') for k,d in runs.items()}
# latent-grid blend weight, exactly as the engine builds it
masks=torch.from_numpy(np.stack([np.asarray(Image.open(f).convert('L')) for f in sorted((d0/'masks').glob('*.png'))]).astype(np.float32)/255)[:,None]
f_lat=(n-1)//4+1;grid=(f_lat,H//8,H//8);w=mask_grid(masks,grid);r=req['e1_original']['blend_dilate']
w=F.max_pool2d(w[:,None],2*r+1,1,r)[:,0];w=mask_grid(w[:,None],grid);r=req['e1_original']['blend_feather'];w=F.avg_pool2d(w[:,None],2*r+1,1,r,count_include_pad=False)[:,0].clamp(0,1)
idx=[0 if i==0 else 1+(i-1)//4 for i in range(n)];wp=F.interpolate(w[idx][:,None],size=(H,H),mode='bilinear',align_corners=False)[:,0].numpy()
outside=wp<0.01;far=np.stack([cv2.erode(o.astype(np.uint8),np.ones((17,17),np.uint8)).astype(bool) for o in outside])
# VAE-only ceiling = decode of the stored clean latent, saved as the 'reconstruction' of any inversion-state run
ceiling=load(runs['e2_inversion'],'reconstruction_frames')
# residue measures
def fg(path):return cv2.erode((np.asarray(Image.open(path).convert('L'))>128).astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
def lab(a):return cv2.cvtColor((a/255).astype(np.float32),cv2.COLOR_RGB2LAB)
mfiles=sorted((d0/'masks').glob('*.png'));pix=np.concatenate([lab(s)[fg(m)][::7] for s,m in zip(src,mfiles)]).astype(np.float32)
_,_,palette=cv2.kmeans(pix,12,None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,50,.1),3,cv2.KMEANS_PP_CENTERS)
def residue(frames):
    bear=[];stripe=[]
    for a,m in zip(frames,mfiles):
        L=lab(a);mk=fg(m)
        if mk.sum()<50:continue
        dd=np.sqrt(((L[mk][:,None,:]-palette[None])**2).sum(-1)).min(1);bear.append(float((dd<10).mean()))
        l=L[...,0];stripe.append(float(np.abs(cv2.GaussianBlur(l,(0,0),2)-cv2.GaussianBlur(l,(0,0),6))[mk].mean()))
    return 100*float(np.mean(bear)),float(np.mean(stripe))
def edge(frames):
    v=[]
    for a,m in zip(frames,mfiles):
        g=cv2.cvtColor(a.astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32);mk=cv2.erode((np.asarray(Image.open(m).convert('L'))>128).astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
        v.append(float(np.abs(cv2.Laplacian(g,cv2.CV_32F))[mk].mean()))
    return float(np.mean(v))
def metric(module,out):
    subprocess.run([py,str(P/(module+'.py')),*map(str,runs.values()),'--output',str(W/out)],cwd=P,env=env,check=True);return json.loads((W/out).read_text())
tm=metric('temporal_metrics','cog_edit_temporal.json');mm=metric('metrics','cog_edit_metrics.json')['runs']
rows=[]
for k in runs:
    e=edit[k];bear,stripe=residue(e)
    rows.append(dict(name=k,source_trajectory=req[k].get('source_trajectory','replay'),blocks=len(req[k]['attention_layers']),rows_requested=req[k].get('attention_max_queries'),
        rows_effective=rep[k]['attention_stats'].get('effective_native_max_queries'),fused_self=rep[k]['attention_stats']['fused_self'],fused_cross=rep[k]['attention_stats']['fused_cross'],
        flicker=tm[k+'__17']['foreground_warp']['mean'],edge=edge(e),bear_pixel_percent=bear,stripe_contrast=stripe,clip_text_target=mm[k+'__17']['clip_text_target'],clip_directional=mm[k+'__17']['clip_directional'],
        foreground_change=mm[k+'__17']['foreground_change'],background_psnr_db=mm[k+'__17']['background_psnr_db'],
        outside_mad=mad(e,src,outside),outside_psnr=psnr(e,src,outside),far_outside_mad=mad(e,src,far),far_outside_psnr=psnr(e,src,far),
        edit_vs_ceiling_outside_psnr=psnr(e,ceiling,outside),whole_frame_psnr=psnr(e,src)))
b=next(r for r in rows if r['name']=='e1_original')
for r in rows:
    r['flicker_reduction_percent']=100*(1-r['flicker']/b['flicker']);r['edge_percent_of_e1']=100*r['edge']/b['edge'];r['stripe_percent_of_e1']=100*r['stripe_contrast']/b['stripe_contrast']
ceil=dict(outside_mad=mad(ceiling,src,outside),outside_psnr=psnr(ceiling,src,outside),far_outside_psnr=psnr(ceiling,src,far))
same={'e1_vs_e3_replay_allrows':float(np.abs(edit['e1_original']-edit['e3_replay_allrows']).max()) if 'e3_replay_allrows' in edit else None,
      'e2_vs_e4_inversion_allrows':float(np.abs(edit['e2_inversion']-edit['e4_inversion_allrows']).max()) if 'e4_inversion_allrows' in edit else None}
(W/'cog_edit_summary.json').write_text(json.dumps(dict(rows=rows,vae_ceiling_vs_source=ceil,pixel_identity_max_abs_diff=same,pixel_mask_coverage=float((masks[:,0].numpy()>.5).mean()),latent_mask_coverage=float((wp>.5).mean())),indent=1))
print('%-32s %6s %5s %5s %5s | %6s %6s | %5s %6s | %5s %6s %5s | %6s %6s'%('run','traj','blk','rows','eff','flick','red%','bear%','strp%','clipT','clipD','edge%','outMAD','outPSNR'))
for r in rows:print('%-32s %6s %5d %5s %5s | %6.2f %6.1f | %5.1f %6.1f | %5.2f %6.3f %5.1f | %6.2f %6.1f'%(r['name'],r['source_trajectory'][:6],r['blocks'],r['rows_requested'],r['rows_effective'],r['flicker'],r['flicker_reduction_percent'],r['bear_pixel_percent'],r['stripe_percent_of_e1'],r['clip_text_target'],r['clip_directional'],r['edge_percent_of_e1'],r['outside_mad'],r['outside_psnr']))
print('VAE-only ceiling outside the mask: MAD %.2f, PSNR %.1f dB (far outside %.1f dB)'%(ceil['outside_mad'],ceil['outside_psnr'],ceil['far_outside_psnr']))
print('max pixel difference, same settings?',same)
# comparison video and frames grid
font=ImageFont.load_default(size=13);T=320;order=['source']+list(runs);cols=3;nrow=-(-len(order)//cols)
frames={'source':src.astype('uint8'),**{k:edit[k].astype('uint8') for k in runs}}
lab_text={'source':'source','e1_original':'1. original (replay, blocks 0/10/20)','e2_inversion':'2. inversion trajectory','e3_replay_allrows':'3. replay, all rows','e4_inversion_allrows':'4. inversion, all rows','e5_inversion_allrows_allblocks':'5. inversion, all rows, all 30 blocks'}
fps=rep['e1_original']['fps']
with imageio.get_writer(str(W/'cog_edit_comparison.mp4'),fps=fps,codec='libx264',quality=9,pixelformat='yuv420p',macro_block_size=None) as wr:
    for i in range(n):
        c=Image.new('RGB',(T*cols,(T+34)*nrow),'white');dr=ImageDraw.Draw(c)
        for kk,k in enumerate(order):
            x=(kk%cols)*T;y=(kk//cols)*(T+34);dr.text((x+3,y+2),lab_text[k],font=font,fill='black')
            if k!='source':
                r=next(q for q in rows if q['name']==k);dr.text((x+3,y+18),'outside-mask PSNR %.1f dB | flicker %.1f'%(r['outside_psnr'],r['flicker']),font=font,fill='black')
            c.paste(Image.fromarray(frames[k][i]).resize((T,T),Image.Resampling.LANCZOS),(x,y+34))
        wr.append_data(np.asarray(c))
        if i==n//2:c.save(W/'cog_edit_still.png')
sel=(0,5,10,16);g=Image.new('RGB',(T*len(sel),(T+16)*len(order)),'white');dg=ImageDraw.Draw(g)
for rr,k in enumerate(order):
    dg.text((3,rr*(T+16)+2),lab_text[k],font=font,fill='black')
    for cc,i in enumerate(sel):g.paste(Image.fromarray(frames[k][i]).resize((T,T),Image.Resampling.LANCZOS),(cc*T,rr*(T+16)+16))
g.save(W/'cog_edit_frames_grid.png');print('EDIT_EVAL_DONE')
