"""Evaluate the SD2.1 backend run list (bear, 16 native frames): best-performing SD1.4 picks and diverse mechanisms.

The unmodified original-repo run (repo_head) is always included as a reference and is always the second tile of the video.

Runs on the Kaggle machine with the kernel's system Python (matplotlib, imageio, PIL, cv2); metric modules run in the
pinned modern venv. All runs share the same 16 source frames. In addition to flicker, CLIP and detail proxies this adds
two foreground measures that do not reward leftover bear fur:
  bear_pixel_percent  share of foreground pixels within Lab distance 10 of the source bear's colour palette (lower = less bear)
  stripe_contrast     band-pass (sigma 2 minus sigma 6) luminance energy in the foreground (stripe scale; higher = more tiger-like)
Both are calibrated against the source frames and the baseline tiger and are exploratory proxies.
"""
import base64,csv,html,json,shutil,subprocess,os,sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as imageio
W=Path('/kaggle/working');P=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));py='/tmp/video_editing_runtime/modern_venv/bin/python'
runs={p.name:p for p in sorted((W/'sd21_runs').glob('*__16')) if (p/'DONE').exists()}
REFS=[n for n in ('repo_head__16','baseline__16') if n in runs]
assert 'repo_head__16' in runs and 'baseline__16' in runs,'original-repo and baseline references are required'
cog=W/'sd21_runs/cogvideox_baseline__17'
extra_runs={cog.name:cog} if (cog/'DONE').exists() else {}   # 17 frames, 320 px: reported separately, not directly comparable
all_runs={**runs,**extra_runs}
base_indices=json.loads((runs['baseline__16']/'run_report.json').read_text())['source_frame_indices']
for n,p in runs.items():assert json.loads((p/'run_report.json').read_text())['source_frame_indices']==base_indices,n
env=os.environ.copy();env.update(HF_HOME='/tmp/video_editing_runtime/huggingface',CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1');env.pop('PYTHONPATH',None)
def fg_mask(path):
    m=(np.asarray(Image.open(path).convert('L'))>128).astype(np.uint8);return cv2.erode(m,np.ones((7,7),np.uint8)).astype(bool)
def lab(path):return cv2.cvtColor(np.asarray(Image.open(path).convert('RGB')).astype(np.float32)/255,cv2.COLOR_RGB2LAB)
bp=runs['baseline__16'];masks=sorted((bp/'masks').glob('*.png'));src_frames=sorted((bp/'source_frames').glob('*.png'))
# source-bear palette: k-means in Lab over foreground pixels of the source frames
pix=np.concatenate([lab(f)[fg_mask(m)][::7] for f,m in zip(src_frames,masks)]).astype(np.float32)
_,_,palette=cv2.kmeans(pix,12,None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,50,.1),3,cv2.KMEANS_PP_CENTERS)
def residual(frames,mask_files):
    bear=[];stripe=[]
    for f,m in zip(frames,mask_files):
        L=lab(f);mk=fg_mask(m)
        if mk.sum()<50:continue
        d=np.sqrt(((L[mk][:,None,:]-palette[None])**2).sum(-1)).min(1);bear.append(float((d<10).mean()))
        l=L[...,0];band=np.abs(cv2.GaussianBlur(l,(0,0),2)-cv2.GaussianBlur(l,(0,0),6));stripe.append(float(band[mk].mean()))
    return 100*float(np.mean(bear)),float(np.mean(stripe))
calib={'source':residual(src_frames,masks)}
res={n:residual(sorted((p/'edited_frames').glob('*.png')),sorted((p/'masks').glob('*.png'))) for n,p in all_runs.items()}
print('calibration (bear_pixel_percent, stripe_contrast): source',calib['source'],'baseline',res['baseline__16'],flush=True)
# common-eight-timestamp copies (even-indexed samples)
C=W/'sd21_common8';shutil.rmtree(C,ignore_errors=True);C.mkdir()
for n,p in runs.items():
    out=C/n
    for folder in ('source_frames','edited_frames','masks'):
        dest=out/folder;dest.mkdir(parents=True);files=sorted((p/folder).glob('*.png'));assert len(files)==16
        for j,i in enumerate(range(0,16,2)):shutil.copy(files[i],dest/f'{j:05d}.png')
    shutil.copy(p/'run_report.json',out/'run_report.json')
def edge(folder):
    values=[]
    for image,mask in zip(sorted((folder/'edited_frames').glob('*.png')),sorted((folder/'masks').glob('*.png'))):
        a=np.asarray(Image.open(image).convert('L')).astype(np.float32)
        m=cv2.erode((np.asarray(Image.open(mask).convert('L'))>128).astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
        values.append(float(np.abs(cv2.Laplacian(a,cv2.CV_32F))[m].mean()))
    return float(np.mean(values))
edges={n:edge(p) for n,p in all_runs.items()}
def metric(module,dirs,out):
    subprocess.run([py,str(P/(module+'.py')),*map(str,dirs),'--output',str(W/out)],cwd=P,env=env,check=True)
    return json.loads((W/out).read_text())
def metric_merged(module,out,key=None):
    # the metric modules require identical source frames within one call, so the CogVideoX run (17 frames, 320 px) is scored on its own
    main=metric(module,list(runs.values()),out)
    for k,(n,p) in enumerate(extra_runs.items()):
        extra=metric(module,[p],out.replace('.json',f'_extra{k}.json'))
        if key:main[key].update(extra[key])
        else:main.update(extra)
    return main
native_t=metric_merged('temporal_metrics','sd21_native_temporal.json')
native_m=metric_merged('metrics','sd21_native_metrics.json','runs')['runs']
common_t=metric('temporal_metrics',sorted(C.iterdir()),'sd21_common8_temporal.json')
b='baseline__16';rows=[]
for n,p in all_runs.items():
    c=json.loads((p/'request.json').read_text());m=native_m[n]
    meth=c.get('motion_method','none')
    latent=f"{meth}@{c.get('motion_strength',0.)}" if meth in ('flow_clean','flow_confident','flow_latent','flow_soft','keyframe','flow_single') else ''
    if latent and c.get('motion_end',1.)<1:latent+=f" end{c['motion_end']}"
    if latent and c.get('motion_start',0.)>0:latent+=f" start{c['motion_start']}"
    attn=f"{c['attnmap_kind']}@{c['attnmap_strength']}" if c.get('attnmap_kind','none')!='none' else ''
    tfs=c.get('tokenflow_strength',0.)
    rows.append(dict(name=n,latent=latent,attention_maps=attn,tokenflow=(f"{tfs}/k{c['motion_key_interval']}" if tfs else ''),
        gaussian=(f"{c['gaussian_strength']}/{c['gaussian_sigma']}/r{c['gaussian_radius']}" if c.get('gaussian_strength',0) else ''),
        context=c.get('self_attention_context','self_reference'),
        native_foreground_warp=native_t[n]['foreground_warp']['mean'],common8_foreground_warp=(common_t[n]['foreground_warp']['mean'] if n in common_t else float('nan')),frames=len(list((p/'edited_frames').glob('*.png'))),resolution=c['size'],
        edge_detail_percent=100*edges[n]/edges[b],bear_pixel_percent=res[n][0],stripe_contrast=res[n][1],
        clip_text_target=m['clip_text_target'],clip_directional=m['clip_directional'],foreground_change=m['foreground_change'],background_psnr_db=m['background_psnr_db']))
R={r['name']:r for r in rows};bn=R[b]
for r in rows:
    r['reduction_native_percent']=100*(1-r['native_foreground_warp']/bn['native_foreground_warp'])
    r['reduction_common8_percent']=100*(1-r['common8_foreground_warp']/bn['common8_foreground_warp'])
    r['stripe_contrast_percent_of_baseline']=100*r['stripe_contrast']/bn['stripe_contrast']
    r['foreground_change_retained_percent']=100*r['foreground_change']/bn['foreground_change']
(W/'sd21_summary.json').write_text(json.dumps(dict(calibration=dict(source_bear_pixel_percent=calib['source'][0],source_stripe_contrast=calib['source'][1]),rows=rows),indent=2))
cols=['name','frames','resolution','context','latent','attention_maps','tokenflow','gaussian','native_foreground_warp','reduction_native_percent','common8_foreground_warp','reduction_common8_percent','bear_pixel_percent','stripe_contrast','stripe_contrast_percent_of_baseline','edge_detail_percent','foreground_change_retained_percent','clip_text_target','clip_directional','background_psnr_db']
with (W/'sd21_summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)
# chart: small multiples, <=3 coloured series per panel (validated palette #2a78d6 #eb6834 #1baf7a)
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
INK,MUTED,GRID,SURFACE='#0b0b0b','#52514e','#e4e3df','#fcfcfb';BLUE,ORANGE,AQUA='#2a78d6','#eb6834','#1baf7a';GRAY='#8a8985'
def pts(items):return [(R[n],l) for n,l in items if n in R]
def short(n):return n.replace('__16','')
panels=[('1. Best performing on SD1.4, run on SD2.1',[
   ('TokenFlow / attention maps',BLUE,'o',pts([('tokenflow_attn__16','tf+attn'),('tokenflow__16','tf k4'),('attn_both__16','attn 1.0')])),
   ('latent correction',ORANGE,'s',pts([('confident35__16','confident .35'),('clean35__16','clean .35'),('clean35e80_attn__16','clean e80+attn')]))]),
 ('2. Diverse mechanisms and contexts',[
   ('other correction mechanisms',BLUE,'o',pts([('gaussian_narrow__16','gaussian'),('flow_latent25__16','flow_latent .25'),('keyframe35__16','keyframe'),('single_mid__16','single_mid'),('tokenflow_k8_s60__16','tf k8 .6')])),
   ('attention context only',ORANGE,'s',pts([('ctx_self_reference__16','self+ref'),('ctx_self_reference_previous_next__16','self+ref+prev+next')]))])]
rowsdef=[('bear_pixel_percent','Bear-coloured foreground pixels (%, lower = less bear)'),('stripe_contrast_percent_of_baseline','Stripe contrast (% of baseline, higher = more tiger)')]
fig,axes=plt.subplots(2,2,figsize=(13,9),facecolor=SURFACE)
for ri,(ykey,ylab) in enumerate(rowsdef):
    for ci,(title,ser) in enumerate(panels):
        ax=axes[ri,ci];ax.set_facecolor(SURFACE)
        for gn,gl in (('baseline__16','baseline'),('repo_head__16','original repo')):
            r=R[gn];ax.scatter(r['reduction_native_percent'],r[ykey],s=60,color=GRAY,marker='D',zorder=3,edgecolor=SURFACE,linewidth=1.5);ax.annotate(gl,(r['reduction_native_percent'],r[ykey]),xytext=(5,5),textcoords='offset points',fontsize=8,color=MUTED)
        for name,color,marker,pp in ser:
            if not pp:continue
            xs=[r['reduction_native_percent'] for r,_ in pp];ys=[r[ykey] for r,_ in pp]
            ax.scatter(xs,ys,s=70,color=color,marker=marker,zorder=4,edgecolor=SURFACE,linewidth=1.5,label=name)
            for (r,lab_),x,y in zip(pp,xs,ys):
                if lab_:ax.annotate(lab_,(x,y),xytext=(5,-11),textcoords='offset points',fontsize=8,color=MUTED)
        ax.grid(color=GRID,linewidth=.8);ax.set_axisbelow(True)
        for s in ('top','right'):ax.spines[s].set_visible(False)
        for s in ('left','bottom'):ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED,labelsize=9);ax.set_xlabel('Foreground flicker reduction (% vs baseline, 16 frames)',color=MUTED,fontsize=9);ax.set_ylabel(ylab,color=MUTED,fontsize=9)
        if ri==0:ax.set_title(title,loc='left',color=INK,fontsize=11,fontweight='bold')
        ax.legend(frameon=False,fontsize=8,labelcolor=INK,loc='best')
fig.suptitle('Bear → tiger, 16 native frames: Stable Diffusion 2.1 backend (one clip, one seed)',x=.01,ha='left',color=INK,fontsize=13)
fig.tight_layout(rect=(0,0,1,.96));fig.savefig(W/'sd21_tradeoff.png',dpi=110,facecolor=SURFACE);plt.close(fig)
# comparison video: source + every run, synchronized at the native 16-frame rate
fps=json.loads((bp/'run_report.json').read_text())['fps']
order=REFS+[n for n in R if n not in REFS];tiles=['source']+order;T=256;ncol=4;nrow=-(-len(tiles)//ncol);font=ImageFont.load_default(size=13)
with imageio.get_writer(str(W/'sd21_comparison.mp4'),fps=fps,codec='libx264',quality=8,pixelformat='yuv420p',macro_block_size=None) as writer:
    cache={n:sorted(((bp if n=='source' else all_runs[n])/('source_frames' if n=='source' else 'edited_frames')).glob('*.png')) for n in tiles}
    for i in range(16):
        canvas=Image.new('RGB',(T*ncol,(T+20)*nrow),'white');d=ImageDraw.Draw(canvas)
        for k,n in enumerate(tiles):
            x=(k%ncol)*T;y=(k//ncol)*(T+20);canvas.paste(Image.open(cache[n][round(i*(len(cache[n])-1)/15)]).convert('RGB').resize((T,T),Image.Resampling.LANCZOS),(x,y+20));d.text((x+3,y+3),n.replace('__16',''),font=font,fill='black')
        writer.append_data(np.asarray(canvas))
    canvas.save(W/'sd21_contact_sheet.png')
# frames 0/5/10/15 for every run (rows) so partial bear residue can be inspected, not only the last frame
sel=(0,5,10,15);g=Image.new('RGB',(T*len(sel),(T+16)*len(tiles)),'white');d=ImageDraw.Draw(g)
for r_,n in enumerate(tiles):
    for c_,i in enumerate(sel):g.paste(Image.open(cache[n][round(i*(len(cache[n])-1)/15)]).convert('RGB').resize((T,T),Image.Resampling.LANCZOS),(c_*T,r_*(T+16)+16))
    d.text((3,r_*(T+16)+2),n.replace('__16',''),font=font,fill='black')
g.save(W/'sd21_frames_grid.png')
tbl='<table border=1 cellpadding=3><tr>'+''.join('<th>'+c+'</th>' for c in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(round(r[c],3) if isinstance(r[c],float) else r[c]))+'</td>' for c in cols)+'</tr>' for r in rows)+'</table>'
img=base64.b64encode((W/'sd21_tradeoff.png').read_bytes()).decode();vid=base64.b64encode((W/'sd21_comparison.mp4').read_bytes()).decode()
(W/'sd21_report.html').write_text('<h1>Bear → tiger: flow-warped attention-map blending</h1><p>Calibration: source bear_pixel_percent %.1f, stripe contrast %.2f; baseline tiger %.1f, %.2f. One clip, one seed.</p><img style="max-width:100%%" src="data:image/png;base64,%s"><video controls loop muted playsinline width="1024" style="max-width:100%%" src="data:video/mp4;base64,%s"></video>%s'%(calib['source'][0],calib['source'][1],bn['bear_pixel_percent'],bn['stripe_contrast'],img,vid,tbl))
print('EVAL_COMPLETE',len(rows),flush=True)
