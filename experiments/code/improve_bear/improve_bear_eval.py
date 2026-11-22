"""Evaluate the strength/schedule sweeps, flow_soft and tokenflow runs against the 16-frame bear baseline.

Run on the Kaggle machine with the kernel's system Python (needs matplotlib, imageio, PIL, cv2); metric
modules are executed in the pinned modern venv. All compared runs share the same 16 source frames.
"""
import base64,csv,html,json,shutil,subprocess,os,sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as imageio
W=Path('/kaggle/working');P=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));py='/tmp/video_editing_runtime/modern_venv/bin/python'
REFS=['baseline__16','repo_head__16','clean__16','confident__16','flow_latent__16']  # identical settings, from dense_bear_runs
runs={n:W/'dense_bear_runs'/n for n in REFS}
for p in sorted((W/'improve_runs').glob('*__16')):
    if (p/'DONE').exists():runs[p.name]=p
base_indices=json.loads((runs['baseline__16']/'run_report.json').read_text())['source_frame_indices']
for n,p in runs.items():assert json.loads((p/'run_report.json').read_text())['source_frame_indices']==base_indices,n
env=os.environ.copy();env.update(HF_HOME='/tmp/video_editing_runtime/huggingface',CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1');env.pop('PYTHONPATH',None)
# --- common-eight-timestamp copies (even-indexed samples), as in the dense-sampling study
C=W/'improve_common8';shutil.rmtree(C,ignore_errors=True);C.mkdir()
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
edges={n:edge(p) for n,p in runs.items()}
def metric(module,dirs,out):
    subprocess.run([py,str(P/(module+'.py')),*map(str,dirs),'--output',str(W/out)],cwd=P,env=env,check=True)
    return json.loads((W/out).read_text())
native_t=metric('temporal_metrics',list(runs.values()),'improve_native_temporal.json')
native_m=metric('metrics',list(runs.values()),'improve_native_metrics.json')['runs']
common_t=metric('temporal_metrics',sorted(C.iterdir()),'improve_common8_temporal.json')
b=runs['baseline__16'].name
rows=[]
for n,p in runs.items():
    c=json.loads((p/'request.json').read_text());m=native_m[n]
    row=dict(name=n,method=c['motion_method'],strength=c['motion_strength'] if c['motion_method']!='none' else 0.,motion_end=c.get('motion_end',1.),
             key_interval=c.get('motion_key_interval',4) if c['motion_method']=='tokenflow' else '',
             native_foreground_warp=native_t[n]['foreground_warp']['mean'],common8_foreground_warp=common_t[n]['foreground_warp']['mean'],
             edge_detail_percent=100*edges[n]/edges[b],clip_text_target=m['clip_text_target'],clip_directional=m['clip_directional'],
             foreground_change=m['foreground_change'],background_psnr_db=m['background_psnr_db'])
    rows.append(row)
bn=next(r for r in rows if r['name']==b)
for r in rows:
    r['reduction_native_percent']=100*(1-r['native_foreground_warp']/bn['native_foreground_warp'])
    r['reduction_common8_percent']=100*(1-r['common8_foreground_warp']/bn['common8_foreground_warp'])
    r['foreground_change_retained_percent']=100*r['foreground_change']/bn['foreground_change']
(W/'improve_summary.json').write_text(json.dumps(rows,indent=2))
cols=['name','method','strength','motion_end','key_interval','native_foreground_warp','reduction_native_percent','common8_foreground_warp','reduction_common8_percent','edge_detail_percent','foreground_change_retained_percent','clip_text_target','clip_directional','background_psnr_db']
with (W/'improve_summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)
R={r['name']:r for r in rows}
# --- trade-off chart: small multiples, one panel per question, <=3 colored series each (validated palette)
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
INK,MUTED,GRID,SURFACE='#0b0b0b','#52514e','#e4e3df','#fcfcfb';BLUE,ORANGE,AQUA='#2a78d6','#eb6834','#1baf7a';GRAY='#8a8985'
def series(items):return [(R[n],lab) for n,lab in items if n in R]
panels=[
 ('1. Strength sweeps (full schedule)',[
   ('clean',BLUE,'o',series([('clean_s15__16','.15'),('clean_s25__16','.25'),('clean__16','.35'),('clean_s50__16','.5')])),
   ('confident',ORANGE,'s',series([('confident__16','.35'),('confident_s50__16','.5'),('confident_s70__16','.7'),('confident_s100__16','1')])),
   ('flow_latent',AQUA,'^',series([('flow_latent_s15__16','.15'),('flow_latent_s25__16','.25'),('flow_latent__16','.35')]))]),
 ('2. Soft confidence and skipped last steps',[
   ('clean (hard, strength sweep)',BLUE,'o',series([('clean_s15__16','.15'),('clean_s25__16','.25'),('clean__16','.35'),('clean_s50__16','.5')])),
   ('flow_soft',ORANGE,'s',series([('soft_s35__16','.35'),('soft_s60__16','.6'),('soft_s100__16','1')])),
   ('last steps skipped',AQUA,'^',series([('clean_end80__16','clean .35 end .8'),('clean_end60__16','clean .35 end .6'),('soft_s60_end80__16','soft .6 end .8')]))]),
 ('3. TokenFlow-style propagation',[
   ('tokenflow',BLUE,'o',series([('tokenflow_k4__16','k4'),('tokenflow_k4_s60__16','k4 s.6'),('tokenflow_k4_e50__16','k4 end.5'),('tokenflow_k8__16','k8')])),
   ('clean .35 (reference)',ORANGE,'s',series([('clean__16','')])),
   ('confident .35 (reference)',AQUA,'^',series([('confident__16','')]))])]
fig,axes=plt.subplots(2,3,figsize=(16,9),facecolor=SURFACE)
for ri,(ykey,ylab) in enumerate([('edge_detail_percent','Edge detail kept (% of baseline)'),('foreground_change_retained_percent','Foreground change kept (% of baseline)')]):
    for ci,(title,ser) in enumerate(panels):
        ax=axes[ri,ci];ax.set_facecolor(SURFACE)
        for n,lab in (('baseline__16','baseline'),('repo_head__16','original repo')):
            r=R[n];ax.scatter(r['reduction_native_percent'],r[ykey],s=60,color=GRAY,marker='D',zorder=3,edgecolor=SURFACE,linewidth=1.5)
            ax.annotate(lab,(r['reduction_native_percent'],r[ykey]),xytext=(5,5),textcoords='offset points',fontsize=8,color=MUTED)
        for name,color,marker,pts in ser:
            if not pts:continue
            xs=[r['reduction_native_percent'] for r,_ in pts];ys=[r[ykey] for r,_ in pts]
            ax.plot(xs,ys,color=color,linewidth=2,zorder=2,label=name) if len(pts)>1 else None
            ax.scatter(xs,ys,s=70,color=color,marker=marker,zorder=4,edgecolor=SURFACE,linewidth=1.5,label=name if len(pts)==1 else None)
            for (r,lab),x,y in zip(pts,xs,ys):
                if lab:ax.annotate(lab,(x,y),xytext=(5,-11),textcoords='offset points',fontsize=8,color=MUTED)
        ax.grid(color=GRID,linewidth=.8);ax.set_axisbelow(True)
        for s in ('top','right'):ax.spines[s].set_visible(False)
        for s in ('left','bottom'):ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED,labelsize=9)
        ax.set_xlabel('Foreground flicker reduction (% vs baseline, 16 frames)',color=MUTED,fontsize=9);ax.set_ylabel(ylab,color=MUTED,fontsize=9)
        if ri==0:ax.set_title(title,loc='left',color=INK,fontsize=11,fontweight='bold')
        ax.legend(frameon=False,fontsize=8,labelcolor=INK,loc='lower left')
fig.suptitle('Bear → tiger, 16 native frames: flicker reduction against detail and edit strength (one clip, one seed)',x=.01,ha='left',color=INK,fontsize=13)
fig.tight_layout(rect=(0,0,1,.96));fig.savefig(W/'improve_tradeoff.png',dpi=110,facecolor=SURFACE);plt.close(fig)
# --- comparison video: source + every compared run, synchronized at the native 16-frame rate
fps=json.loads((runs['baseline__16']/'run_report.json').read_text())['fps']
order=['baseline__16','repo_head__16','clean__16','confident__16','flow_latent__16']+[n for n in R if n not in REFS]
tiles=['source']+order;T=256;cols_n=6;rows_n=-(-len(tiles)//cols_n);font=ImageFont.load_default(size=13)
with imageio.get_writer(str(W/'improve_comparison.mp4'),fps=fps,codec='libx264',quality=8,pixelformat='yuv420p',macro_block_size=None) as writer:
    cache={}
    for n in tiles:
        folder='source_frames' if n=='source' else 'edited_frames';run=runs['baseline__16'] if n=='source' else runs[n]
        cache[n]=sorted((run/folder).glob('*.png'))
    for i in range(16):
        canvas=Image.new('RGB',(T*cols_n,(T+20)*rows_n),'white');d=ImageDraw.Draw(canvas)
        for k,n in enumerate(tiles):
            x=(k%cols_n)*T;y=(k//cols_n)*(T+20);canvas.paste(Image.open(cache[n][i]).convert('RGB').resize((T,T),Image.Resampling.LANCZOS),(x,y+20));d.text((x+3,y+3),n.replace('__16',''),font=font,fill='black')
        writer.append_data(np.asarray(canvas))
    canvas.save(W/'improve_contact_sheet.png')
# --- report
tbl='<table border=1 cellpadding=3><tr>'+''.join('<th>'+c+'</th>' for c in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(round(r[c],3) if isinstance(r[c],float) else r[c]))+'</td>' for c in cols)+'</tr>' for r in rows)+'</table>'
img=base64.b64encode((W/'improve_tradeoff.png').read_bytes()).decode();vid=base64.b64encode((W/'improve_comparison.mp4').read_bytes()).decode()
report=('<h1>Bear → tiger, 16 native frames: strength sweeps, soft confidence, TokenFlow-style propagation</h1>'
 '<p>All runs share the same 16 source frames, prompts, seed, masks and settings as the dense-sampling bear study; only the temporal method differs. Flicker is foreground warp error on the native 16 frames (lower is better); reduction is against the modified baseline. Edge detail and foreground change are proxies. One clip, one seed.</p>'
 '<img style="max-width:100%" src="data:image/png;base64,'+img+'"><video controls loop muted playsinline width="1536" style="max-width:100%" src="data:video/mp4;base64,'+vid+'"></video>'+tbl)
(W/'improve_report.html').write_text(report)
print('EVAL_COMPLETE',len(rows),flush=True)
