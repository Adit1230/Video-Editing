"""Evaluate the CLEAN-REPO-HEAD prompt-generation comparison (head_runs; editing masks were attention masks from each generator's mask words).
Every run is scored with the SAME fixed Grounded-SAM 2 "bear" mask (from the earlier prompt_runs reference run), used for evaluation only, so background PSNR,
foreground change, residue and edge numbers are comparable. Original docstring: Evaluate the prompt-generation comparison (run with the pinned venv python on the Kaggle machine).

Runs differ only in their prompts. CLIP scores are computed against the SAME reference texts for every run
(source 'a brown bear walking on the rock against a wall', target 'a tiger walking on the rock against a wall'), not against each
run's own prompts, so the numbers are comparable. Also: flicker, foreground change, background PSNR (shared mask), residue measures
(bear-coloured pixels, stripe contrast) and edge detail, all relative to the hand-written-prompt reference run.
"""
import json,math,os,subprocess,shutil,sys
from pathlib import Path
import numpy as np,cv2,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
W=Path('/kaggle/working');R=W/'head_runs';MASKS=W/'prompt_runs'/'p0_reference_hand_written__16'/'masks';P=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));py='/tmp/video_editing_runtime/modern_venv/bin/python'
REF_SRC='a brown bear walking on the rock against a wall';REF_TGT='a tiger walking on the rock against a wall'
names=['h0_reference_hand_written','h3_vlm','h3b_vlm_per_frame','h4_regex']
runs={n:R/f'{n}__16' for n in names if (R/f'{n}__16'/'DONE').exists()}
env=os.environ.copy();env.update(HF_HOME='/tmp/video_editing_runtime/huggingface',CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1');env.pop('PYTHONPATH',None)
req={k:json.loads((d/'request.json').read_text()) for k,d in runs.items()}
# evaluation copies: same frames and masks, run_report prompts replaced by the common reference prompts
E=W/'head_eval';shutil.rmtree(E,ignore_errors=True);E.mkdir()
for k,d in runs.items():
    o=E/k;o.mkdir()
    for sub in ('source_frames','edited_frames'):os.symlink(d/sub,o/sub)
    os.symlink(MASKS,o/'masks')   # common evaluation mask
    rep=json.loads((d/'run_report.json').read_text());rep['config']['source_prompt']=REF_SRC;rep['config']['target_prompt']=REF_TGT
    (o/'run_report.json').write_text(json.dumps(rep))
def load(d,sub):return np.stack([np.asarray(Image.open(f).convert('RGB')) for f in sorted((d/sub).glob('*.png'))]).astype(np.float32)
def metric(module,out):
    subprocess.run([py,str(P/(module+'.py')),*map(str,[E/k for k in runs]),'--output',str(W/out)],cwd=P,env=env,check=True);return json.loads((W/out).read_text())
tm=metric('temporal_metrics','head_prompt_temporal.json');mm=metric('metrics','head_prompt_metrics.json')['runs']
d0=runs['h0_reference_hand_written'];src=load(d0,'source_frames');mfiles=sorted(MASKS.glob('*.png'))
def fg(path):return cv2.erode((np.asarray(Image.open(path).convert('L'))>128).astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
def lab(a):return cv2.cvtColor((a/255).astype(np.float32),cv2.COLOR_RGB2LAB)
pix=np.concatenate([lab(s)[fg(m)][::7] for s,m in zip(src,mfiles)]).astype(np.float32)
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
frames={k:load(d,'edited_frames') for k,d in runs.items()};rows=[]
for k in runs:
    bear,stripe=residue(frames[k]);r=req[k]
    rows.append(dict(name=k,source_prompt=r['source_prompt'],target_prompt=r['target_prompt'],flicker=tm[k]['foreground_warp']['mean'],edge=edge(frames[k]),bear_pixel_percent=bear,stripe_contrast=stripe,
        clip_text_target=mm[k]['clip_text_target'],clip_directional=mm[k]['clip_directional'],foreground_change=mm[k]['foreground_change'],background_psnr_db=mm[k]['background_psnr_db'],
        frame_consistency=mm[k]['clip_frame_consistency']))
b=next(r for r in rows if r['name']=='h0_reference_hand_written')
for r in rows:r.update(edge_percent_of_reference=100*r['edge']/b['edge'],stripe_percent_of_reference=100*r['stripe_contrast']/b['stripe_contrast'],flicker_change_percent=100*(r['flicker']/b['flicker']-1))
# does each run really contain a tiger-like foreground? crude pixel check against the source bear palette
(W/'head_prompt_summary.json').write_text(json.dumps(rows,indent=1))
print('%-28s | %6s %7s | %5s %5s | %6s %6s %6s | %5s %6s %5s'%('run','flick','vs ref%','clipT','clipD','fgchg','bgPSNR','consis','bear%','strp%','edge%'))
for r in rows:print('%-28s | %6.2f %+7.1f | %5.2f %5.3f | %6.1f %6.2f %6.2f | %5.1f %6.1f %5.1f'%(r['name'],r['flicker'],r['flicker_change_percent'],r['clip_text_target'],r['clip_directional'],r['foreground_change'],r['background_psnr_db'],r['frame_consistency'],r['bear_pixel_percent'],r['stripe_percent_of_reference'],r['edge_percent_of_reference']))
# video + grid
font=ImageFont.load_default(size=12);T=320;order=['source']+list(runs);cols=3;nrow=-(-len(order)//cols)
LAB={'source':'source','h0_reference_hand_written':'0. reference: hand-written prompts (repo head + self/ref/prev)','h3_vlm':'3. VLM, fixed prompt (SmolVLM2 video, joint)','h3b_vlm_per_frame':'3b. extra: VLM per-frame (SmolVLM-500M)','h4_regex':'4. regex-generated prompts'}
fr={'source':src.astype('uint8'),**{k:frames[k].astype('uint8') for k in runs}}
def wrap(s,n=44):
    out=[];line=''
    for w in s.split():
        if len(line)+len(w)+1>n:out.append(line);line=w
        else:line=(line+' '+w).strip()
    return out+[line]
fps=json.loads((d0/'run_report.json').read_text())['fps'];H=64
with imageio.get_writer(str(W/'head_prompt_comparison.mp4'),fps=fps,codec='libx264',quality=9,pixelformat='yuv420p',macro_block_size=None) as wr:
    for i in range(len(src)):
        c=Image.new('RGB',(T*cols,(T+H)*nrow),'white');dr=ImageDraw.Draw(c)
        for kk,k in enumerate(order):
            x=(kk%cols)*T;y=(kk//cols)*(T+H);dr.text((x+3,y+2),LAB[k],font=font,fill='black')
            if k!='source':
                r=next(q for q in rows if q['name']==k);txt=f"src: \"{r['source_prompt']}\"  tgt: \"{r['target_prompt']}\""
                for li,l in enumerate(wrap(txt)[:3]):dr.text((x+3,y+16+13*li),l,font=font,fill='black')
            c.paste(Image.fromarray(fr[k][i]).resize((T,T),Image.Resampling.LANCZOS),(x,y+H))
        wr.append_data(np.asarray(c))
        if i==len(src)//2:c.save(W/'head_prompt_still.png')
sel=(0,5,10,15);g=Image.new('RGB',(T*len(sel),(T+16)*len(order)),'white');dg=ImageDraw.Draw(g)
for rr,k in enumerate(order):
    dg.text((3,rr*(T+16)+2),LAB[k],font=font,fill='black')
    for cc,i in enumerate(sel):g.paste(Image.fromarray(fr[k][i]).resize((T,T),Image.Resampling.LANCZOS),(cc*T,rr*(T+16)+16))
g.save(W/'head_prompt_frames_grid.png');print('HEAD_PROMPT_EVAL_DONE')
