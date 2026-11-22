import ast,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
source=ast.parse((ROOT/'builders/build_demo_sweeps.py').read_text())
constants={}
for node in source.body:
    if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('SETUP','DATA','CLIPS'):
        constants[node.targets[0].id]=ast.literal_eval(node.value)
setup=constants['SETUP'].replace("assert len(candidates) == 1, f'Attach fatezero-video-editing-code-v2 (found {len(candidates)})'", "assert len(candidates) == 1, f'Attach IE643_GPT_data (found {len(candidates)})'")
overlays={name:(ROOT/'code'/name).read_text() for name in ('backends.py','attention_ext.py','options.py','run_extended.py','test_temporal_context.py','test_improvements.py','test_options.py','temporal_metrics.py','app.py')}
# Overlay before installing or invoking any project modules.
setup=setup.replace("WORK = Path('/kaggle/working');",f"OVERLAYS = {overlays!r}\nfor name, text in OVERLAYS.items(): (PROJECT/name).write_text(text)\nWORK = Path('/kaggle/working');")
setup+='''
subprocess.run([str(python), '-m', 'unittest', 'test_temporal_context', 'test_options', 'test_improvements', 'test_inversion', 'test_cache_manager'], cwd=PROJECT, env=ENV, check=True)
shutil.copytree(PROJECT, WORK/'experiment_code', dirs_exist_ok=True)
'''
run=r'''
import itertools
MODES=['self'+''.join('_'+v for v,yes in zip(('reference','previous','next'),bits) if yes) for bits in itertools.product((False,True),repeat=3)]
MODES=['legacy_reference']+MODES
JOBS=[('bear','a brown bear walking on the rock against a wall','a tiger walking on the rock against a wall',['bear'],.4,.3,2),
      ('cat','a black cat walking on the floor next to a wall','a ginger cat walking on the floor next to a wall',['cat'],.7,.5,1),
      ('squirrel','a squirrel is eating a carrot','a squirrel is eating an eggplant',['carrot'],.4,.3,2)]
all_runs={}; failures=[]
for clip,src,tgt,words,sr,cr,dilate in JOBS:
    all_runs[clip]=[]
    for mode in MODES:
        name=f'{clip}__{mode}';out=RUNS/name;out.mkdir(exist_ok=True)
        c=json.loads((PROJECT/'configs/improved_sd14.json').read_text())
        c.update(video_path=str(clip_path(clip)),video_url='',clip_seconds=1.,start_frame=0,frame_stride=1,
            frames=8,size=512,steps=30,inversion_iterations=3,seed=0,source_prompt=src,target_prompt=tgt,
            edit_words=words,mask_backend='grounded_sam2',mask_prompt=' '.join(words),
            self_replace=sr,cross_replace=cr,guidance=7.5,blend_dilate=dilate,
            self_attention_context=mode,sparse_least_channel=640,
            cache_path='/tmp/fz_cache',mask_cache_path='/tmp/fz_mask_cache',keep_cache=False,reuse_cache=False,
            attention_storage='stream',attention_heads=0,attention_max_queries=1024,attention_query_chunk=128,
            cache_reserve_gib=2.,stream_cache_gpu_gib=1.,stream_gpu_reserve_gib=5.,stream_profile=False,
            output_dir=str(out),reconstruct=False,runtime='modern')
        (out/'request.json').write_text(json.dumps(c,indent=2))
        start=time.time();print('START',name,flush=True)
        with (out/'log.txt').open('w') as log:
            result=subprocess.run([str(python),str(PROJECT/'launch.py'),'--config',str(out/'request.json')],cwd=PROJECT,env=ENV,stdout=log,stderr=subprocess.STDOUT)
        print('FINISH',name,result.returncode,round(time.time()-start),'seconds',flush=True)
        if result.returncode:
            print((out/'log.txt').read_text()[-5000:],flush=True);failures.append(name)
        else:all_runs[clip].append(out)
        (WORK/'progress.json').write_text(json.dumps(dict(completed={k:[str(p) for p in v] for k,v in all_runs.items()},failures=failures),indent=2))
'''
report=r'''
import pandas as pd,base64,html
from IPython.display import display,HTML
rows=[]
for clip,runs in all_runs.items():
    if not runs:continue
    for module,filename in [('metrics.py','metrics'),('temporal_metrics.py','temporal')]:
        result=subprocess.run([str(python),str(PROJECT/module),*[str(p) for p in runs],'--output',str(WORK/f'{clip}_{filename}.json')],cwd=PROJECT,env=ENV,capture_output=True,text=True)
        print(result.stdout[-5000:]);print(result.stderr[-2000:]);result.check_returncode()
    standard=json.loads((WORK/f'{clip}_metrics.json').read_text())['runs']
    temporal=json.loads((WORK/f'{clip}_temporal.json').read_text())
    for run in runs:
        m=standard[run.name];t=temporal[run.name]
        rows.append(dict(clip=clip,mode=run.name.split('__')[1],**m,
            foreground_warp=t['foreground_warp']['mean'],foreground_excess_warp=t['foreground_excess_warp'],
            foreground_valid_fraction=t['foreground_warp']['valid_fraction']))
    # Embedded videos survive notebook publication and need no server or expiring links.
    tiles=[]
    for run in runs:
        preview=run/'comparison_preview.mp4'
        ffmpeg=subprocess.check_output([str(python),'-c','import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())'],env=ENV,text=True).strip()
        subprocess.run([ffmpeg,'-y','-loglevel','error','-i',str(run/'comparison.mp4'),'-vf','scale=768:-2',
            '-c:v','libx264','-crf','24','-preset','fast','-an','-movflags','+faststart',str(preview)],check=True)
        data=base64.b64encode(preview.read_bytes()).decode()
        tiles.append(f'<div><b>{html.escape(run.name.split("__")[1])}</b><br><video controls loop muted playsinline width="480" src="data:video/mp4;base64,{data}"></video></div>')
    display(HTML(f'<h3>{clip}: source left / edit right in each tile</h3><button onclick="this.parentElement.querySelectorAll(\'video\').forEach(v=>{{v.currentTime=0;v.play()}})">Play all from start</button><div style="display:grid;grid-template-columns:repeat(2,minmax(480px,1fr));gap:12px">'+''.join(tiles)+'</div>'))
df=pd.DataFrame(rows);df.to_csv(WORK/'temporal_ablation_metrics.csv',index=False)
display(df.sort_values(['clip','foreground_warp']))
# Relative-to-baseline deltas per clip, then equally weighted across clips.
for col in ['foreground_warp','warp_error','clip_directional','clip_text_target','background_psnr_db','foreground_change']:
    baseline=df[df['mode']=='legacy_reference'].set_index('clip')[col]
    df[col+'_delta']=df[col]-df['clip'].map(baseline)
display(df.groupby('mode')[[c for c in df if c.endswith('_delta')]].mean().sort_values('foreground_warp_delta'))
assert not failures, f'Incomplete runs: {failures}'
print('SWEEP_COMPLETE',flush=True)
'''
cells=[]
def cell(kind,text):cells.append(dict(cell_type=kind,metadata={},source=text,**(dict(execution_count=None,outputs=[]) if kind=='code' else {})))
cell('markdown', '# Localized edit temporal-attention ablation\n27 GPU runs: three source clips × old baseline plus all eight self/reference/previous/next combinations. Every new mode includes self in every spatial self-attention layer. Unique valid frames only; no wraparound. Same source frames, prompts, segmentation masks, seed, scheduler and edit controls within each clip. SD1.4, 512px, eight frames, 30 steps, three inversion iterations. Full attention heads, source-map recording bounded to 1024 spatial queries.\n\nCompare foreground flow residuals (occlusion-filtered), CLIP direction/target alignment, foreground change, background PSNR and whole-frame temporal metrics. Low flicker alone can reward a failed edit. Farneback flow is approximate. This is a single-seed ablation, not a universal quality claim.')
cell('code',setup)
cell('code','CLIPS = '+repr(constants['CLIPS'])+'\n'+constants['DATA'])
cell('code',run)
cell('code',report)
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
for i,c in enumerate(cells):c['id']=f'temporal-{i}'
folder=ROOT.parent/'kaggle/kernels/aditprabhu__ie643-gpt'
(folder/'ie643-gpt.ipynb').write_text(json.dumps(nb,indent=1));(ROOT/'notebooks/temporal-attention-ablation.ipynb').write_text(json.dumps(nb,indent=1))
p=folder/'kernel-metadata.json';meta=json.loads(p.read_text());meta.update(enable_gpu=True,machine_shape='NvidiaTeslaT4');p.write_text(json.dumps(meta,indent=2))
print(folder)
