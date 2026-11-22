import os
import json,base64,html,subprocess,csv
from pathlib import Path
from IPython.display import display,HTML
W=Path('/kaggle/working');P=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));py='/tmp/video_editing_runtime/modern_venv/bin/python'
refs=json.loads((W/'early_references.json').read_text());PAIRS={'bear':['clean','confident'],'fox':['clean','keyframe'],'flower':['clean','flow_latent']}
ffmpeg=subprocess.check_output([py,'-c','import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())'],text=True).strip()
rows=[];sections=[];validation={}
for clip,methods in PAIRS.items():
 metrics=json.loads((W/f'early_{clip}_metrics.json').read_text())['runs'];temporal=json.loads((W/f'early_{clip}_temporal_metrics.json').read_text());baseline=f'{clip}__baseline__00'
 delta={k:metrics[baseline][k]-refs[clip]['baseline'][k] for k in ('warp_error','foreground_change','clip_text_target','clip_directional','background_psnr_db')}
 assert max(abs(v) for v in delta.values())<.01,(clip,delta)
 assert abs(temporal[baseline]['foreground_warp']['mean']-refs[clip]['baseline']['foreground_warp'])<.01
 validation[clip]=delta
 ordered=[(baseline,W/'early_runs'/baseline,'baseline',0)]
 for method in methods:
  for n in (4,8,12):ordered.append((f'{clip}__{method}__{n:02d}',W/'early_runs'/f'{clip}__{method}__{n:02d}',method,n))
  ordered.append((None,None,method,20))
 tiles=[];mosaic=[]
 for name,run,method,n in ordered:
  if run is not None:
   report=json.loads((run/'run_report.json').read_text());stats=report['motion_stats'];count=sum(stats[k] for k in ('latent_updates','keyframe_updates','feature_updates','attention_updates'))
   assert count==n,(name,count,n)
   detailcode="from pathlib import Path;import cv2,numpy as np;from PIL import Image; p=Path("+repr(str(run))+");v=[]\nfor f,m in zip(sorted((p/'edited_frames').glob('*.png')),sorted((p/'masks').glob('*.png'))):\n a=np.asarray(Image.open(f).convert('L')).astype(np.float32);keep=cv2.erode((np.asarray(Image.open(m).convert('L'))>128).astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool);v.append(float(np.abs(cv2.Laplacian(a,cv2.CV_32F))[keep].mean()))\nprint(float(np.mean(v)))"
   edge=float(subprocess.check_output([py,'-c',detailcode],text=True))
   if n==0:baseedge=edge
   m=metrics[name];error=temporal[name]['foreground_warp']['mean'];preview=run/'preview.mp4'
   subprocess.run([ffmpeg,'-y','-loglevel','error','-i',str(run/'comparison.mp4'),'-vf','scale=768:-2','-c:v','libx264','-crf','22','-an',str(preview)],check=True)
   row=dict(clip=clip,method=method,steps=n,intervention_stats=stats,foreground_warp=error,edge_detail_retained_percent=100*edge/baseedge,**m)
  else:
   row=dict(refs[clip][method]);row.update(clip=clip,method=method,steps=20)
   preview=W/f'early_reference__{clip}__{method}.mp4'
  row['error_reduction_percent']=100*(1-row['foreground_warp']/temporal[baseline]['foreground_warp']['mean']);row['edit_magnitude_retained_percent']=100*row['foreground_change']/metrics[baseline]['foreground_change'];rows.append(row)
  label='baseline' if n==0 else f'{method}: first {n}/20'
  data=base64.b64encode(preview.read_bytes()).decode();tiles.append(f'<div><b>{html.escape(label)}</b><br><video controls loop muted playsinline width="480" src="data:video/mp4;base64,{data}"></video></div>')
  # Extract the edited half of each paired preview for a synchronized grid.
  mosaic.append(dict(label=label,video=str(preview)))
 (W/f'early_{clip}_mosaic.json').write_text(json.dumps(mosaic))
 subprocess.run([py,str(W/'early_mosaic.py'),clip],check=True)
 video=base64.b64encode((W/f'early_{clip}_comparison.mp4').read_bytes()).decode()
 sections.append(f'<h2>{clip}: early-step correction</h2><video controls loop muted playsinline width="960" style="max-width:100%" src="data:video/mp4;base64,{video}"></video><div style="display:grid;grid-template-columns:repeat(2,minmax(480px,1fr));gap:12px">'+''.join(tiles)+'</div>')
cols=['clip','method','steps','foreground_warp','error_reduction_percent','edge_detail_retained_percent','edit_magnitude_retained_percent','clip_directional','clip_text_target']
report='<h1>Initial denoising steps only</h1><p>20 denoising steps total. Corrections start at step zero and stop after exactly 4, 8 or 12 updates. Base attention schedules unchanged. Full 20-step controls reuse previous completed experiments and embedded videos; fresh baselines matched their prior metrics within 0.01. Edge detail is a contrast/texture proxy, not a ghosting score. One seed, eight frames per clip.</p>'+''.join(sections)
report+='<table border=1><tr>'+''.join('<th>'+c+'</th>' for c in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(round(r[c],4) if isinstance(r[c],float) else r[c]))+'</td>' for c in cols)+'</tr>' for r in rows)+'</table>'
(W/'early_summary.json').write_text(json.dumps(rows,indent=2));(W/'early_validation.json').write_text(json.dumps(validation,indent=2));(W/'early_report.html').write_text(report)
with (W/'early_summary.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},cells=[dict(cell_type='code',id='results',metadata={},execution_count=1,source='from IPython.display import HTML,display\nfrom pathlib import Path\ndisplay(HTML(Path("/kaggle/working/early_report.html").read_text()))',outputs=[dict(output_type='display_data',metadata={},data={'text/html':report,'text/plain':'Early-step schedule comparison'})])]);(W/'early-results.ipynb').write_text(json.dumps(nb));display(HTML(report));print('REPORT_COMPLETE',len(rows))
