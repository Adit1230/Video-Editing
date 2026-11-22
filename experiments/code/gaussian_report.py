import json,base64,html,subprocess
from pathlib import Path
from IPython.display import display,HTML
W=Path('/kaggle/working');R=W/'gaussian_runs'
a=json.loads((W/'gaussian_metrics.json').read_text())['runs'];t=json.loads((W/'gaussian_temporal_metrics.json').read_text())
base=t['baseline']['foreground_warp']['mean'];rows=[];tiles=[]
ffmpeg=subprocess.check_output(['/tmp/video_editing_runtime/modern_venv/bin/python','-c','import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())'],text=True).strip()
for name,m in a.items():
 p=R/name;c=json.loads((p/'request.json').read_text());v=t[name]['foreground_warp']['mean']
 row=dict(name=name,strength=c['gaussian_strength'],sigma=c['gaussian_sigma'],radius=c['gaussian_radius'],end=c['gaussian_end'],foreground_warp=v,reduction_percent=100*(base-v)/base,**m);rows.append(row)
 preview=p/'preview.mp4'
 subprocess.run([ffmpeg,'-y','-loglevel','error','-i',str(p/'comparison.mp4'),'-vf','scale=768:-2','-c:v','libx264','-crf','22','-an',str(preview)],check=True)
 data=base64.b64encode(preview.read_bytes()).decode()
 tiles.append(f'<div><b>{html.escape(name)}</b> — foreground error {v:.2f}; change {row.get("foreground_change",0):.2f}<br><video controls loop muted playsinline width="480" src="data:video/mp4;base64,{data}"></video></div>')
subprocess.run(['/tmp/video_editing_runtime/modern_venv/bin/python',str(W/'gaussian_mosaic.py')],check=True)
report='<h2>Gaussian latent blending — bear to tiger</h2><p>Source left, edited right in each tile. Eight frames, 512 px, 20 DDIM steps, seed 0. All use self + reference + previous attention. Convolve source-relative edit latents across video frames at each selected denoising step; Gaussian weights normalized at boundaries and masked. No output-frame smoothing.</p><div style="display:grid;grid-template-columns:repeat(2, minmax(480px,1fr));gap:12px">'+''.join(tiles)+'</div>'
cols=['name','strength','sigma','radius','end','foreground_warp','reduction_percent','foreground_change','clip_directional','clip_text_target','background_psnr_db']
report+='<table border="1"><tr>'+''.join('<th>'+x+'</th>' for x in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(round(r[k],4) if isinstance(r.get(k),float) else r.get(k,'')))+'</td>' for k in cols)+'</tr>' for r in rows)+'</table><p>Single short clip and seed; lower flow residual may also reflect weaker edits or blur. Compare videos and CLIP/edit strength.</p>'
mosaic=base64.b64encode((W/'gaussian_comparison.mp4').read_bytes()).decode()
report='<h2>Synchronized comparison: all six edited videos</h2><video controls loop muted playsinline width=960 src="data:video/mp4;base64,'+mosaic+'"></video>'+report
(W/'gaussian_report.html').write_text(report)
(W/'gaussian_summary.json').write_text(json.dumps(rows,indent=2))
import csv
with (W/'gaussian_summary.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},'cells':[{'cell_type':'markdown','id':'intro','metadata':{},'source':'# Gaussian latent blending results\nSix configurations on one difficult object edit. See embedded videos and metrics below.'},{'cell_type':'code','id':'results','metadata':{},'execution_count':1,'source':'from IPython.display import HTML, display\nfrom pathlib import Path\ndisplay(HTML(Path("/kaggle/working/gaussian_report.html").read_text()))','outputs':[{'output_type':'display_data','data':{'text/html':report,'text/plain':'Gaussian blending videos and metrics'},'metadata':{}}]}]}
(W/'gaussian-results.ipynb').write_text(json.dumps(nb))
display(HTML(report))
print(json.dumps([{k:r.get(k) for k in cols} for r in rows],indent=2))
