import json,base64,html,subprocess,csv
from pathlib import Path
from IPython.display import display,HTML
W=Path('/kaggle/working');R=W/'flower_runs'
subprocess.run(['/tmp/video_editing_runtime/modern_venv/bin/python',str(W/'flower_detail.py')],check=True)
details=json.loads((W/'flower_detail.json').read_text())
a=json.loads((W/'flower_metrics.json').read_text())['runs'];t=json.loads((W/'flower_temporal_metrics.json').read_text())
base=t['baseline']['foreground_warp']['mean'];base_change=a['baseline']['foreground_change'];rows=[];tiles=[]
ffmpeg=subprocess.check_output(['/tmp/video_editing_runtime/modern_venv/bin/python','-c','import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())'],text=True).strip()
for name,m in a.items():
 p=R/name;c=json.loads((p/'request.json').read_text());stats=json.loads((p/'run_report.json').read_text())['motion_stats'];v=t[name]['foreground_warp']['mean']
 updates=sum(stats[k] for k in ('latent_updates','attention_updates','feature_updates','keyframe_updates'))
 if c['motion_method']!='none':assert updates>0, f'{name}: intervention did not run'
 row=dict(name=name,method=c['motion_method'],strength=c['gaussian_strength'] if name.startswith('gaussian') else c['motion_strength'],foreground_warp=v,reduction_percent=100*(base-v)/base,foreground_change_retained_percent=100*m['foreground_change']/base_change,applied_updates=updates,flower_stats=stats,edge_detail_retained_percent=details[name]["edge_detail_retained_percent"],**m);rows.append(row)
 preview=p/'preview.mp4'
 subprocess.run([ffmpeg,'-y','-loglevel','error','-i',str(p/'comparison.mp4'),'-vf','scale=768:-2','-c:v','libx264','-crf','22','-an',str(preview)],check=True)
 data=base64.b64encode(preview.read_bytes()).decode()
 tiles.append(f'<div><b>{html.escape(name)}</b> — error {v:.2f}; edit magnitude retained {row["foreground_change_retained_percent"]:.1f}%<br><video controls loop muted playsinline width="480" src="data:video/mp4;base64,{data}"></video></div>')
subprocess.run(['/tmp/video_editing_runtime/modern_venv/bin/python',str(W/'flower_mosaic.py')],check=True)
mosaic=base64.b64encode((W/'flower_comparison.mp4').read_bytes()).decode()
report='<h2>Anti-ghosting comparison: red to blue flower</h2><p>Clean correction preserves the model noise direction. Confident correction rejects appearance/displacement disagreements. Single-mid chooses one fixed donor and applies during 20–70% of denoising. Fresh GPU runs: eight frames, 512px, 20 DDIM steps, two inversion iterations, seed 0. Fixed GroundedSAM2 masks; self/reference/previous attention. RAFT-small source correspondences at 256px for flow methods; forward/backward rejection. These are lightweight extensions, not reproductions of FLATTEN, TokenFlow or Rerender A Video.</p><h3>Synchronized edited-video comparison</h3><video controls loop muted playsinline width="1280" style="max-width:100%" src="data:video/mp4;base64,'+mosaic+'"></video><h3>Individual source/edit comparisons: source left, edit right</h3><div style="display:grid;grid-template-columns:repeat(2,minmax(480px,1fr));gap:12px">'+''.join(tiles)+'</div>'
cols=['name','strength','foreground_warp','reduction_percent','foreground_change_retained_percent','clip_directional','clip_text_target','background_psnr_db','edge_detail_retained_percent','applied_updates']
report+='<table border="1"><tr>'+''.join('<th>'+x+'</th>' for x in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(round(r[k],4) if isinstance(r.get(k),float) else r.get(k,'')))+'</td>' for k in cols)+'</tr>' for r in rows)+'</table><p>Single short clip and seed. The segmentation mask includes foliage: aggregate foreground hue in the raw metrics is not a bud-only color measure. Edge detail is foreground absolute Laplacian relative to baseline: it measures contrast/texture as well as sharpness and does not directly measure ghosting. Temporal error uses Farneback flow, distinct from RAFT. Lower residual can reward blur or weaker edits. Review detail retention, ghosting and object identity in the videos.</p>'
(W/'flower_report.html').write_text(report);(W/'flower_summary.json').write_text(json.dumps(rows,indent=2))
with (W/'flower_summary.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},'cells':[{'cell_type':'markdown','id':'intro','metadata':{},'source':'# Flower consistency screening results\nSource, unblended baseline, flow_latent, keyframe, clean correction, confident clean correction, single-donor middle-step correction.'},{'cell_type':'code','id':'results','metadata':{},'execution_count':1,'source':'from IPython.display import HTML, display\nfrom pathlib import Path\ndisplay(HTML(Path("/kaggle/working/flower_report.html").read_text()))','outputs':[{'output_type':'display_data','data':{'text/html':report,'text/plain':'Motion consistency videos and metrics'},'metadata':{}}]}]}
(W/'flower-results.ipynb').write_text(json.dumps(nb));display(HTML(report));print(json.dumps([{k:r.get(k) for k in cols} for r in rows],indent=2))
