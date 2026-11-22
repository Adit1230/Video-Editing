"""Temporal-consistency ablation: baseline vs multi-anchor attention vs + temporal mask smoothing + pixel composite.

Clips: flower (red -> blue bud, attention mask) and bear -> tiger (Grounded-SAM 2 mask), same settings as the demo sweep.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
SWEEP = HERE.parent / 'kaggle_demo_sweep' / 'build_notebooks.py'
ns = {'__file__': str(SWEEP)}
_sweep = SWEEP.read_text(encoding='utf-8')
exec(_sweep.split("LOCAL = [")[0], ns)
SETUP = _sweep.split("SETUP = r'''")[1].split("'''")[0]
DATA = _sweep.split("DATA = r'''")[1].split("'''")[0]
CLIPS = {k: ns['CLIPS'][k] for k in ('flower', 'bear')}

TC = dict(temporal_constraint=True, temporal_strength=4., temporal_colour_weight=1., temporal_edge_weight=1.,
          temporal_iterations=300)
JOBS = [dict(name='bear_tiger_sam__temporal_constraint', clip='bear', source=ns['SOURCE']['bear'],
             target='a tiger walking on the rock against a wall', edit_words=['bear'], mask_backend='grounded_sam2',
             settings=dict(ns['OBJECT'], **TC, stream_profile=False))]

RUN = r'''
import json, time, subprocess
from pathlib import Path
base = json.loads((PROJECT / 'configs' / 'improved_sd14.json').read_text())
RUNS = WORK / 'ablation'; RUNS.mkdir(exist_ok=True)
for j in JOBS:
    out = RUNS / j['name']
    c = dict(base, video_url='', video_path=str(clip_path(j['clip'])), clip_seconds=1.0, start_frame=0, frame_stride=1,
             frames=8, size=512, steps=30, inversion_iterations=3, seed=0, source_prompt=j['source'], target_prompt=j['target'],
             edit_words=j['edit_words'], mask_backend=j['mask_backend'], mask_prompt=' '.join(j['edit_words']),
             cache_path='/tmp/fz_cache', mask_cache_path='/tmp/fz_mask_cache', keep_cache=True, reuse_cache=True,
             cache_keep_runs=3, output_dir=str(out), edit_profile='improved', negative_prompt='', reconstruct=False)
    c.update(j['settings'])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'request.json').write_text(json.dumps(c, indent=2))
    start = time.time()
    with (out / 'log.txt').open('w') as log:
        code = subprocess.run([str(python), str(PROJECT / 'launch.py'), '--config', str(out / 'request.json')],
                              cwd=PROJECT, env=ENV, stdout=log, stderr=subprocess.STDOUT).returncode
    print(j['name'], 'exit', code, f'{time.time() - start:.0f}s', flush=True)
    if code:
        print((out / 'log.txt').read_text()[-3000:], flush=True)
        continue
    subprocess.run([str(python), str(PROJECT / 'metrics.py'), str(out), '--output', str(out / 'metrics.json')],
                   cwd=PROJECT, env=ENV)
rows = []
for j in JOBS:
    m = RUNS / j['name'] / 'metrics.json'
    if m.exists():
        rows.append(dict(name=j['name'], **{k: v for k, v in json.loads(m.read_text()).items() if isinstance(v, (int, float))}))
(WORK / 'ablation_metrics.json').write_text(json.dumps(rows, indent=2))
for r in rows:
    print(r, flush=True)
print('ABLATION_DONE', flush=True)
'''


def cell(source):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': source.strip()}


cells = [
    {'cell_type': 'markdown', 'metadata': {}, 'source': '# FateZero + temporal-change constraint\n'
     'bear -> tiger with the edited frames constrained to change like the source frames (one run; the unconstrained edit is saved alongside).'},
    cell(SETUP),
    cell(f'CLIPS = {CLIPS!r}\nJOBS = {JOBS!r}\n' + DATA.strip()),
    cell(RUN),
]
for i, c in enumerate(cells):
    c['id'] = f'cell-{i:02d}'
nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                   'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
(HERE / 'fatezero-temporal-constraint.ipynb').write_text(json.dumps(nb, indent=1), encoding='utf-8')
(HERE / 'kernel-metadata.json').write_text(json.dumps({
    'id': '<kaggle-user>/fatezero-temporal-constraint', 'title': 'FateZero Temporal Constraint',
    'code_file': 'fatezero-temporal-constraint.ipynb', 'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
    'enable_gpu': True, 'enable_tpu': False, 'enable_internet': True,
    'dataset_sources': ['<kaggle-user>/fatezero-video-editing-code-v4'], 'kernel_sources': [],
    'competition_sources': [], 'model_sources': [], 'machine_shape': 'NvidiaTeslaT4'}, indent=2), encoding='utf-8')
print('wrote', len(cells), 'cells,', len(JOBS), 'jobs')
