"""Derive the bear-to-tiger versions of the dense-sampling scripts from the flower originals.

Writes dense_bear/*.py. Only task-specific strings and output names change; the experiment logic is identical.
"""
from pathlib import Path
HERE=Path(__file__).resolve().parent;OUT=HERE/'dense_bear';OUT.mkdir(exist_ok=True)
KEEP='\0KEEP\0'
FLOWER_CFG=("video_path='/kaggle/working/clips/flower.mp4'","video_path='/kaggle/working/clips/bear_dense.mp4'")
def rename(text):
    text=text.replace('dense_baseline',KEEP).replace('dense_','dense_bear_').replace('dense-results','dense-bear-results').replace('dense_bear_runs','dense_bear_runs')
    return text.replace(KEEP,'dense_baseline')
def edit_worker(t):
    t=t.replace(*FLOWER_CFG)
    t=t.replace("source_prompt='a red flower bud on a green stem with purple-edged leaves, blurred garden background'","source_prompt='a brown bear walking on the rock against a wall'")
    t=t.replace("target_prompt='a blue flower bud on a green stem with purple-edged leaves, blurred garden background'","target_prompt='a tiger walking on the rock against a wall'")
    t=t.replace("edit_words=['flower','bud']","edit_words=['bear']").replace("mask_prompt='flower bud'","mask_prompt='bear'")
    t=t.replace("self_replace=.7,cross_replace=.5","self_replace=.4,cross_replace=.3").replace("blend_dilate=1","blend_dilate=2")
    t=t.replace("clip_seconds=1.,","clip_seconds=1.67,")  # 40 native DAVIS frames at 24 fps
    assert 'flower' not in t,'flower left in worker'
    return t
def edit_controller(t):
    old='("repo_head",8)]]'
    assert old in t
    return t.replace(old,'("repo_head",8),("baseline",8)]]')  # flower run reused baseline__08; bear needs it fresh
def edit_report(t):
    t=t.replace('Flower red→blue','Bear→tiger (brown bear walking on a rock wall → tiger)')
    t=t.replace('<h1>Denser sampling, same source interval</h1>','<h1>Denser sampling, same source interval: bear → tiger</h1>')
    return t
for name in ('dense_worker.py','dense_controller.py','dense_common.py','dense_mosaic.py','dense_report.py'):
    t=(HERE/name).read_text()
    if name=='dense_worker.py':t=edit_worker(t)
    if name=='dense_report.py':t=edit_report(t)
    if name=='dense_controller.py':t=edit_controller(t)
    (OUT/rename(name)).write_text(rename(t))
    print('wrote',OUT/rename(name))
