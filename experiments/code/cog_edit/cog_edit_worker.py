"""Masked bear -> tiger edits on CogVideoX-2B: source path (replay vs stored inversion states), rows and blocks of attention fusion.

Common to all five: 17 frames, 320 px, 25 steps, 3 fixed-point inversion iterations, guidance 7.5 with negative prompt = source prompt,
Grounded-SAM 2 mask ('bear'), mask latent blend on, self_replace 0.4, cross_replace 0.3, seed 0. Only the three listed knobs differ.
"""
import os,json,subprocess,time,argparse
from pathlib import Path
PROJECT=Path(os.environ.get('FZ_CODE','/tmp/fz_code'));RUNS=Path('/kaggle/working/cog_edit_runs');RUNS.mkdir(exist_ok=True)
python=Path('/tmp/video_editing_runtime/modern_venv/bin/python')
ROWS=5*20*20   # 2000 = 5 latent frames x 20 x 20 video tokens (17 frames -> 5 latent frames; 320 px / 16)
CONFIGS={
 'e1_original':dict(),                                                                                    # repo method: replay source path, blocks 0/10/20, automatic rows
 'e2_inversion':dict(source_trajectory='inversion'),                                                      # + stored inversion states as the source path
 'e3_replay_allrows':dict(attention_max_queries=ROWS),                                                    # replay, rows requested explicitly
 'e4_inversion_allrows':dict(source_trajectory='inversion',attention_max_queries=ROWS),                  # inversion states, rows requested explicitly
 # background pinned to the stored inversion states, attention maps still from the replay (decouples the two jobs)
 'e6_anchor_only':dict(source_trajectory='anchor'),
 # stored inversion states, no attention fusion at all
 'e7_inversion_nofusion':dict(source_trajectory='inversion',self_replace=0.,cross_replace=0.),
 'e5_inversion_allrows_allblocks':dict(source_trajectory='inversion',attention_max_queries=ROWS,attention_layers=list(range(30))),
}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--gpu',default='0');ap.add_argument('--jobs',nargs='+',default=list(CONFIGS));args=ap.parse_args();gpu=args.gpu
    env=os.environ.copy();env.update(PYTHONNOUSERSITE='1',TOKENIZERS_PARALLELISM='false',HF_HOME='/tmp/video_editing_runtime/huggingface',CUDA_VISIBLE_DEVICES=gpu,PYTHONUNBUFFERED='1',SAM2_BUILD_CUDA='0');env.pop('PYTHONPATH',None)
    for name in args.jobs:
        out=RUNS/f'{name}__17'
        if (out/'DONE').exists():print('SKIP',name,flush=True);continue
        out.mkdir(exist_ok=True)
        c=json.loads((PROJECT/'configs/improved_cogvideox_2b.json').read_text())
        c.update(video_path='/kaggle/working/clips/bear_dense.mp4',video_url='',clip_seconds=1.67,start_frame=0,frame_stride=1,frames=17,seed=0,
            source_prompt='a brown bear walking on the rock against a wall',target_prompt='a tiger walking on the rock against a wall',edit_words=['bear'],
            mask_backend='grounded_sam2',mask_prompt='bear',self_replace=.4,cross_replace=.3,blend_dilate=2,cache_path='/tmp/fz_motion_cache_'+gpu,
            mask_cache_path='/tmp/fz_mask_cache',output_dir=str(out),reconstruct=True)
        c.update(CONFIGS[name])
        (out/'request.json').write_text(json.dumps(c,indent=2))
        started=time.time();print('START',name,'GPU',gpu,flush=True)
        with (out/'log.txt').open('w') as log:
            p=subprocess.run([str(python),str(PROJECT/'launch.py'),'--config',str(out/'request.json')],cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:print((out/'log.txt').read_text()[-3000:],flush=True);raise RuntimeError(name)
        print('DONE',name,round(time.time()-started),'seconds',flush=True);(out/'DONE').write_text(str(time.time()))
    print('WORKER_COMPLETE',flush=True)
if __name__=='__main__':main()
