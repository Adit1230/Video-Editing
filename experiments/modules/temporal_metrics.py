"""Source-flow residuals on a fixed source mask; RGB units 0..255, lower is better.
Forward/backward flow agreement excludes occlusions. No smoothing is applied to edits.
"""
import sys
from pathlib import Path
# Experiment modules run against the code they were written for (motion hooks live only in that snapshot).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code_snapshots' / 'temporal_study'))
import json
from pathlib import Path
import cv2
import numpy as np
from metrics import frames,masks

def residuals(source,edited,region):
    values=[];coverage=[]
    for i in range(len(source)-1):
        a,b=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in source[i:i+2]]
        back=cv2.calcOpticalFlowFarneback(b,a,None,.5,3,21,3,5,1.1,0)
        forward=cv2.calcOpticalFlowFarneback(a,b,None,.5,3,21,3,5,1.1,0)
        h,w=a.shape;y,x=np.mgrid[:h,:w].astype(np.float32);mx,my=x+back[...,0],y+back[...,1]
        def warp(z):return cv2.remap(z,mx,my,cv2.INTER_LINEAR)
        valid=(mx>=0)&(mx<w-1)&(my>=0)&(my<h-1)&(np.linalg.norm(back+warp(forward),axis=-1)<1.5)
        valid &= region[i+1] & (warp(region[i].astype(np.float32))>.9)
        diff=np.abs(warp(edited[i]).astype(float)-edited[i+1].astype(float)).mean(-1)
        coverage.append(float(valid.mean()))
        if valid.any():values.append(float(diff[valid].mean()))
    return dict(mean=float(np.mean(values)) if values else None,per_pair=values,valid_fraction=float(np.mean(coverage)))

def evaluate(runs,output):
    runs=list(map(Path,runs));source=frames(runs[0]/'source_frames');n=len(source);size=source[0].shape[0]
    region=masks(runs[0],n,size)
    result={}
    src=residuals(source,source,region)
    for run in runs:
        other=frames(run/'source_frames')
        assert all(np.array_equal(a,b) for a,b in zip(source,other)) and len(other)==n
        assert np.array_equal(region,masks(run,n,size)), 'Masks must be fixed across variants'
        edited=frames(run/'edited_frames')
        fg=residuals(source,edited,region);bg=residuals(source,edited,~region)
        result[run.name]=dict(foreground_warp=fg,background_warp=bg,source_foreground_warp=src,
            foreground_excess_warp=None if fg['mean'] is None or src['mean'] is None else fg['mean']-src['mean'])
    Path(output).write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('runs',nargs='+');p.add_argument('--output',required=True)
    a=p.parse_args();evaluate(a.runs,a.output)
