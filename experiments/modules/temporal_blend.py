"""Gaussian temporal convolution of edit residuals, never mixing noise levels."""
import math
import torch

def gaussian_blend(edited, source, mask, strength=0., sigma=1., radius=1):
    """B,C,F,H,W; truncate and renormalize at endpoints, without wraparound.

    Smooth edit residual rather than source motion. Mask both donor and receiver
    so background residuals cannot leak into the edited region.
    """
    if not strength:return edited
    if edited.ndim!=5 or edited.shape!=source.shape:raise ValueError('Expected matching B,C,F,H,W latents')
    if not 0<=strength<=1 or sigma<=0 or radius<1:raise ValueError('Invalid Gaussian parameters')
    delta=edited.float()-source.float()
    weight=torch.ones_like(delta[:,:1]) if mask is None else mask.to(delta)[None,None].expand(delta.shape[0],1,*delta.shape[2:])
    total=torch.zeros_like(delta);denom=torch.zeros_like(weight)
    f=delta.shape[2]
    for offset in range(-radius,radius+1):
        if abs(offset)>=f:continue
        a,b=max(0,-offset),min(f,f-offset)
        g=math.exp(-.5*(offset/sigma)**2)
        total[:,:,a:b]+=g*delta[:,:,a+offset:b+offset]*weight[:,:,a+offset:b+offset]
        denom[:,:,a:b]+=g*weight[:,:,a+offset:b+offset]
    smooth=total/denom.clamp_min(1e-8)
    return (edited.float()+strength*weight*(smooth-delta)).to(edited)
