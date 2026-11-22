"""Temporal-change constraint on the edited video (in the spirit of Bonneel et al., "Blind Video Temporal Consistency",
SIGGRAPH Asia 2015, and Lai et al., ECCV 2018, solved directly as an optimisation, no training).

Idea: between two neighbouring frames, the edited video should change the same way the source video changes, once
both are aligned by the source's optical flow. With W_t the backward warp from frame t into frame t+1:

    V_{t+1} - W_t(V_t)  ~=  S_{t+1} - W_t(S_t)          (the edit's change matches the source's change)

so motion, lighting and shading changes are copied from the source, and any extra frame-to-frame change (flicker) is
penalised. Each frame is kept close to its own edited result, both in colour and in spatial gradients (so stripes and
edges stay sharp instead of being averaged away):

    min_V  sum_t a*|V_t - E_t|^2 + b*|grad V_t - grad E_t|^2 + lam * c_t * |V_{t+1} - W_t(V_t) - (S_{t+1} - W_t(S_t))|^2

c_t is a flow-confidence weight (forward-backward cycle check), so occluded or badly tracked pixels are not forced.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _to_tensor(images, size, device):
    return torch.stack([torch.from_numpy(np.asarray(im.convert('RGB').resize((size, size), Image.LANCZOS)).copy())
                        for im in images]).permute(0, 3, 1, 2).float().div(255).to(device)


def _warp(x, flow):
    """x [N,C,H,W], flow [N,2,H,W] in pixels: sample x at (pixel + flow)."""
    n, _, h, w = x.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing='ij')
    gx = (xs[None] + flow[:, 0]) / (w - 1) * 2 - 1
    gy = (ys[None] + flow[:, 1]) / (h - 1) * 2 - 1
    return F.grid_sample(x, torch.stack([gx, gy], -1), mode='bilinear', padding_mode='border', align_corners=True)


def _grad(x):
    return x[..., :, 1:] - x[..., :, :-1], x[..., 1:, :] - x[..., :-1, :]


def constrain(edited, source, device='cuda', strength=4., colour_weight=1., edge_weight=1., iterations=300,
              cycle_tau=1., method='raft'):
    """edited, source: lists of PIL frames (same length). Returns (constrained PIL frames, stats dict)."""
    from flow_traj import _raft_flows, _farneback_flows
    size = edited[0].size[0]
    E, S = _to_tensor(edited, size, device), _to_tensor(source, size, device)
    try:
        fwd, bwd = (_raft_flows if method == 'raft' else _farneback_flows)(
            [im.convert('RGB').resize((size, size)) for im in source], device)
    except Exception as error:
        print('RAFT unavailable, using Farneback flow:', error, flush=True)
        fwd, bwd = _farneback_flows([im.convert('RGB').resize((size, size)) for im in source], device)
    bwd = torch.stack(bwd)  # flow from frame t+1 back to frame t, [F-1,2,H,W]
    fwd = torch.stack(fwd)  # flow from frame t to frame t+1
    # Confidence: following bwd then fwd should return to the start pixel.
    cycle = (bwd + _warp(fwd, bwd)).norm(dim=1, keepdim=True)
    conf = torch.exp(-(cycle / cycle_tau) ** 2)
    target_change = S[1:] - _warp(S[:-1], bwd)
    gx_e, gy_e = _grad(E)

    def temporal_error(V):
        return (conf * (V[1:] - _warp(V[:-1], bwd) - target_change) ** 2).mean().item()

    V = E.clone().requires_grad_(True)
    opt = torch.optim.Adam([V], lr=.01)
    for it in range(iterations):
        opt.zero_grad()
        gx, gy = _grad(V)
        loss = (colour_weight * ((V - E) ** 2).mean()
                + edge_weight * (((gx - gx_e) ** 2).mean() + ((gy - gy_e) ** 2).mean())
                + strength * (conf * (V[1:] - _warp(V[:-1], bwd) - target_change) ** 2).mean())
        loss.backward()
        opt.step()
        with torch.no_grad():
            V.clamp_(0, 1)
    V = V.detach()
    stats = dict(temporal_change_error_before=temporal_error(E), temporal_change_error_after=temporal_error(V),
                 source_temporal_change_error=0.0, mean_abs_change_from_edit=(V - E).abs().mean().item() * 255,
                 flow_confidence_mean=conf.mean().item())
    frames = [Image.fromarray((v.permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype('uint8')) for v in V]
    return frames, stats
