"""Optical-flow patch trajectories for flow-guided attention (FLATTEN, Cong et al., ICLR 2024).

For every latent patch (frame i, position p) we follow the source video's optical flow forwards and backwards and
record where that patch lies in every other frame j. Flow-guided attention then lets each patch attend only to the
patches on its own trajectory, so the same physical point is denoised consistently across frames.

Flow: RAFT-large from torchvision (Teed & Deng, ECCV 2020); Farneback (OpenCV) is the fallback.
Occlusions: a step is kept only if the forward-backward flow check passes (error below half a patch); once a trajectory
breaks, later frames are marked invalid and that patch simply does not attend to them.
"""
import numpy as np
import torch
import torch.nn.functional as F


def _raft_flows(images, device):
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    weights = Raft_Large_Weights.DEFAULT
    model = raft_large(weights=weights).to(device).eval()
    x = torch.stack([torch.from_numpy(np.asarray(im)).permute(2, 0, 1) for im in images]).float().to(device)
    x = x / 127.5 - 1
    fwd, bwd = [], []
    with torch.inference_mode():
        for k in range(len(images) - 1):
            a, b = x[k:k+1], x[k+1:k+2]
            fwd.append(model(a, b)[-1][0].float())
            bwd.append(model(b, a)[-1][0].float())
    del model
    torch.cuda.empty_cache()
    return fwd, bwd


def _farneback_flows(images, device):
    import cv2
    gray = [cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY) for im in images]
    def flow(a, b):
        f = cv2.calcOpticalFlowFarneback(a, b, None, .5, 4, 21, 5, 7, 1.5, 0)
        return torch.from_numpy(f).permute(2, 0, 1).float().to(device)
    return ([flow(gray[k], gray[k+1]) for k in range(len(gray) - 1)],
            [flow(gray[k+1], gray[k]) for k in range(len(gray) - 1)])


def _sample(flow, pos, size):
    """flow [2,H,W] in pixels, pos [N,2] (x,y) pixels -> flow at pos [N,2]."""
    h, w = size
    grid = torch.stack([pos[:, 0] / (w - 1) * 2 - 1, pos[:, 1] / (h - 1) * 2 - 1], -1).view(1, 1, -1, 2)
    return F.grid_sample(flow[None], grid, mode='bilinear', padding_mode='border', align_corners=True)[0, :, 0].T


def _smooth_in_mask(flow, m, sigma):
    """Normalised convolution: Gaussian-average the flow using only pixels inside the soft mask m [H,W]."""
    r = int(3 * sigma)
    x = torch.arange(-r, r + 1, device=flow.device, dtype=torch.float32)
    g = torch.exp(-x ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    def blur(t):  # t [C,H,W]
        t = F.conv2d(F.pad(t[:, None], (r, r, 0, 0), mode='replicate'), g.view(1, 1, 1, -1))
        return F.conv2d(F.pad(t, (0, 0, r, r), mode='replicate'), g.view(1, 1, -1, 1))[:, 0]
    return blur(flow * m) / blur(m[None]).clamp_min(1e-4)


def mask_motion(fwd, bwd, masks, sigma):
    """Per-pixel motion field guided by the tracked object mask.

    Inside the object each pixel's next move is the flow averaged over nearby object pixels only, so fur texture and
    background motion cannot leak into the object's path; outside it the raw flow is kept. masks: [F,H,W] in [0,1]."""
    def fuse(flows, src):
        out = []
        for k, flow in enumerate(flows):
            m = masks[src(k)]
            out.append(m * _smooth_in_mask(flow, m, sigma) + (1 - m) * flow)
        return out
    return fuse(fwd, lambda k: k), fuse(bwd, lambda k: k + 1)


def trajectories(images, grids=(64, 32, 16, 8), device='cuda', method='raft', masks=None, motion_sigma=12.,
                 mask_paths=False, paths_out=None):
    """Return {side: (index [F,N,F] long, valid [F,N,F] bool)} for square latent grids of the given sides.

    masks [F,H,W] (optional): object masks. With them the flow inside the object is replaced by a mask-smoothed motion
    field, and with mask_paths a path that starts on the object is cut as soon as it leaves the tracked mask."""
    try:
        fwd, bwd = (_raft_flows if method == 'raft' else _farneback_flows)(images, device)
        used = method
    except Exception as error:  # no weights download, old torchvision, ...
        print('RAFT unavailable, using Farneback flow:', error, flush=True)
        fwd, bwd = _farneback_flows(images, device)
        used = 'farneback'
    f = len(images)
    H, W = fwd[0].shape[-2:]
    if masks is not None:
        masks = F.interpolate(masks.float().to(device)[:, None], size=(H, W), mode='bilinear', align_corners=False)[:, 0]
        if motion_sigma:
            fwd, bwd = mask_motion(fwd, bwd, masks, motion_sigma)
            used += f'+mask-motion(sigma {motion_sigma:g})'
    if paths_out is not None:
        try:
            draw_paths(images, fwd, masks, paths_out)
        except Exception as error:
            print('motion path video failed:', error, flush=True)
    out = {}
    for g in grids:
        cell_w, cell_h = W / g, H / g
        ys, xs = torch.meshgrid(torch.arange(g, device=device), torch.arange(g, device=device), indexing='ij')
        start = torch.stack([(xs.flatten() + .5) * cell_w, (ys.flatten() + .5) * cell_h], -1)
        n = g * g
        index = torch.empty(f, n, f, dtype=torch.long, device=device)
        valid = torch.zeros(f, n, f, dtype=torch.bool, device=device)
        tol = .5 * min(cell_w, cell_h)
        def to_index(pos):
            cx = (pos[:, 0] / cell_w).floor().clamp(0, g - 1).long()
            cy = (pos[:, 1] / cell_h).floor().clamp(0, g - 1).long()
            return cy * g + cx
        for i in range(f):
            index[i, :, i] = torch.arange(n, device=device)
            valid[i, :, i] = True
            for direction, flows, back in ((1, fwd, bwd), (-1, bwd, fwd)):
                pos, alive, j = start.clone(), torch.ones(n, dtype=torch.bool, device=device), i
                in_object = None
                if mask_paths and masks is not None:
                    in_object = _sample(masks[i][None], pos, (H, W))[:, 0] > .5
                while 0 <= j + direction < f:
                    k = j if direction == 1 else j - 1  # flow index between frames j and j+direction
                    new = pos + _sample(flows[k], pos, (H, W))
                    err = (new + _sample(back[k], new, (H, W)) - pos).norm(dim=-1)
                    inside = (new[:, 0] >= 0) & (new[:, 0] <= W - 1) & (new[:, 1] >= 0) & (new[:, 1] <= H - 1)
                    alive = alive & inside & (err < tol)
                    if in_object is not None:  # a path that starts on the object must stay on the tracked object
                        alive = alive & (~in_object | (_sample(masks[j + direction][None], new, (H, W))[:, 0] > .5))
                    j += direction
                    pos = new
                    index[i, :, j] = to_index(pos)
                    valid[i, :, j] = alive
        out[g] = (index, valid)
        print(f'flow trajectories {g}x{g} ({used}): {valid.float().mean().item():.1%} of frame pairs tracked', flush=True)
    return out


def flow_attention(q, k, v, index, valid, frames, scale):
    """q,k,v: [b, heads, n, d] (b = batch*frames, per-frame keys/values). Each query attends to the keys of its own
    trajectory in all frames. Returns [b, heads, n, d]."""
    b, h, n, d = q.shape
    B, f = b // frames, frames
    def per_video(x):  # -> B,h,f*n,d
        return x.reshape(B, f, h, n, d).transpose(1, 2).reshape(B, h, f * n, d)
    k, v = per_video(k), per_video(v)
    flat = (torch.arange(f, device=q.device).view(1, 1, f) * n + index).reshape(-1)  # (f_i, n, f_j)
    qv = q.reshape(B, f, h, n, d).transpose(1, 2)  # B,h,f,n,d
    out = torch.empty_like(qv)
    chunk = max(1, 2**24 // (B * h * f * d))  # bound memory of the gathered keys/values (~64 MB in fp16)
    bias = torch.zeros(valid.shape, dtype=q.dtype, device=q.device).masked_fill(~valid, float('-inf'))
    for i in range(f):
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            sel = flat.view(f, n, f)[i, s:e].reshape(-1)
            kk = k[:, :, sel].view(B, h, e - s, f, d)
            vv = v[:, :, sel].view(B, h, e - s, f, d)
            score = (qv[:, :, i, s:e, None] * kk).sum(-1).float() * scale + bias[i, s:e].float()
            out[:, :, i, s:e] = (score.softmax(-1).to(vv.dtype)[..., None] * vv).sum(-2)
    return out.transpose(1, 2).reshape(b, h, n, d)


def draw_paths(images, fwd, masks, path, step=24):
    """Visualise each pixel's next move: grid points in frame 0 (inside the mask, if any) followed along the motion
    field, drawn as trails plus an arrow (exaggerated 3x) on the source frames, with the mask outline in yellow."""
    import cv2, imageio.v2 as imageio
    H, W = fwd[0].shape[-2:]
    device = fwd[0].device
    ys, xs = torch.meshgrid(torch.arange(step // 2, H, step, device=device),
                            torch.arange(step // 2, W, step, device=device), indexing='ij')
    pos = torch.stack([xs.flatten(), ys.flatten()], -1).float()
    if masks is not None:
        keep = _sample(masks[0][None], pos, (H, W))[:, 0] > .5
        if keep.any(): pos = pos[keep]
    tracks = [pos]
    for flow in fwd:
        tracks.append(tracks[-1] + _sample(flow, tracks[-1], (H, W)))
    tracks = torch.stack(tracks).cpu().numpy()
    frames = []
    for t, im in enumerate(images):
        canvas = np.ascontiguousarray(cv2.resize(np.asarray(im.convert('RGB')), (W, H)))
        if masks is not None:
            edge = cv2.Canny((masks[t].cpu().numpy() > .5).astype('uint8') * 255, 50, 150) > 0
            canvas[edge] = (255, 255, 0)
        for p in range(tracks.shape[1]):
            colour = tuple(int(c) for c in cv2.applyColorMap(np.uint8([[p * 37 % 255]]), cv2.COLORMAP_HSV)[0, 0][::-1])
            pts = tracks[:t + 1, p].round().astype(np.int32)
            if len(pts) > 1: cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, colour, 1, cv2.LINE_AA)
            if t + 1 < len(tracks):
                a, b = tracks[t, p], tracks[t + 1, p]
                tip = a + (b - a) * 3
                cv2.arrowedLine(canvas, (int(round(a[0])), int(round(a[1]))), (int(round(tip[0])), int(round(tip[1]))),
                                colour, 1, cv2.LINE_AA, tipLength=.4)
        frames.append(canvas)
    with imageio.get_writer(str(path), fps=4, codec='libx264', quality=9, pixelformat='yuv420p', macro_block_size=None) as w:
        for fr in frames: w.append_data(fr)
