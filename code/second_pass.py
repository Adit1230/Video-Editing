"""Second pass: partial inversion of the propagated (pass-1) video with the TARGET prompt, re-rendering only the
regions pass 1 could not copy reliably.

Pass 1 (propagate.py) gives a mostly consistent edited video plus, per pixel, whether it was copied exactly, moved as
one piece, or filled. Here that video is treated as a new source:

1. Encode it and DDIM-invert it with the target prompt (fixed-point inversion, as for the source video) only part of
   the way (second_pass_strength, e.g. 0.5 of the schedule), keeping every intermediate latent.
2. Denoise from there with the same target prompt (no source prompt: nothing is being swapped, this is a re-render).
   After every step, latents outside the "bad" region are reset to the inversion trajectory, so only the bad region
   (pass-1 moved/filled pixels plus a margin) is redrawn. The bad region starts from INVERTED noise of a consistent
   video, not random noise, so it keeps pass 1's layout and is far more consistent across frames.
3. Pixel fusion: everything outside the (feathered) bad region is pass 1 exactly; the keyframe is never changed.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from inversion import fixed_point_solve


def _to_epsilon(output, guess, t, scheduler):
    alpha = scheduler.alphas_cumprod[int(t)].to(guess)
    kind = scheduler.config.prediction_type
    if kind == 'epsilon': return output
    if kind == 'v_prediction': return alpha.sqrt() * output + (1 - alpha).sqrt() * guess
    raise ValueError(f'Unsupported prediction_type: {kind}')


def _inverse_ddim(epsilon, t, previous, scheduler):
    index = int(t) - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
    a = (scheduler.alphas_cumprod[index] if index >= 0 else scheduler.final_alpha_cumprod).to(previous)
    b = scheduler.alphas_cumprod[int(t)].to(previous)
    return (b / a).sqrt() * previous + ((1 - b).sqrt() - (b / a).sqrt() * (1 - a).sqrt()) * epsilon


def _tensor(images, size, device):
    return torch.stack([torch.from_numpy(np.asarray(im.convert('RGB').resize((size, size), Image.LANCZOS)).copy())
                        for im in images]).permute(0, 3, 1, 2).float().div(255).to(device)


@torch.inference_mode()
def second_pass(backend, editor, c, frames, info, device, out=None, fps=8):
    """frames: pass-1 PIL frames; info: dict(known, approx, region, key) from propagate(). Returns (PIL frames, stats)."""
    size, n = c['size'], len(frames)
    key = info['key']
    bad = (info['region'] * (1 - info['known'])).clamp(0, 1)  # moved-as-one-piece + filled pixels
    bad = (bad > .5).float()
    bad[key] = 0
    margin = int(c.get('second_pass_margin', 16))
    if margin:
        bad = F.max_pool2d(bad[:, None], 2 * margin + 1, 1, margin)[:, 0]
    bad = bad * (info['region'] > 0).float()
    stats = dict(redrawn_fraction_of_region=float(bad.sum() / info['region'].sum().clamp_min(1)),
                 strength=float(c.get('second_pass_strength', .5)))
    print('Second pass:', stats, flush=True)
    if bad.sum() == 0:
        return frames, stats

    sched = backend.scheduler
    sched.set_timesteps(c['steps'], device=device)
    timesteps = sched.timesteps  # descending
    start = min(len(timesteps) - 1, max(0, int(len(timesteps) * (1 - stats['strength']))))
    z0 = backend.encode(frames)  # [1,C,F,h,w]
    h = z0.shape[-2]
    m = (F.avg_pool2d(bad[:, None], size // h)[:, 0] > 0).float()
    m = F.max_pool2d(m[:, None], 3, 1, 1)[:, 0][None, None].to(z0)  # [1,1,F,h,w], one-cell margin in latent space
    editor.r.mode = 'off'  # no FateZero fusion in this pass

    # 1. Partial fixed-point DDIM inversion with the target prompt; keep the trajectory.
    emb = backend.embed(c['target_prompt'])
    latent, trajectory = z0.clone(), {}
    upward = timesteps.flip(0)[:len(timesteps) - start]
    for t in upward:
        previous = latent.float()
        def evaluate(guess, final, t=t):
            output = backend.predict(sched.scale_model_input(guess.to(z0.dtype), t), t, emb).float()
            return _to_epsilon(output, guess, t, sched)
        latent = fixed_point_solve(previous, evaluate, lambda eps, anchor, t=t: _inverse_ddim(eps, t, anchor, sched),
                                   int(c.get('inversion_iterations', 3)), c.get('inversion_relaxation', 1.)).to(z0.dtype)
        trajectory[int(t)] = latent

    # 2. Re-render with the target prompt; only the bad region is free, the rest follows the inversion trajectory.
    guidance = float(c.get('second_pass_guidance', 5.))
    target = editor.target_parameters(c['target_prompt'])
    cond = backend.embed(c['target_prompt'])
    emb2 = torch.cat([backend.embed(target['negative_prompt']), cond]) if guidance > 1 else cond
    z = latent
    for i, t in enumerate(timesteps[start:]):
        x = torch.cat([z, z]) if guidance > 1 else z
        o = backend.predict(sched.scale_model_input(x, t), t, emb2)
        if guidance > 1:
            u, cnd = o.chunk(2)
            o = u + guidance * (cnd - u)
        z = sched.step(o, t, z, eta=0.).prev_sample.to(z0.dtype)
        nxt = start + i + 1
        anchor = trajectory.get(int(timesteps[nxt])) if nxt < len(timesteps) else z0
        if anchor is None: anchor = z0
        z = m * z + (1 - m) * anchor
    redrawn = _tensor(backend.decode(z)[:n], size, device)

    # 3. Pixel fusion: pass 1 everywhere except the feathered bad region.
    pass1 = _tensor(frames, size, device)
    alpha = F.avg_pool2d(bad[:, None], 9, 1, 4, count_include_pad=False)[:, 0]
    alpha[key] = 0
    final = alpha[:, None] * redrawn + (1 - alpha[:, None]) * pass1
    to_pil = lambda x: [Image.fromarray((f.permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype('uint8')) for f in x]
    if out is not None:
        import imageio.v2 as imageio
        with imageio.get_writer(str(out / 'second_pass_mask.mp4'), fps=fps, codec='libx264', quality=9,
                                pixelformat='yuv420p', macro_block_size=None) as w:
            for a in alpha: w.append_data((a.cpu().numpy() * 255).astype('uint8'))
    return to_pil(final), stats

