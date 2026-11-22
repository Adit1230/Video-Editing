"""Score the v4 method (keyframe propagation + masked second pass) against the plain FateZero edit of the SAME run.

Every v4 run saves both: edited_frames/ (v4) and edited_unpropagated_frames/ (plain FateZero, the baseline), plus
source_frames/ and masks/ (Grounded-SAM 2). Metrics follow the teammate's temporal-consistency study:

  fg_flicker            foreground temporal error: Farneback flow on the SOURCE frames, edit_t warped onto t+1, mean
                        RGB residual (0..255) inside the foreground; a pixel counts only if forward/backward flows agree
                        (cycle < 1 px) and the mask is on at both ends. Lower = steadier. Also given for the source
                        itself (the floor).
  flicker_reduction_%   100 * (1 - fg_flicker / baseline fg_flicker)
  source_colour_%       share of foreground pixels within Lab distance 10 of the source object's 12-colour k-means
                        palette (generalises "bear-coloured pixels"); lower = less of the original object left.
  detail_%              band-pass luminance energy (Gaussian sigma 2 minus sigma 6) in the eroded foreground, as % of
                        the baseline (generalises "stripe contrast"); ~100 = edit detail kept, lower = blurred.
  clip_text_target      100 * cos(CLIP image, CLIP target prompt); clip_directional: cos(image change, text change).
  background_psnr_db    PSNR to the source outside the dilated foreground.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def load(folder):
    return [np.asarray(Image.open(p).convert('RGB')) for p in sorted(Path(folder).glob('*.png'))]


def load_masks(run, count, size):
    files = sorted((run / 'masks').glob('[0-9]*.png'))
    if len(files) != count: raise RuntimeError(f'{run}: expected {count} masks, found {len(files)}')
    return np.stack([cv2.resize(np.asarray(Image.open(p).convert('L')), (size, size)) >= 128 for p in files])


def fg_flicker(source, frames, mask):
    errors = []
    h, w = mask.shape[1:]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    for t in range(len(source) - 1):
        a = cv2.cvtColor(source[t], cv2.COLOR_RGB2GRAY); b = cv2.cvtColor(source[t + 1], cv2.COLOR_RGB2GRAY)
        back = cv2.calcOpticalFlowFarneback(b, a, None, .5, 3, 21, 3, 5, 1.1, 0)  # t+1 -> t
        fwd = cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 21, 3, 5, 1.1, 0)   # t -> t+1
        mx, my = gx + back[..., 0], gy + back[..., 1]
        inside = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
        fwd_at = cv2.remap(fwd, mx, my, cv2.INTER_LINEAR)
        cycle = np.linalg.norm(back + fwd_at, axis=-1)
        mask_t = cv2.remap(mask[t].astype(np.float32), mx, my, cv2.INTER_NEAREST) > .5
        keep = inside & (cycle < 1.) & mask_t & mask[t + 1]
        warped = cv2.remap(frames[t], mx, my, cv2.INTER_LINEAR)
        diff = np.abs(warped.astype(float) - frames[t + 1].astype(float)).mean(-1)
        if keep.any(): errors.append(diff[keep].mean())
    return float(np.mean(errors)) if errors else float('nan')


def palette(source, mask, k=12):
    lab = np.concatenate([cv2.cvtColor(s, cv2.COLOR_RGB2LAB)[m] for s, m in zip(source, mask)]).astype(np.float32)
    lab = lab[np.random.default_rng(0).choice(len(lab), min(len(lab), 20000), replace=False)]
    _, _, centres = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, .5), 3,
                               cv2.KMEANS_PP_CENTERS)
    return centres


def source_colour_share(frames, mask, centres):
    # OpenCV 8-bit Lab: L scaled to 0..255; convert distances to approximately CIE units.
    scale = np.array([100 / 255, 1, 1], np.float32)
    lab = np.concatenate([cv2.cvtColor(f, cv2.COLOR_RGB2LAB)[m] for f, m in zip(frames, mask)]).astype(np.float32)
    d = np.linalg.norm((lab[:, None] - centres[None]) * scale, axis=-1).min(1)
    return float((d < 10).mean() * 100)


def detail_energy(frames, mask):
    kernel = np.ones((7, 7), np.uint8)
    values = []
    for f, m in zip(frames, mask):
        y = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
        band = cv2.GaussianBlur(y, (0, 0), 2) - cv2.GaussianBlur(y, (0, 0), 6)
        core = cv2.erode(m.astype(np.uint8), kernel) > 0
        if core.any(): values.append(np.abs(band[core]).mean())
    return float(np.mean(values))


def main(run_dirs, output, clip_id):
    from transformers import CLIPModel, CLIPProcessor
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CLIPModel.from_pretrained(clip_id).to(device).eval()
    proc = CLIPProcessor.from_pretrained(clip_id)

    @torch.no_grad()
    def img(frames):
        x = proc(images=[Image.fromarray(f) for f in frames], return_tensors='pt').to(device)
        return torch.nn.functional.normalize(model.get_image_features(**x).float(), dim=-1)

    @torch.no_grad()
    def txt(t):
        x = proc(text=[t], return_tensors='pt', padding=True, truncation=True).to(device)
        return torch.nn.functional.normalize(model.get_text_features(**x).float(), dim=-1)[0]

    table = []
    for run in map(Path, run_dirs):
        config = json.loads((run / 'run_config.json').read_text())
        source = load(run / 'source_frames')
        size = source[0].shape[0]
        mask = load_masks(run, len(source), size)
        variants = {'baseline_fatezero': load(run / 'edited_unpropagated_frames'), 'v4': load(run / 'edited_frames')}
        centres = palette(source, mask)
        src_img = img(source)
        t_tgt, t_src = txt(config['target_prompt']), txt(config['source_prompt'])
        text_dir = torch.nn.functional.normalize(t_tgt - t_src, dim=-1)
        grown = np.stack([cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0 for m in mask])
        row = dict(video=run.name, source_prompt=config['source_prompt'], target_prompt=config['target_prompt'],
                   source_fg_flicker=fg_flicker(source, source, mask))
        base_flicker = base_detail = None
        for name, frames in variants.items():
            im = img(frames)
            diff = (np.stack(frames).astype(float) - np.stack(source).astype(float)) ** 2
            mse = diff.mean(-1)[~grown].mean()
            flick, det = fg_flicker(source, frames, mask), detail_energy(frames, mask)
            if name == 'baseline_fatezero': base_flicker, base_detail = flick, det
            row[name] = dict(
                fg_flicker=round(flick, 3),
                flicker_reduction_pct=round(100 * (1 - flick / base_flicker), 1),
                source_colour_pct=round(source_colour_share(frames, mask, centres), 1),
                detail_pct=round(100 * det / base_detail, 1),
                clip_text_target=round((im @ t_tgt).mean().item() * 100, 2),
                clip_directional=round((torch.nn.functional.normalize(im - src_img, dim=-1) @ text_dir).mean().item(), 3),
                background_psnr_db=round(10 * math.log10(255 ** 2 / max(mse, 1e-10)), 2))
        row['source_colour_pct_of_source'] = round(source_colour_share(source, mask, centres), 1)
        table.append(row)
        print(json.dumps(row, indent=1), flush=True)
    Path(output).write_text(json.dumps(table, indent=2))
    # Compact markdown table for the report.
    lines = ['| video | edit | method | fg flicker (source floor) | flicker reduction | source-colour px | detail | CLIP text | CLIP dir | bg PSNR |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for r in table:
        for name in ('baseline_fatezero', 'v4'):
            m = r[name]
            lines.append(f"| {r['video']} | {r['target_prompt']} | {name} | {m['fg_flicker']} ({r['source_fg_flicker']:.2f}) | "
                         f"{m['flicker_reduction_pct']}% | {m['source_colour_pct']}% | {m['detail_pct']}% | "
                         f"{m['clip_text_target']} | {m['clip_directional']} | {m['background_psnr_db']} |")
    Path(output).with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--output', required=True)
    ap.add_argument('--clip-model', default='openai/clip-vit-large-patch14')
    a = ap.parse_args()
    main(a.runs, a.output, a.clip_model)
