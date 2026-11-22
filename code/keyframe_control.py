"""Pose-faithful keyframe: redraw the FateZero keyframe with SD1.5 + depth ControlNet (Zhang et al., ICCV 2023).

Why: keyframe propagation copies the edited keyframe along the SOURCE video's motion. That is only correct if the edited
object has the same pose/geometry as the source object. FateZero can invent structure that the source lacks (e.g. a
front-facing tiger face where the bear shows the back of its lowered head); copying that along the bear's motion
stretches it. Here the keyframe is redrawn image-to-image from the FateZero result (keeps the tiger's look) while a
depth map of the SOURCE frame (Depth Anything V2, Yang et al., NeurIPS 2024) constrains the geometry to the bear's
pose. As in Rerender-A-Video (Yang et al., SIGGRAPH Asia 2023), a ControlNet-guided keyframe is then propagated.

Only the object region changes: the result is composited into the FateZero keyframe with the (dilated, feathered)
object mask, so the background is untouched.
"""
import numpy as np
import torch
from PIL import Image, ImageFilter


def _depth(image, model_id, device):
    from transformers import pipeline
    estimator = pipeline('depth-estimation', model=model_id, device=device)
    depth = np.asarray(estimator(image)['depth'], dtype=np.float32)
    del estimator
    torch.cuda.empty_cache()
    depth = (depth - depth.min()) / max(1e-6, depth.max() - depth.min())
    return Image.fromarray((depth * 255).astype('uint8')).convert('RGB').resize(image.size, Image.BICUBIC)


@torch.no_grad()
def redraw_keyframe(c, edited_key, source_key, region=None, device='cuda', out=None):
    """edited_key/source_key: PIL; region: [H,W] float tensor in 0..1 (object area) or None. Returns PIL keyframe."""
    from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline, DDIMScheduler
    size = c['size']
    edited_key = edited_key.convert('RGB').resize((size, size))
    source_key = source_key.convert('RGB').resize((size, size))
    control = _depth(source_key, c.get('keyframe_depth_model', 'depth-anything/Depth-Anything-V2-Small-hf'), device)
    controlnet = ControlNetModel.from_pretrained(c.get('keyframe_controlnet', 'lllyasviel/control_v11f1p_sd15_depth'),
                                                 torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        c.get('keyframe_base_model', 'stable-diffusion-v1-5/stable-diffusion-v1-5'), controlnet=controlnet,
        torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload(device=device)
    pipe.set_progress_bar_config(disable=True)
    generator = torch.Generator(device='cpu').manual_seed(int(c.get('seed', 0)))
    redrawn = pipe(prompt=c['target_prompt'], negative_prompt=c.get('keyframe_negative_prompt',
                   'deformed, distorted, blurry, extra head, duplicate face, low quality'),
                   image=edited_key, control_image=control,
                   strength=float(c.get('keyframe_strength', .65)),
                   controlnet_conditioning_scale=float(c.get('keyframe_control_scale', 1.)),
                   guidance_scale=float(c.get('keyframe_guidance', 7.5)),
                   num_inference_steps=int(c.get('keyframe_steps', 30)), generator=generator).images[0]
    del pipe, controlnet
    torch.cuda.empty_cache()
    redrawn = redrawn.resize((size, size))
    if region is not None:
        alpha = Image.fromarray((region.clamp(0, 1).cpu().numpy() * 255).astype('uint8')).resize((size, size))
        alpha = alpha.filter(ImageFilter.GaussianBlur(float(c.get('keyframe_feather', 4))))
        result = Image.composite(redrawn, edited_key, alpha)
    else:
        result = redrawn
    if out is not None:
        panel = Image.new('RGB', (size * 4, size))
        for i, im in enumerate((source_key, control, edited_key, result)):
            panel.paste(im, (i * size, 0))
        panel.save(out / 'keyframe_control.png')  # source | depth | FateZero keyframe | pose-faithful keyframe
    return result
