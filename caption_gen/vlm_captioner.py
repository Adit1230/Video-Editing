"""Small-VLM source captioner for videos.

Default model: HuggingFaceTB/SmolVLM-500M-Instruct (~0.5B params, fits easily on a T4).
Even smaller: HuggingFaceTB/SmolVLM-256M-Instruct. Any HF image-text-to-text chat model
with the same processor API can be swapped in via `model_id`.

Strategy: sample N frames, caption each one with a short, structured prompt, then return the
"medoid" caption (the one most similar to all others) so a single odd frame can't dominate.
The VLM is only used for the SOURCE caption; the target caption is derived by the regex parser
so only the edited words differ (needed for FateZero / P2P token alignment).

Needs: torch, transformers, pillow, opencv-python (cv2), num2words (SmolVLM processor dep).
"""
from __future__ import annotations

import re
from typing import List, Optional

import numpy as np

DEFAULT_MODEL = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"  # video-trained; default, used with joint=True
IMAGE_MODEL = "HuggingFaceTB/SmolVLM-500M-Instruct"            # image-only; use with per-frame mode

# Target style = the hand-written reference prompts used in the editing experiments: a short noun phrase,
# "a <subject with colour/appearance> <action ending in -ing> <place or background>", 8-16 words, no verb
# like "is", no "a video of", no scene details that are not visible. The examples below describe OTHER
# videos on purpose and are labelled as such, so they are not copied.
_EXAMPLES = (
    "Examples of the style, taken from OTHER videos (do not copy their content):\n"
    "a white horse galloping across a green field under a cloudy sky\n"
    "a woman in a red dress dancing on a wooden stage\n"
    "a black car driving along a coastal road beside the sea\n"
    "a small wooden boat floating on a calm lake in front of mountains\n"
    "a grey cat sitting on a window sill next to a plant\n"
)
_STYLE_RULES = (
    "Write ONE short caption of 8 to 16 words in this form: "
    "'a <main subject with its colour or appearance> <what it is doing, ending in -ing> <where, the background>'. "
    "Describe only what is visible in this clip. Do not guess names, emotions or intentions. "
    "Do not start with 'a video of' or 'the video shows'. "
    "Output only the caption: one line, lowercase, no quotes, no full stop, no explanation, nothing else.\n\n"
    + _EXAMPLES + "\nCaption:"
)
BASE_PROMPT = "Write a caption for this image.\n" + _STYLE_RULES
HINT_PROMPT = (
    "Write a caption for this image. If a {hint} is visible, use exactly the word '{hint}' for it.\n"
    + _STYLE_RULES
)
JOINT_PROMPT = "Write one caption for this clip (the images are its frames, in order).\n" + _STYLE_RULES
JOINT_HINT_PROMPT = (
    "Write one caption for this clip (the images are its frames, in order). "
    "If a {hint} is visible, use exactly the word '{hint}' for it.\n" + _STYLE_RULES
)


def sample_frames(video_path: str, n: int = 5):
    """Uniformly sample n RGB PIL frames (skipping the very first/last frame)."""
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise ValueError(f"cannot read frames from {video_path}")
    idxs = np.linspace(0, total - 1, n + 2)[1:-1].astype(int) if total > n + 2 else np.arange(total)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, bgr = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not frames:
        raise ValueError(f"no frames decoded from {video_path}")
    return frames


def _tokens(s: str):
    return set(re.findall(r"[a-z]+", s.lower()))


def medoid_caption(captions: List[str]) -> str:
    """Caption with the highest mean Jaccard similarity to the others."""
    if len(captions) <= 2:
        return captions[0]
    toks = [_tokens(c) for c in captions]
    best, best_score = 0, -1.0
    for i, ti in enumerate(toks):
        score = np.mean([len(ti & tj) / max(1, len(ti | tj)) for j, tj in enumerate(toks) if j != i])
        if score > best_score:
            best, best_score = i, score
    return captions[best]


def clean_caption(text: str) -> str:
    text = text.strip().split("\n")[0]
    text = re.sub(r"^(assistant:|caption:|new caption:)\s*", "", text, flags=re.I).strip()
    text = text.strip("\"'`* ").strip()
    text = re.sub(r"^(assistant:|the (video )?(frame|image) (shows|depicts|features)\s*)", "", text, flags=re.I).strip()
    text = re.sub(r"^(a video of|the video shows|this video shows)\s+", "", text, flags=re.I).strip()
    text = re.sub(r"^(in this (video )?(frame|image),?\s*)", "", text, flags=re.I).strip()
    text = text.rstrip(".").strip()
    if text and not re.match(r"^(a|an|the)\b", text, re.I):
        text = "a " + text[0].lower() + text[1:]
    return text[0].lower() + text[1:] if text else text


class VLMCaptioner:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: Optional[str] = None, dtype: Optional[str] = None):
        import torch
        from transformers import AutoProcessor
        try:  # newer transformers name; Vision2Seq is the deprecated alias
            from transformers import AutoModelForImageTextToText as AutoModelForVision2Seq
        except ImportError:
            from transformers import AutoModelForVision2Seq

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # T4 has no fast bf16 -> fp16 on cuda, fp32 on cpu
        if dtype is None:
            dtype = "float16" if self.device == "cuda" else "float32"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_id, torch_dtype=getattr(torch, dtype)
        ).to(self.device).eval()

    @property
    def _no_grad(self):
        return self.torch.inference_mode()

    def caption_image(self, image, hint: Optional[str] = None, max_new_tokens: int = 40) -> str:
        prompt = HINT_PROMPT.format(hint=hint) if hint else BASE_PROMPT
        return clean_caption(self.generate_text(image, prompt, max_new_tokens))

    def caption_frames_joint(self, frames, hint: Optional[str] = None, max_new_tokens: int = 40) -> str:
        """One caption for the whole clip: all frames go into a single prompt, in time order."""
        prompt = JOINT_HINT_PROMPT.format(hint=hint) if hint else JOINT_PROMPT
        return clean_caption(self.generate_text(list(frames), prompt, max_new_tokens))

    def generate_text(self, image, prompt: str, max_new_tokens: int = 64) -> str:
        """Greedy generation for any prompt, grounded on one image or a list of images (in order).
        Returns the raw decoded text."""
        images = list(image) if isinstance(image, (list, tuple)) else [image]
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=text, images=images, return_tensors="pt")
        inputs = {k: (v.to(self.device, dtype=self.model.dtype) if v.is_floating_point() else v.to(self.device))
                  for k, v in inputs.items()}
        with self._no_grad:
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    def caption_video(self, video_path: str, n_frames: int = 5, hint: Optional[str] = None,
                      joint: bool = True) -> dict:
        frames = sample_frames(video_path, n_frames)
        if joint:
            return {"caption": self.caption_frames_joint(frames, hint=hint), "frame_captions": []}
        caps = [self.caption_image(f, hint=hint) for f in frames]
        return {"caption": medoid_caption(caps), "frame_captions": caps}
