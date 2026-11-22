"""VERSION 2 - pure VLM. No regex parsing of the instruction.

The VLM (SmolVLM, small) produces everything:
  1. source prompt : caption of sampled frames (medoid)
  2. target prompt : VLM rewrites the source caption according to the instruction (few-shot, minimal change)
  3. mask words    : VLM lists the edited words in each prompt as JSON; each word is validated to really
                     occur in that prompt. If the VLM output is unusable, fall back to a token diff of
                     source vs target (method="diff"), so you always get a usable answer when the prompts differ.
Global edits (style/weather): the VLM is asked to say so, and mask words are then empty.

Quality flags in the output: target_changed (target != source), mask_method (vlm | diff | none).
A 0.5B model is weaker at instruction following than at captioning, so inspect target_changed.
"""
from __future__ import annotations

import difflib
import json
import re
from typing import List

from vlm_captioner import VLMCaptioner, clean_caption, medoid_caption, sample_frames

STOP = {"a", "an", "the", "of", "in", "on", "at", "with", "and", "to", "is", "are", "video", "style",
        "near", "by", "next", "from", "while", "that", "it", "its"}

REWRITE_PROMPT = """You edit video captions. Given a caption and an edit instruction, write the caption of the video AFTER the edit.
Keep the same wording, word order and style. Change only what the instruction requires, and the new object or attribute named in the instruction MUST appear in the new caption.
Output only the new caption: one line, lowercase, no quotes, no full stop, no explanation, nothing else.

Caption: a golden retriever running along a sandy beach
Edit: Change the dog to a cat
New caption: a cat running along a sandy beach

Caption: a red car driving down a mountain road
Edit: Make the car blue
New caption: a blue car driving down a mountain road

Caption: a man in a grey coat walking through a city park
Edit: Add a hat to the man
New caption: a man in a grey coat and a hat walking through a city park

Caption: a woman walking a dog through a city park
Edit: Remove the dog
New caption: a woman walking through a city park

Caption: a girl dancing in a bright room
Edit: Turn it into an anime
New caption: a girl dancing in a bright room, anime style

Caption: {caption}
Edit: {instruction}
New caption:"""

MASK_PROMPT = """Given a caption before and after an edit, list the words that mark the edited object.
"source" = words in the BEFORE caption that are changed or removed.
"target" = words in the AFTER caption that are new or changed.
If the edit affects the whole scene (style, weather, lighting), answer {{"global": true}}.
Reply with JSON only.

Before: a dog runs on the beach
After: a cat runs on the beach
{{"source": ["dog"], "target": ["cat"]}}

Before: a man walks in the park
After: a man wearing a hat walks in the park
{{"source": [], "target": ["hat"]}}

Before: a man walks a dog in the park
After: a man walks in the park
{{"source": ["dog"], "target": []}}

Before: a girl dances in a room
After: a girl dances in a room, anime style
{{"global": true}}

Before: {src}
After: {tgt}
"""


def _toks(s: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


def _content(words) -> List[str]:
    out = []
    for w in words:
        w = w.lower().strip()
        if w and w not in STOP and w not in out:
            out.append(w)
    return out


def diff_mask(src: str, tgt: str) -> dict:
    """Deterministic fallback: words that differ between the two prompts."""
    a, b = _toks(src), _toks(tgt)
    ms, mt = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b).get_opcodes():
        if tag in ("replace", "delete"):
            ms += a[i1:i2]
        if tag in ("replace", "insert"):
            mt += b[j1:j2]
    return {"source": _content(ms), "target": _content(mt)}


def detect_mask(captioner: VLMCaptioner, image, src: str, tgt: str) -> dict:
    raw = captioner.generate_text(image, MASK_PROMPT.format(src=src, tgt=tgt), max_new_tokens=48)
    m = re.search(r"\{.*?\}", raw, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if obj.get("global") is True:
                return {"source": [], "target": [], "method": "vlm", "global_edit": True}
            s_ok = _content(w for w in obj.get("source", []) if str(w).lower() in _toks(src))
            t_ok = _content(w for w in obj.get("target", []) if str(w).lower() in _toks(tgt))
            if s_ok or t_ok:                       # validated: every word really occurs in its prompt
                return {"source": s_ok, "target": t_ok, "method": "vlm", "global_edit": False}
        except (ValueError, AttributeError, TypeError):
            pass
    d = diff_mask(src, tgt)
    d.update(method="diff" if (d["source"] or d["target"]) else "none", global_edit=False)
    return d


def vlm_prompts(captioner: VLMCaptioner, video: str, instruction: str, n_frames: int = 5,
                joint: bool = True) -> dict:
    """joint=True (default): one caption from all frames at once. joint=False: caption each frame, keep the medoid."""
    frames = sample_frames(video, n_frames)
    if joint:
        frame_caps = []
        src = captioner.caption_frames_joint(frames)
    else:
        frame_caps = [captioner.caption_image(f) for f in frames]
        src = medoid_caption(frame_caps)
    mid = frames[len(frames) // 2]

    tgt_raw = captioner.generate_text(mid, REWRITE_PROMPT.format(caption=src, instruction=instruction), max_new_tokens=48)
    tgt = clean_caption(tgt_raw)

    mask = detect_mask(captioner, mid, src, tgt)
    return {
        "version": "vlm",
        "instruction": instruction,
        "source_prompt": src,
        "target_prompt": tgt,
        "mask_words": {"source": mask["source"], "target": mask["target"]},
        "global_edit": mask["global_edit"],
        "mask_method": mask["method"],
        "target_changed": _toks(src) != _toks(tgt),
        "caption_mode": "joint" if joint else "per_frame_medoid",
        "frame_captions": frame_caps,
    }
