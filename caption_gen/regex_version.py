"""VERSION 1 - pure regex. No video, no model.

Builds BOTH prompts from the instruction text alone, using whatever context the instruction carries:
  "change the dog on the beach to a cat" -> src "a video of a dog on the beach"
                                            tgt "a video of a cat on the beach"
The prompts are therefore as rich as the instruction is. "change the dog to a cat" gives bare
"a video of a dog" / "a video of a cat" (still fine for word-swap alignment, but no scene context).

Also returns mask words: the words in each prompt that mark the region to edit (for the blend mask).
Global edits (style, weather) have no mask: global_edit=True, mask words empty.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from instruction_parser import (ART_STYLE_WORDS, COLOR_WORDS, MODIFIERS, EditSpec, parse_instruction)

PREFIX = "a video of"
PREPS = (r"(?:on|in|at|near|by|beside|behind|under|above|inside|outside|next to|in front of|"
         r"with|from|along|across|over|through|wearing|holding)")
_CTX = re.compile(rf"^(?P<head>.+?)\s+(?P<ctx>{PREPS}\s+.+)$", re.I)
_ART = re.compile(r"^(a|an|the|some)\s+", re.I)


def _strip_art(p: str) -> str:
    return _ART.sub("", p.strip())


def _art(p: str) -> str:
    p = _strip_art(p)
    return ("an " if p[:1].lower() in "aeiou" else "a ") + p


def split_context(phrase: str) -> Tuple[str, str]:
    """'dog on the beach' -> ('dog', 'on the beach'); 'dog' -> ('dog', '')."""
    m = _CTX.match(phrase.strip())
    return (m.group("head").strip(), m.group("ctx").strip()) if m else (phrase.strip(), "")


def head_noun(phrase: str) -> str:
    return _strip_art(phrase).split()[-1].lower() if phrase and phrase.strip() else ""


def _strip_colors(phrase: str) -> str:
    words = _strip_art(phrase).split()
    while len(words) > 1 and (words[0].lower() in COLOR_WORDS or words[0].lower() in MODIFIERS):
        words.pop(0)
    return " ".join(words)


def _join(*parts: str) -> str:
    return re.sub(r"\s+", " ", " ".join(p for p in parts if p)).strip()


def _result(spec: EditSpec, src: Optional[str], tgt: Optional[str], ms: List[str], mt: List[str], glob=False):
    return {
        "version": "regex",
        "instruction": spec.raw,
        "spec": spec.to_dict(),
        "source_prompt": src,
        "target_prompt": tgt,
        "mask_words": {"source": ms, "target": mt},
        "global_edit": glob,
        "parsed": src is not None,
    }


def regex_prompts(instruction: str, prefix: str = PREFIX) -> dict:
    spec = parse_instruction(instruction)

    if spec.op == "replace":
        s_head, s_ctx = split_context(spec.src)
        t_head, t_ctx = split_context(spec.tgt)
        t_ctx = t_ctx or s_ctx                      # scene context carries over to the target
        src = _join(prefix, _art(s_head), s_ctx)
        tgt = _join(prefix, _art(t_head), t_ctx)
        return _result(spec, src, tgt, [head_noun(s_head)], [head_noun(t_head)])

    if spec.op == "attribute":
        obj, ctx = split_context(spec.src)
        bare = _strip_colors(obj)                   # "red car" + "blue" -> "blue car"
        src = _join(prefix, _art(obj), ctx)
        tgt = _join(prefix, _art(f"{spec.tgt} {bare}"), ctx)
        h = head_noun(obj)
        return _result(spec, src, tgt, [h], [h])

    if spec.op == "add":
        thing = _art(spec.tgt)
        if spec.loc:
            base = _join(prefix, _art(spec.loc))
            return _result(spec, base, _join(base, "with", thing), [], [head_noun(spec.tgt)])
        base = prefix.rsplit(" of", 1)[0]           # "a video"
        return _result(spec, base, _join(base, "with", thing), [], [head_noun(spec.tgt)])

    if spec.op == "remove":
        s_head, s_ctx = split_context(spec.src)
        src = _join(prefix, _art(s_head), s_ctx)
        if s_ctx:                                   # "dog on the beach" -> keep "the beach"
            rest = re.sub(rf"^{PREPS}\s+", "", s_ctx, flags=re.I)
            tgt = _join(prefix, rest if _ART.match(rest) else "the " + rest)
        else:
            tgt = _join(prefix, "an empty scene")
        return _result(spec, src, tgt, [head_noun(s_head)], [])

    if spec.op == "style":
        base = prefix.rsplit(" of", 1)[0]           # "a video"
        if any(w in spec.tgt.lower() for w in ART_STYLE_WORDS):
            style = spec.tgt if "style" in spec.tgt.lower() else f"{spec.tgt} style"
            tgt = _join(base, "in", _art(style))
        else:
            tgt = _join(base, "in", spec.tgt, "weather" if spec.tgt.lower() in {"snowy", "rainy", "foggy", "stormy", "sunny"} else "")
        return _result(spec, base, tgt, [], [], glob=True)

    return _result(spec, None, None, [], [])        # unknown: fail loudly, caller must handle
