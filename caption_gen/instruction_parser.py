"""Regex parser: edit instruction -> structured EditSpec, and EditSpec + source caption -> target caption.

No models, no dependencies beyond the stdlib.

Supported operations (op):
  replace    "change the dog to a cat", "replace the car with a truck", "turn the man into a robot"
  attribute  "make the car red", "change the color of the shirt to blue"
  add        "add a hat to the man", "put a red balloon on the table"
  remove     "remove the dog", "get rid of the cars"
  style      "make it snowy", "in the style of van gogh", "turn it into an anime"
  unknown    nothing matched -> caller falls back to a generic caption
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Optional

GLOBAL_TARGETS = {
    "it", "this", "the video", "this video", "the scene", "this scene", "the clip",
    "this clip", "everything", "the whole video", "the entire video", "the footage",
}
ART_STYLE_WORDS = (
    "painting", "anime", "cartoon", "sketch", "pixar", "watercolor", "watercolour", "oil",
    "pencil", "comic", "cyberpunk", "pixel", "claymation", "lego", "ghibli", "noir",
    "impressionist", "van gogh", "picasso", "monet", "ukiyo", "low poly", "3d render",
    "style", "illustration", "drawing", "render",
)
COLOR_WORDS = {
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "black", "white", "gray",
    "grey", "brown", "golden", "gold", "silver", "beige", "cyan", "magenta", "turquoise",
    "violet", "teal", "maroon", "navy",
}
MODIFIERS = {"bright", "dark", "light", "deep", "pale", "neon", "shiny", "metallic", "vivid"}
ARTICLES = ("a ", "an ", "the ", "some ")

_PREFIX = re.compile(r"^(?:please\s+|can you\s+|could you\s+|i want you to\s+|i'd like you to\s+)+", re.I)

# Order matters: the first matching pattern wins.
_P_STYLE = re.compile(
    r"^(?:(?:render|redraw|paint|show|convert|transform|turn|make|apply)\s+)?"
    r"(?:(?:it|this|the (?:video|scene|clip|footage)|everything)\s+)?"
    r"(?:(?:in(?:to)?|to|as)\s+(?:the\s+)?(?:style\s+of\s+)?|look(?:ing)?\s+like\s+|like\s+|apply\s+(?:the\s+)?)"
    r"(?P<style>.+?)(?:\s+style)?$", re.I)
_P_STYLE_APPLY = re.compile(r"^apply\s+(?:a\s+|an\s+|the\s+)?(?P<style>.+?)\s+(?:style|filter|effect)$", re.I)
_P_ATTR_COLOR = re.compile(
    r"^(?:change|turn|make|set)\s+the\s+(?:colou?r|texture|material)\s+of\s+(?:the\s+)?(?P<obj>.+?)\s+(?:to|into)\s+"
    r"(?:a\s+|an\s+)?(?P<attr>.+)$", re.I)
_P_REPLACE = re.compile(
    r"^(?:change|turn|convert|transform|replace|swap|switch|substitute)\s+(?:the\s+)?(?P<src>.+?)\s+"
    r"(?:to|into|with|by|for)\s+(?:a\s+|an\s+|the\s+)?(?P<tgt>.+)$", re.I)
_P_ADD = re.compile(
    r"^(?:add|insert|put|place|include|give)\s+(?:a\s+|an\s+|some\s+)?(?P<tgt>.+?)"
    r"(?:\s+(?P<prep>to|on|in|onto|into|behind|beside|near|next to|in front of|above|under)\s+(?:the\s+)?(?P<loc>.+))?$", re.I)
_P_REMOVE = re.compile(
    r"^(?:remove|delete|erase|eliminate|get rid of|take out|take away)\s+(?:the\s+)?(?P<src>.+)$", re.I)
_P_MAKE = re.compile(r"^make\s+(?:the\s+)?(?P<obj>.+?)\s+(?:look\s+|appear\s+|become\s+|be\s+)?(?P<attr>.+)$", re.I)
_P_MAKE_GLOBAL = re.compile(
    r"^make\s+(?P<g>it|this|the video|the scene|the clip|everything)\s+(?:look\s+|appear\s+|be\s+|become\s+)?(?:like\s+)?(?P<style>.+)$",
    re.I)


@dataclass
class EditSpec:
    op: str                      # replace | attribute | add | remove | style | unknown
    src: Optional[str] = None    # phrase that exists in the source video (object / "object" for attribute)
    tgt: Optional[str] = None    # replacement object / attribute / style / added thing
    prep: Optional[str] = None   # for add: preposition, e.g. "on"
    loc: Optional[str] = None    # for add: where, e.g. "the table"
    raw: str = ""

    def to_dict(self):
        return asdict(self)


def _clean(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    s = re.sub(r"\s+", " ", s).strip(" .,!;:").strip()
    return s or None


def normalize(instruction: str) -> str:
    s = instruction.strip().strip('"\'')
    s = _PREFIX.sub("", s)
    s = re.sub(r"[.!]+$", "", s).strip()
    return s


def _split_obj_attr(rest: str):
    """'car red' -> ('car', 'red'); 'car bright red' -> ('car', 'bright red')."""
    words = rest.split()
    if len(words) < 2:
        return None, rest
    if len(words) >= 3 and words[-2].lower() in MODIFIERS:
        return " ".join(words[:-2]), " ".join(words[-2:])
    return " ".join(words[:-1]), words[-1]


def parse_instruction(instruction: str) -> EditSpec:
    s = normalize(instruction)

    # Global "make it <x>" first: covers "make it snowy", "make it look like a painting".
    m = _P_MAKE_GLOBAL.match(s)
    if m:
        return EditSpec("style", tgt=_clean(m.group("style")), raw=instruction)
    m = _P_STYLE_APPLY.match(s)
    if m:
        return EditSpec("style", tgt=_clean(m.group("style")), raw=instruction)

    m = _P_ATTR_COLOR.match(s)
    if m:
        return EditSpec("attribute", src=_clean(m.group("obj")), tgt=_clean(m.group("attr")), raw=instruction)

    m = _P_REMOVE.match(s)
    if m:
        return EditSpec("remove", src=_clean(m.group("src")), raw=instruction)

    m = _P_REPLACE.match(s)
    if m:
        src, tgt = _clean(m.group("src")), _clean(m.group("tgt"))
        if src and src.lower() in GLOBAL_TARGETS:
            return EditSpec("style", tgt=tgt, raw=instruction)
        # "turn the video into anime" style targets
        if tgt and any(w in tgt.lower() for w in ART_STYLE_WORDS) and (src or "").lower() in GLOBAL_TARGETS:
            return EditSpec("style", tgt=tgt, raw=instruction)
        return EditSpec("replace", src=src, tgt=tgt, raw=instruction)

    m = _P_ADD.match(s)
    if m:
        return EditSpec("add", tgt=_clean(m.group("tgt")), prep=_clean(m.group("prep")),
                        loc=_clean(m.group("loc")), raw=instruction)

    m = _P_MAKE.match(s)
    if m:
        rest = f"{m.group('obj')} {m.group('attr')}"
        obj, attr = _split_obj_attr(rest)
        if obj is None:
            return EditSpec("style", tgt=_clean(rest), raw=instruction)
        return EditSpec("attribute", src=_clean(obj), tgt=_clean(attr), raw=instruction)

    m = _P_STYLE.match(s)
    if m:
        return EditSpec("style", tgt=_clean(m.group("style")), raw=instruction)

    return EditSpec("unknown", raw=instruction)


# --------------------------------------------------------------------------- caption composition

def _with_article(noun_phrase: str) -> str:
    if noun_phrase.lower().startswith(ARTICLES):
        return noun_phrase
    return ("an " if noun_phrase[0].lower() in "aeiou" else "a ") + noun_phrase


def _find_phrase(caption: str, phrase: str):
    """Return regex match of `phrase` (or its head noun) inside caption, case-insensitive."""
    pat = re.compile(r"\b" + re.escape(phrase) + r"\b", re.I)
    m = pat.search(caption)
    if m:
        return m
    head = phrase.split()[-1]
    pat = re.compile(r"\b" + re.escape(head) + r"s?\b", re.I)
    return pat.search(caption)


def _tidy(caption: str) -> str:
    caption = re.sub(r"\s+", " ", caption)
    caption = re.sub(r"\s+([,.])", r"\1", caption)
    caption = re.sub(r"\b(in|on|with|of|and|at|near|by)\s*(?=[,.]|$)", "", caption)  # dangling prepositions
    caption = re.sub(r"\b(a|an|the)\s+(?=[,.]|$)", "", caption)
    return caption.strip(" ,")


def _is_art_style(style: str) -> bool:
    return any(w in style.lower() for w in ART_STYLE_WORDS)


def build_target_caption(source_caption: str, spec: EditSpec) -> str:
    """Rewrite the source caption into the target caption so that only the edited words change.

    Keeping every other word identical is what FateZero / Prompt-to-Prompt need for token alignment.
    """
    cap = source_caption.strip().rstrip(".")

    if spec.op == "replace" and spec.src and spec.tgt:
        m = _find_phrase(cap, spec.src)
        if m:
            tgt = spec.tgt
            # keep the article already in the caption ("a dog" -> "a cat"); fix a/an if needed
            before = cap[:m.start()]
            art = re.search(r"\b(a|an)\s*$", before, re.I)
            if art:
                new_art = "an" if tgt[0].lower() in "aeiou" else "a"
                before = before[:art.start()] + new_art + " "
                tgt = re.sub(r"^(a|an|the)\s+", "", tgt, flags=re.I)
            return _tidy(before + tgt + cap[m.end():])
        return f"{cap}, {spec.tgt} instead of {spec.src}"

    if spec.op == "attribute" and spec.src and spec.tgt:
        head = spec.src.split()[-1]
        m = re.search(r"\b((?:\w+\s+){0,2}?)(" + re.escape(head) + r")s?\b", cap, re.I)
        if m:
            words = m.group(1).split()
            # drop an existing colour/modifier directly before the noun, then insert the new attribute
            while words and (words[-1].lower() in COLOR_WORDS or words[-1].lower() in MODIFIERS):
                words.pop()
            prefix = (" ".join(words) + " ") if words else ""
            return _tidy(cap[:m.start()] + prefix + spec.tgt + " " + cap[m.start(2):])
        return f"{cap}, the {spec.src} is {spec.tgt}"

    if spec.op == "add" and spec.tgt:
        extra = _with_article(spec.tgt)
        if spec.loc:
            prep = spec.prep if spec.prep not in (None, "to") else "next to"
            loc = re.sub(r"^(a|an|the)\s+", "", spec.loc, flags=re.I)
            return f"{cap}, with {extra} {prep} the {loc}"
        return f"{cap}, with {extra}"

    if spec.op == "remove" and spec.src:
        m = _find_phrase(cap, spec.src)
        if m:
            start = m.start()
            art = re.search(r"\b(a|an|the|some)\s+$", cap[:start], re.I)
            if art:
                start = art.start()
            return _tidy(cap[:start] + cap[m.end():])
        return cap

    if spec.op == "style" and spec.tgt:
        if _is_art_style(spec.tgt):
            style = spec.tgt if "style" in spec.tgt.lower() else f"{spec.tgt} style"
            return f"{cap}, in {_with_article(style) if not style.lower().startswith('the') else style}"
        return f"{cap}, {spec.tgt}"

    return f"{cap}, {spec.raw.strip().rstrip('.')}"  # unknown: raw instruction as a last resort


def hint_for_vlm(spec: EditSpec) -> Optional[str]:
    """Phrase the VLM should be sure to mention in the source caption (so the word swap can align)."""
    if spec.op in ("replace", "attribute", "remove") and spec.src:
        return spec.src
    if spec.op == "add" and spec.loc:
        return spec.loc
    return None
