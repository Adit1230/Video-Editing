# caption_gen

Standalone helper (not wired into the editor repo). Two independent versions, same output shape:
`source_prompt`, `target_prompt`, `mask_words {source, target}`, `global_edit`.

| Version | Files | Input used | Models |
|---|---|---|---|
| 1. Regex | `regex_version.py` (+ `instruction_parser.py`) | instruction text only | none |
| 2. VLM | `vlm_version.py` (+ `vlm_captioner.py`) | video + instruction | SmolVLM-500M-Instruct |

CLI: `build_prompts.py --mode regex|vlm` (single item or `--manifest` jsonl). Tests: `test_parser.py` (regex only).
Not executed yet. VLM deps: `torch transformers pillow opencv-python num2words`.

## Regex version
Parses the instruction into an operation (replace / attribute / add / remove / style) and builds both prompts
from the instruction's own words, e.g. "change the dog on the beach to a cat" ->
`a video of a dog on the beach` / `a video of a cat on the beach`, mask words dog / cat.
Prompts are only as rich as the instruction. Unmatched instructions return `parsed: false` with null prompts
(fails loudly on purpose). Global edits (style/weather) set `global_edit: true` with no mask words.

## VLM version
Default (video mode): SmolVLM2-500M-Video-Instruct gets all 5 sampled frames in one prompt and writes one
caption for the whole clip. `--per-frame` (with `--model HuggingFaceTB/SmolVLM-500M-Instruct`) switches to the older
approach: caption each frame, keep the medoid. Source = the caption from whichever mode ran. Target = VLM rewrite of that caption (few-shot, minimal change).
Mask words = VLM JSON, each word validated to occur in its prompt; otherwise token-diff fallback.
Check `target_changed` and `mask_method` (`vlm` | `diff` | `none`): a 0.5B model may ignore the edit
or emit invalid JSON.

`build_target_caption()` / `hint_for_vlm()` in `instruction_parser.py` are leftovers from the earlier hybrid
design and are used by neither version.

## Caption style (updated)
The VLM prompts now ask for the same style as the hand-written reference prompts (`a <subject + colour> <action in -ing> <place>`,
8-16 words, no "a video of"), with five few-shot examples from other videos and an "output only the caption" rule. The edit-rewrite
prompt (`REWRITE_PROMPT`) uses the same style, requires the new object from the instruction to appear in the new caption, and also
says to output only the caption. `clean_caption()` additionally strips `caption:` prefixes, quotes and a leading "a video of".
