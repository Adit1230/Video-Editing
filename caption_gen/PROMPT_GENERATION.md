# Instruction-based prompts: naive vs VLM vs regex (SD1.4, bear -> tiger, 16 frames)

Instruction used everywhere: "Change the bear on the rock to a tiger". All edits use the same Stable Diffusion 1.4 setup as the earlier bear baseline (512 px, 16 native frames, 20 steps, 2 inversion
iterations, seed 0, `self_reference_previous` context, streaming, the same Grounded-SAM 2 mask for "bear", `self_replace` 0.4, `cross_replace` 0.3, mask latent blend, guidance 7.5, negative prompt = source prompt).
Only the source and target prompts differ. The mask word is held fixed on purpose, so the comparison isolates the prompts; the mask words each generator produced are listed below but were not used.

## Prompts used
| Run | Source prompt | Target prompt |
|---|---|---|
| 0. reference (hand-written, extra) | a brown bear walking on the rock against a wall | a tiger walking on the rock against a wall |
| 1. naive: empty source, instruction as target | (empty) | Change the bear on the rock to a tiger |
| 2. naive: empty source, real target prompt | (empty) | a tiger walking on the rock against a wall |
| 3. VLM (SmolVLM-500M, 5 frames, rewrite) | a brown bear on rocks | a tiger on rocks |
| 4. regex (`caption_gen/regex_version.py`) | a video of a bear on the rock | a video of a tiger on the rock |

The regex instruction was chosen to be in a format the parser handles. `caption_gen/test_parser.py` passes 11/11. A longer instruction, "change the bear walking on the rock against a wall to a tiger", parses but is wrong:
it takes "walking" as the object (mask word) and drops it from the target. Mask words produced: regex bear / tiger; VLM brown, bear / tiger (from the token-diff fallback, `mask_method: diff`).
To allow an empty source prompt I added an opt-in config flag, `allow_empty_source_prompt` (default off, so the old validation is unchanged).

## Results (one clip, one seed)
CLIP scores use the SAME reference texts for every run (source: the hand-written bear prompt, target: the hand-written tiger prompt), not each run's own prompts. Flicker is foreground warp error;
"vs ref" is relative to run 0. Edge and stripe values are % of run 0. Bear px is the share of foreground pixels near the source bear's colours (the reference tiger has 40.8%).

| Run | Flicker | vs ref | CLIP target | CLIP directional | Foreground change | Background PSNR | Bear px | Stripe contrast | Edge detail |
|---|---|---|---|---|---|---|---|---|---|
| 0. reference | 42.08 | 0% | 24.02 | 0.420 | 60.5 | 23.61 | 40.8% | 100% | 100% |
| 1. naive, instruction as target | 18.55 | −55.9% | 20.49 | 0.229 | 32.3 | 23.72 | 78.8% | 59.0% | 64.7% |
| 2. naive, real target prompt | 33.63 | −20.1% | 24.61 | 0.429 | 47.4 | 23.59 | 55.6% | 91.9% | 82.6% |
| 3. VLM | 42.53 | +1.1% | 23.50 | 0.426 | 57.3 | 23.68 | 45.9% | 90.9% | 100.0% |
| 4. regex | 42.34 | +0.6% | 23.85 | 0.426 | 61.9 | 23.63 | 42.5% | 101.5% | 101.1% |

## Reading it
1. **Run 1 fails.** With the instruction as the caption the bear stays a bear with faint tiger stripes (foreground change 32, bear-coloured pixels 79%, CLIP directional 0.23). The caption still contains "bear", and the sentence is not a description of a tiger.
   Its low flicker (−56%) is not an improvement: the object barely changed.
2. **Run 2 works but weakly.** A real target prompt with an empty source gives a tiger (highest CLIP target, 24.61), but the edit is softer than the reference (foreground change 47 against 60, paler stripes at 92%, edge detail 83%). With an empty source prompt
   there is no word-level alignment, so no source attention is kept for matching words.
3. **Run 4 (regex, good case) is closest to the hand-written reference** on every measure: flicker +0.6%, stripe contrast 101%, edge detail 101%, bear px 42.5%, a tiger that keeps the bear's heading in all frames.
4. **Run 3 (VLM) is a bit behind.** Close on aggregate numbers (flicker +1.1%, CLIP directional 0.426) but with weaker target match (23.50), more bear-coloured pixels (45.9%), and visibly worse geometry in frame 0, where the tiger faces a different way from the bear.
5. **Ranking in this test:** reference ≈ regex > VLM > naive with real target > naive with instruction. The regex result needs an instruction in the parser's format (it fails loudly on others, and mis-parses long ones as shown above); the VLM needs no format but ran a 0.5B model.

## Caveats
One clip and one seed; the SD1.4 baseline setup only (not the repo's original attention context); a single hand-picked instruction in the parser's format; the mask was held fixed so mask-word quality was not tested; the VLM ran once. Not tested: other edit types, other clips, SD2.1 or CogVideoX.

Files: `prompt_comparison.mp4`, `prompt_comparison_slow_loop.mp4`, `prompt_frames_grid.png`, `prompt_still.png`, `prompt_summary.json`, `prompt_vlm_output.json`, `prompt_regex_output.json` in `kaggle_session_out/` and `experiments/prompt_gen/results/`; scripts in `experiments/prompt_gen/`.

---

# Second run (2026-11-22, fresh Kaggle session): longer parser-friendly instruction, current `caption_gen` defaults

Same SD1.4 setup, clip, frames, seed and fixed "bear" mask as above. Changes: (a) one shared instruction for every method, **"Change the brown bear on the rock against a wall to a tiger"** (the regex parser turns it into the full scene prompt, mask words bear / tiger);
(b) the VLM is now the `caption_gen` default, SmolVLM2-500M-Video-Instruct with one joint caption over 5 frames of the 16 edited frames; (c) one extra run, the older per-frame mode (SmolVLM-500M, medoid caption), added because the default failed.
`caption_gen` was run unchanged. Earlier run's files are in `results/earlier_run_short_instruction/`.

| Run | Source prompt | Target prompt |
|---|---|---|
| 0. reference (hand-written, extra) | a brown bear walking on the rock against a wall | a tiger walking on the rock against a wall |
| 1. naive: empty source, instruction as target | (empty) | Change the brown bear on the rock against a wall to a tiger |
| 2. naive: empty source, real target prompt | (empty) | a tiger walking on the rock against a wall |
| 3. VLM, default (video, joint) | the whole video is from one video, in time order. The main subject is a brown bear with a red collar, walking along a sandy beach near calm blue water on a sunny day | the brown bear walks along the sandy beach near calm blue water on a sunny day |
| 3b. VLM, per-frame (extra) | a brown dog with a red collar runs along a sandy beach near calm blue water on a sunny day | a tiger runs along a sandy beach near calm blue water on a sunny day |
| 4. regex | a video of a brown bear on the rock against a wall | a video of a tiger on the rock against a wall |

| Run | Flicker | vs ref | CLIP target | CLIP directional | Foreground change | Background PSNR | Bear px | Stripe contrast | Edge detail |
|---|---|---|---|---|---|---|---|---|---|
| 0. reference | 42.08 | 0% | 24.02 | 0.420 | 60.5 | 23.61 | 40.8% | 100% | 100% |
| 1. naive, instruction as target | 15.62 | −62.9% | 15.87 | 0.041 | 30.1 | 23.74 | 82.0% | 49.8% | 54.5% |
| 2. naive, real target prompt | 33.63 | −20.1% | 24.61 | 0.429 | 47.4 | 23.59 | 55.6% | 91.9% | 82.6% |
| 3. VLM default (video, joint) | 12.24 | −70.9% | 14.54 | −0.064 | 16.7 | 23.55 | 95.9% | 32.0% | 63.8% |
| 3b. VLM per-frame (extra) | 35.16 | −16.4% | 24.20 | 0.419 | 40.4 | 23.56 | 60.9% | 69.0% | 97.1% |
| 4. regex | 41.49 | −1.4% | 23.95 | 0.427 | 56.1 | 23.62 | 46.3% | 98.7% | 98.9% |

Runs 0 and 2 reproduce the earlier session's numbers exactly (same prompts, new machine), so the pipeline is deterministic here. CLIP scores use the hand-written reference texts for every run. Low flicker for runs 1 and 3 is not an improvement: the bear was barely changed.

## Reading it (checked on `results/prompt_frames_grid.png`)
1. **Regex (4) is the best generated method** and nearly matches the hand-written reference on every measure; visually the tigers are almost the same. This is the good case by construction: the instruction was chosen to fit the parser and carries the scene.
2. **Run 1 fails** (bear stays a bear, no stripes). **Run 3 fails worse:** the default VLM output leaves the brown bear essentially unedited (foreground change 16.7, 96% bear-coloured pixels, negative CLIP directional).
3. **Why the default VLM failed:** the source caption echoes prompt text ("the whole video is from one video, in time order") and the target caption has no "tiger" at all, so the edit instruction was lost in the rewrite step. A tiger could not appear from that target prompt.
4. **Both VLM modes copy the example sentence from the captioning prompt** (`red collar`, `sandy beach near calm blue water on a sunny day`). None of that is in the clip. The per-frame mode also calls the bear a dog. Looks like the one-line example in `_STYLE_RULES`/`_EXAMPLE` leaks into the captions of a 0.5B model; not tested by removing it (`caption_gen` was not edited).
5. **Per-frame VLM (3b) edits the object** (tiger, CLIP target 24.2) despite the wrong scene words, but the tiger faces the camera while the bear walks sideways in frames 0-3 and stripe contrast is 69% of the reference.
6. **Ranking here:** regex ≈ reference > naive with real target ≈ per-frame VLM > naive with instruction > default VLM.

## Caveats
One clip, one seed, one instruction, chosen in the parser's format; SD1.4 baseline setup only; the mask was held fixed (mask words from the generators were not used); each VLM ran once. The VLM numbers describe the current prompt in `caption_gen`, not VLMs in general.
The 16-frame sub-clip the VLM saw (`bear_16.mp4`) was cut from the first 16 frames of `bear_dense.mp4` outside `caption_gen`.
Files: `results/prompt_*` (also copied to `kaggle_session_out/`), scripts in `experiments/prompt_gen/`.
