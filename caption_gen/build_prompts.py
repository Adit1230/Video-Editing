"""(video, instruction) -> source/target prompts + mask words, in one of two independent versions.

  --mode regex : instruction text only; no video, no model          (regex_version.py)
  --mode vlm   : small VLM makes source, target and mask words      (vlm_version.py)

Examples:
  python build_prompts.py --mode regex --instruction "change the dog on the beach to a cat"
  python build_prompts.py --mode vlm --video clip.mp4 --instruction "change the dog to a cat"
  python build_prompts.py --mode vlm --manifest items.jsonl --out out.jsonl   # {"video","instruction"} per line
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["regex", "vlm"], required=True)
    ap.add_argument("--instruction")
    ap.add_argument("--video")
    ap.add_argument("--manifest", help="jsonl: {video, instruction} per line")
    ap.add_argument("--out", help="output jsonl (manifest mode)")
    ap.add_argument("--model", default=None, help="HF model id for vlm mode (default SmolVLM2-500M-Video-Instruct)")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--per-frame", action="store_true",
                    help="vlm mode: caption each frame separately and keep the medoid instead of the default "
                         "joint all-frames caption (pair with --model HuggingFaceTB/SmolVLM-500M-Instruct)")
    a = ap.parse_args()

    if a.mode == "regex":
        from regex_version import regex_prompts
        run = lambda item: regex_prompts(item["instruction"])
    else:
        from vlm_captioner import DEFAULT_MODEL, VLMCaptioner
        from vlm_version import vlm_prompts
        cap = VLMCaptioner(a.model or DEFAULT_MODEL)
        run = lambda item: vlm_prompts(cap, item["video"], item["instruction"], a.frames, joint=not a.per_frame)

    if a.manifest:
        out = open(a.out, "w") if a.out else sys.stdout
        for line in open(a.manifest):
            if line.strip():
                item = json.loads(line)
                r = run(item)
                r["video"] = item.get("video")
                out.write(json.dumps(r) + "\n")
        if a.out:
            out.close()
    else:
        if not a.instruction or (a.mode == "vlm" and not a.video):
            ap.error("need --instruction (and --video for vlm mode), or --manifest")
        print(json.dumps(run({"instruction": a.instruction, "video": a.video}), indent=2))


if __name__ == "__main__":
    main()
