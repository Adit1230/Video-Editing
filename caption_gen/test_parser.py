"""Plain-assert tests for the regex version (no model, no pytest): python test_parser.py
Expected values were written by hand, not generated - a FAIL can mean the expectation is wrong."""
from regex_version import regex_prompts

# (instruction, source_prompt, target_prompt, mask_source, mask_target, global_edit)
CASES = [
    ("Change the dog to a cat", "a video of a dog", "a video of a cat", ["dog"], ["cat"], False),
    ("change the dog on the beach to a cat", "a video of a dog on the beach", "a video of a cat on the beach",
     ["dog"], ["cat"], False),
    ("replace the car with a truck", "a video of a car", "a video of a truck", ["car"], ["truck"], False),
    ("make the car blue", "a video of a car", "a video of a blue car", ["car"], ["car"], False),
    ("make the red car blue", "a video of a red car", "a video of a blue car", ["car"], ["car"], False),
    ("change the color of the shirt to green", "a video of a shirt", "a video of a green shirt",
     ["shirt"], ["shirt"], False),
    ("add a hat to the man", "a video of a man", "a video of a man with a hat", [], ["hat"], False),
    ("remove the dog", "a video of a dog", "a video of an empty scene", ["dog"], [], False),
    ("remove the dog on the beach", "a video of a dog on the beach", "a video of the beach", ["dog"], [], False),
    ("make it snowy", "a video", "a video in snowy weather", [], [], True),
    ("turn it into an anime", "a video", "a video in an anime style", [], [], True),
]


def main():
    bad = 0
    for ins, s, t, ms, mt, g in CASES:
        r = regex_prompts(ins)
        got = (r["source_prompt"], r["target_prompt"], r["mask_words"]["source"], r["mask_words"]["target"], r["global_edit"])
        ok = got == (s, t, ms, mt, g)
        bad += not ok
        print("PASS" if ok else "FAIL", "|", ins, "->", got)
        if not ok:
            print("     expected:", (s, t, ms, mt, g))
    assert regex_prompts("do something weird")["parsed"] is False
    print(f"{len(CASES) - bad}/{len(CASES)} passed")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
