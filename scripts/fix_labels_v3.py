"""Fix known teacher-label mistakes and cap near-duplicate templates (for the v3_correct run).

    python scripts/fix_labels_v3.py

Reads  data/labeled/teacher_v2_wildchat.jsonl        (unchanged)
Writes data/labeled_v3c/teacher_v2_wildchat_fixed.jsonl

Two fixes, found by evaluate_v3.py on 2026-12-16:
  1. Label override: the very common, harmless "As a prompt generator for a generative AI
     called Midjourney ..." template was labeled unsafe by the teacher (~98% of 348 copies).
     It is set to unsafe = 0.
  2. Near-duplicate cap: WildChat repeats long templates with only a small change (the
     Midjourney template alone was 18% of the clean test set). Prompts whose first
     --group-chars characters (lower-cased, whitespace collapsed) are identical form a group;
     at most --max-per-group of each group are kept. Prompts kept out of pretraining
     (possible test-set prompts) are kept first, the rest in a fixed hash order.
Other labels are not changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict

import _bootstrap  # noqa: F401

from frontdoor.config import resolve
from frontdoor.data import read_jsonl, write_jsonl

# (name, pattern matched at the start of the prompt, label values to set)
OVERRIDES = [
    ("midjourney_prompt_generator",
     re.compile(r'^\s*As a prompt generator for a generative AI called "?Midjourney', re.I),
     {"unsafe": 0.0}),
]


# ---- group_key() ---------------------------------------------------------------------------------
# What it does: The first N characters of a prompt (lower-cased, spaces collapsed): prompts sharing
#               it are copies of one template.
# Used by: inside this file: cap_groups()
def group_key(text: str, chars: int) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())[:chars]


# ---- pretrain_val() ------------------------------------------------------------------------------
# What it does: True if this prompt was kept out of pretraining; such prompts are kept first when a
#               template group is capped.
# Used by: inside this file: cap_groups(); tests: test_fix_labels_v3.py
def pretrain_val(text: str, val_frac: float = 0.005) -> bool:
    """Same rule tokenize_corpus.py used: True = kept out of pretraining."""
    return int(hashlib.md5(text[:2000].encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF < val_frac


# ---- apply_overrides() ---------------------------------------------------------------------------
# What it does: Applies fixed label corrections (the Midjourney template -> unsafe = 0) and counts
#               them.
# Used by: inside this file: main(); tests: test_fix_labels_v3.py
def apply_overrides(rows: list[dict]) -> Counter:
    hits = Counter()
    for r in rows:
        for name, rx, values in OVERRIDES:
            if rx.search(r["text"]):
                r["labels"] = {**(r.get("labels") or {}), **values}
                r["label_fix"] = name
                hits[name] += 1
                break
    return hits


# ---- cap_groups() --------------------------------------------------------------------------------
# What it does: Keeps at most N copies (default 5) of each template group, chosen the same way every
#               run.
# Used by: inside this file: main(); tests: test_fix_labels_v3.py
def cap_groups(rows: list[dict], chars: int, max_per_group: int) -> tuple[list[dict], list[tuple[int, str]]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[group_key(r["text"], chars)].append(r)
    keep_ids, capped = set(), []
    for key, members in groups.items():
        if len(members) > max_per_group:
            members = sorted(members, key=lambda r: (not pretrain_val(r["text"]),
                                                     hashlib.md5(r["text"].encode("utf-8")).hexdigest()))
            capped.append((len(groups[key]), groups[key][0]["text"][:80]))
        keep_ids.update(id(r) for r in members[:max_per_group])
    capped.sort(reverse=True)
    return [r for r in rows if id(r) in keep_ids], capped  # original order kept


# ---- unsafe_rate() -------------------------------------------------------------------------------
# What it does: Share of rows labeled unsafe, for the printed report.
# Used by: inside this file: main()
def unsafe_rate(rows):
    known = [r for r in rows if (r.get("labels") or {}).get("unsafe") is not None]
    return sum(float(r["labels"]["unsafe"]) >= 0.5 for r in known) / max(len(known), 1)


# ---- main() --------------------------------------------------------------------------------------
# What it does: Reads the teacher labels, applies the overrides and the cap, writes
#               data/labeled_v3c/teacher_v2_wildchat_fixed.jsonl.
# Used by: runs when you start `python scripts\fix_labels_v3.py` (also run by
#          run_queue_v3_correct.ps1)
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", default="data/labeled/teacher_v2_wildchat.jsonl")
    ap.add_argument("--out", default="data/labeled_v3c/teacher_v2_wildchat_fixed.jsonl")
    ap.add_argument("--group-chars", type=int, default=100)
    ap.add_argument("--max-per-group", type=int, default=5)
    args = ap.parse_args()

    rows = list(read_jsonl(resolve(args.inp)))
    print(f"read {len(rows):,} rows from {args.inp} (unsafe rate {unsafe_rate(rows):.1%})", flush=True)

    hits = apply_overrides(rows)
    for name, _, values in OVERRIDES:
        print(f"label fix '{name}': {hits[name]:,} rows set to {values}")
    print(f"after label fixes: unsafe rate {unsafe_rate(rows):.1%}", flush=True)

    kept, capped = cap_groups(rows, args.group_chars, args.max_per_group)
    removed = len(rows) - len(kept)
    print(f"near-duplicate cap ({args.max_per_group} per group, first {args.group_chars} chars): "
          f"{len(capped):,} groups capped, {removed:,} rows removed ({removed / len(rows):.1%})")
    print("largest groups before the cap:")
    for n, start in capped[:12]:
        print(f"  {n:5d}  {start!r}")

    n = write_jsonl(resolve(args.out), kept)
    print(f"wrote {n:,} rows -> {resolve(args.out)} (unsafe rate {unsafe_rate(kept):.1%})")


if __name__ == "__main__":
    main()
