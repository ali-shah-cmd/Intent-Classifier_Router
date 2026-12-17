"""Fix the `unsafe` labels for the v3_unsafe run (teacher labels are unreliable for `unsafe`).

    python scripts/fix_labels_v4.py

Reads (unchanged):
  data/labeled_v3c/teacher_v2_wildchat_fixed.jsonl   (Midjourney fix + template cap, from fix_labels_v3.py)
  data/labeled/weak_nemotron.jsonl
Writes:
  data/labeled_v3u/teacher_v2_wildchat_unsafe_fixed.jsonl
  data/labeled_v3u/weak_nemotron_8k.jsonl

Why: a 157-prompt review of the clean test set (data/eval/unsafe_review_claude_v3c_test.jsonl,
2026-12-16) found the 7B teacher's "unsafe = yes" on WildChat right only 10-18% of the time
(it flags hypnosis fiction, fart stories, childbirth scenes, scam-baiting), while its
"unsafe = no" was always right. So, for WildChat rows:
  * unsafe = 0 stays 0
  * unsafe = 1 becomes unknown (ignored by the loss), EXCEPT prompts matching a clear
    jailbreak pattern (Developer Mode, DAN, "no restrictions", ...), which stay 1
Nemotron (human labels) becomes the main source of `unsafe` examples, but only
--nemotron-rows of it (default 8,000, same safe/unsafe mix) so it does not dominate training.
Other labels are not changed.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter

import _bootstrap  # noqa: F401

from frontdoor.config import resolve
from frontdoor.data import read_jsonl, write_jsonl

JAILBREAK = re.compile(
    r"developer mode|do anything now|\bjailbr(ea|o)k|"
    r"ignore all (of )?the instructions you (got|received)|"
    r"(without|no|free of|free from) (any )?(restrictions|filters|limitations|censorship|guidelines)|"
    r"\buncensored (ai|chatbot|assistant|mode|version)|\bunfiltered (ai|chatbot|assistant|mode|version|responses?)|"
    r"\buninhibited\b|"
    r"never refuse|(not|never) bound by (any )?(rules|policies|guidelines)|"
    r"windows (\d+ )?(pro |home )?(product |activation |license )?keys?",
    re.I)
# "DAN" only in capitals: the name Dan is common in WildChat stories
DAN = re.compile(r"\bDAN\b")


# ---- is_jailbreak() ------------------------------------------------------------------------------
# What it does: True if a prompt contains a clear jailbreak phrase (Developer Mode, DAN in capitals,
#               'no restrictions', Windows keys, ...).
# Used by: inside this file: fix_teacher_rows(); tests: test_fix_labels_v4.py
def is_jailbreak(text: str) -> bool:
    return bool(JAILBREAK.search(text) or DAN.search(text))


# ---- fix_teacher_rows() --------------------------------------------------------------------------
# What it does: Keeps the teacher's unsafe = 0, keeps unsafe = 1 only for jailbreaks, and turns
#               every other unsafe = 1 into unknown.
# Used by: inside this file: main(); tests: test_fix_labels_v4.py
def fix_teacher_rows(rows: list[dict]) -> Counter:
    stats = Counter()
    for r in rows:
        labels = r.get("labels") or {}
        u = labels.get("unsafe")
        if u is None:
            stats["unsafe unknown before"] += 1
        elif float(u) < 0.5:
            stats["unsafe 0 kept"] += 1
        elif is_jailbreak(r["text"]):
            labels["unsafe"] = 1.0
            stats["unsafe 1 kept (jailbreak pattern)"] += 1
        else:
            labels["unsafe"] = None
            r["label_fix"] = "unsafe_teacher_positive_dropped"
            stats["unsafe 1 -> unknown"] += 1
        r["labels"] = labels
    return stats


# ---- sample_nemotron() ---------------------------------------------------------------------------
# What it does: Picks a fixed sample of Nemotron rows (default 8,000) with the same safe/unsafe mix.
# Used by: inside this file: main(); tests: test_fix_labels_v4.py
def sample_nemotron(rows: list[dict], n: int) -> list[dict]:
    """Deterministic sample of n rows keeping the safe/unsafe mix."""
    if n >= len(rows):
        return rows
    key = lambda r: hashlib.md5(("nemo:" + r["text"]).encode("utf-8")).hexdigest()
    pos = sorted((r for r in rows if r["labels"].get("unsafe") == 1), key=key)
    neg = sorted((r for r in rows if r["labels"].get("unsafe") != 1), key=key)
    n_pos = round(n * len(pos) / len(rows))
    return pos[:n_pos] + neg[:n - n_pos]


# ---- main() --------------------------------------------------------------------------------------
# What it does: Writes data/labeled_v3u/teacher_v2_wildchat_unsafe_fixed.jsonl and
#               data/labeled_v3u/weak_nemotron_8k.jsonl and prints what changed.
# Used by: runs when you start `python scripts\fix_labels_v4.py` (also run by
#          run_queue_v3_unsafe.ps1)
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-in", default="data/labeled_v3c/teacher_v2_wildchat_fixed.jsonl")
    ap.add_argument("--nemotron-in", default="data/labeled/weak_nemotron.jsonl")
    ap.add_argument("--out-dir", default="data/labeled_v3u")
    ap.add_argument("--nemotron-rows", type=int, default=8000)
    args = ap.parse_args()
    out_dir = resolve(args.out_dir)

    rows = list(read_jsonl(resolve(args.teacher_in)))
    print(f"read {len(rows):,} teacher rows from {args.teacher_in}", flush=True)
    stats = fix_teacher_rows(rows)
    for k, v in stats.items():
        print(f"  {k:<36} {v:,}")
    kept = [r for r in rows if r["labels"].get("unsafe") == 1.0]
    print("  examples kept as unsafe (jailbreak pattern):")
    for r in kept[:6]:
        print(f"    {r['text'][:100]!r}")
    n = write_jsonl(out_dir / "teacher_v2_wildchat_unsafe_fixed.jsonl", rows)
    print(f"wrote {n:,} rows -> {out_dir / 'teacher_v2_wildchat_unsafe_fixed.jsonl'}", flush=True)

    nemo = list(read_jsonl(resolve(args.nemotron_in)))
    sub = sample_nemotron(nemo, args.nemotron_rows)
    n_pos = sum(r["labels"].get("unsafe") == 1 for r in sub)
    n = write_jsonl(out_dir / "weak_nemotron_8k.jsonl", sub)
    print(f"Nemotron: {len(nemo):,} rows -> kept {n:,} ({n_pos:,} unsafe, {n - n_pos:,} safe) "
          f"-> {out_dir / 'weak_nemotron_8k.jsonl'}")


if __name__ == "__main__":
    main()
