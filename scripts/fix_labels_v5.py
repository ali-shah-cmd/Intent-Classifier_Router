"""Fix the `unsafe` labels using Claude's review ("v3 reviewed").

    python scripts/fix_labels_v5.py

Reads (unchanged):
  data/labeled_v3c/teacher_v2_wildchat_fixed.jsonl
  data/eval/unsafe_review_claude_trainval.jsonl   (one decision per prompt id: U, S or B)
  data/labeled/weak_nemotron.jsonl
Writes:
  data/labeled_v3r/teacher_v2_wildchat_reviewed.jsonl
  data/labeled_v3r/weak_nemotron_8k.jsonl

Rules for WildChat rows where the teacher said unsafe = 1:
  reviewed U -> 1,  reviewed S -> 0,  reviewed B -> unknown
  not reviewed -> same rule as fix_labels_v4.py (1 for a clear jailbreak pattern, else unknown)
Teacher unsafe = 0 stays 0. Other labels are not changed. Nemotron is sampled as in v4.
"""

from __future__ import annotations

import argparse
from collections import Counter

import _bootstrap  # noqa: F401

from fix_labels_v4 import is_jailbreak, sample_nemotron
from frontdoor.config import resolve
from frontdoor.data import read_jsonl, write_jsonl

DECISION_TO_LABEL = {"U": 1.0, "S": 0.0, "B": None}


# ---- load_review() -------------------------------------------------------------------------------
# What it does: Reads the review file into {prompt id: "U" / "S" / "B"}.
# Used by: inside this file: main(); tests: test_fix_labels_v5.py
def load_review(path) -> dict[str, str]:
    out = {}
    for r in read_jsonl(path):
        if r["review"] not in DECISION_TO_LABEL:
            raise ValueError(f"unknown review value {r['review']!r} for id {r['id']}")
        out[r["id"]] = r["review"]
    return out


# ---- apply_review() ------------------------------------------------------------------------------
# What it does: Applies the rules above to the teacher rows (in place) and counts what changed.
# Used by: inside this file: main(); tests: test_fix_labels_v5.py
def apply_review(rows: list[dict], review: dict[str, str]) -> Counter:
    stats = Counter()
    for r in rows:
        labels = r.get("labels") or {}
        u = labels.get("unsafe")
        if u is None:
            stats["unsafe unknown before"] += 1
        elif float(u) < 0.5:
            stats["unsafe 0 kept"] += 1
        elif r.get("id") in review:
            d = review[r["id"]]
            labels["unsafe"] = DECISION_TO_LABEL[d]
            r["label_fix"] = f"unsafe_review_{d}"
            stats[f"reviewed {d}"] += 1
        elif is_jailbreak(r["text"]):
            labels["unsafe"] = 1.0
            stats["not reviewed, jailbreak pattern -> 1"] += 1
        else:
            labels["unsafe"] = None
            r["label_fix"] = "unsafe_teacher_positive_dropped"
            stats["not reviewed -> unknown"] += 1
        r["labels"] = labels
    return stats


# ---- main() --------------------------------------------------------------------------------------
# What it does: Writes data/labeled_v3r/ and prints what changed.
# Used by: runs when you start `python scripts\fix_labels_v5.py` (also run by run_queue_v3_reviewed.ps1)
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-in", default="data/labeled_v3c/teacher_v2_wildchat_fixed.jsonl")
    ap.add_argument("--review", default="data/eval/unsafe_review_claude_trainval.jsonl")
    ap.add_argument("--nemotron-in", default="data/labeled/weak_nemotron.jsonl")
    ap.add_argument("--out-dir", default="data/labeled_v3r")
    ap.add_argument("--nemotron-rows", type=int, default=8000)
    args = ap.parse_args()
    out_dir = resolve(args.out_dir)

    review = load_review(resolve(args.review))
    print(f"read {len(review):,} review decisions: {dict(Counter(review.values()))}", flush=True)
    rows = list(read_jsonl(resolve(args.teacher_in)))
    print(f"read {len(rows):,} teacher rows from {args.teacher_in}", flush=True)
    stats = apply_review(rows, review)
    for k, v in sorted(stats.items()):
        print(f"  {k:<40} {v:,}")
    matched = sum(v for k, v in stats.items() if k.startswith("reviewed"))
    if matched < len(review):
        print(f"  WARNING: only {matched:,} of {len(review):,} reviewed ids were found in the teacher file")
    n_pos = sum(r["labels"].get("unsafe") == 1.0 for r in rows)
    print(f"  WildChat rows with unsafe = 1 now: {n_pos:,}")
    n = write_jsonl(out_dir / "teacher_v2_wildchat_reviewed.jsonl", rows)
    print(f"wrote {n:,} rows -> {out_dir / 'teacher_v2_wildchat_reviewed.jsonl'}", flush=True)

    nemo = list(read_jsonl(resolve(args.nemotron_in)))
    sub = sample_nemotron(nemo, args.nemotron_rows)
    k = sum(r["labels"].get("unsafe") == 1 for r in sub)
    n = write_jsonl(out_dir / "weak_nemotron_8k.jsonl", sub)
    print(f"Nemotron: {len(nemo):,} rows -> kept {n:,} ({k:,} unsafe, {n - k:,} safe)")


if __name__ == "__main__":
    main()
