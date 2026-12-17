"""Merge all labeled files into train / val / test, with a CLEAN test set.

Copy of scripts/make_splits.py (unchanged) with one difference: `test` only gets
prompts the encoder never saw in pretraining, so test scores are honest.

    python scripts/make_splits_v2.py              # every data/labeled/*.jsonl except the split files

Rules for `test`:
  * WildChat prompts were in the pretraining corpus. Only those tokenize_corpus.py put
    in its *val* split (md5 of text[:2000] < 0.005) qualify, and all of them go to test
    (label them first with teacher_label_v2.py --clean-first).
  * Prompts from sources that were never in the corpus (e.g. your own traffic) qualify;
    a share --clean-test-frac of them goes to test.
  * Weak-label sources (Dolly, MBPP, ToxicChat, Nemotron) never go to test.
    (Nemotron has its own held-out test file in data/eval/.)
Everything else is split into train / val by a hash of the text, as before.
Rows for the same prompt (same normalized text) from different files are merged.
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter

import _bootstrap  # noqa: F401

from frontdoor.config import resolve
from frontdoor.data import merge_label_dicts, normalize_for_dedup, read_jsonl, split_of, text_id, write_jsonl
from frontdoor.labels import LabelSet

SPLIT_FILES = {"train.jsonl", "val.jsonl", "test.jsonl"}
WEAK_SOURCES = ("dolly", "mbpp", "toxic-chat", "nemotron")


# ---- pretrain_val() ------------------------------------------------------------------------------
# What it does: True if this prompt was kept out of pretraining (same md5 rule as
#               tokenize_corpus.py).
# Used by: inside this file: test_share(); tests: test_make_splits_v2.py
def pretrain_val(text: str, val_frac: float = 0.005) -> bool:
    """Same rule tokenize_corpus.py used: True = kept out of pretraining."""
    h = int(hashlib.md5(text[:2000].encode("utf-8")).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < val_frac


# ---- unit_hash() ---------------------------------------------------------------------------------
# What it does: A fixed number between 0 and 1 from a prompt's text, used for random-looking but
#               repeatable choices.
# Used by: inside this file: assign_split()
def unit_hash(text: str, salt: str) -> float:
    h = int(hashlib.sha1((salt + ":" + normalize_for_dedup(text)).encode("utf-8")).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF


# ---- test_share() --------------------------------------------------------------------------------
# What it does: How likely a prompt is to go to the clean test set: 0 for weak-label sources, 1 for
#               never-pretrained WildChat prompts, 0 for pretrained ones.
# Used by: inside this file: main(); tests: test_make_splits_v2.py
def test_share(text: str, sources: list[str], pretrain_sources: list[str], pretrain_val_frac: float,
               clean_test_frac: float, weak_sources=WEAK_SOURCES) -> float:
    """Share of prompts like this one that go to the clean test set."""
    if not any(not s.startswith(weak_sources) for s in sources):
        return 0.0                                    # weak labels only
    if any(p in s for s in sources for p in pretrain_sources):
        return 1.0 if pretrain_val(text, pretrain_val_frac) else 0.0
    return clean_test_frac                            # never in the pretraining corpus


# ---- assign_split() ------------------------------------------------------------------------------
# What it does: Puts one prompt in test, val or train using test_share and the hash.
# Used by: inside this file: main(); tests: test_make_splits_v2.py
def assign_split(text: str, share: float, val_frac: float) -> str:
    if share > 0 and unit_hash(text, "test") < share:
        return "test"
    return split_of(text, val_frac, 0.0)


# ---- main() --------------------------------------------------------------------------------------
# What it does: Merges all labeled files, deals them into train/val/test and prints the counts per
#               label.
# Used by: runs when you start `python scripts\make_splits_v2.py` (also run by run_queue_v3.ps1,
#          run_queue_v3_correct.ps1, run_queue_v3_unsafe.ps1)
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="*")
    ap.add_argument("--labeled-dir", default="data/labeled")
    ap.add_argument("--labels", default="configs/labels.yaml")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--clean-test-frac", type=float, default=0.5,
                    help="share of prompts from sources outside the pretraining corpus that go to test")
    ap.add_argument("--pretrain-sources", nargs="*", default=["wildchat"],
                    help="source names (substring match) whose prompts were in the pretraining corpus")
    ap.add_argument("--pretrain-val-frac", type=float, default=0.005,
                    help="must equal tokenize_corpus.py --val-frac used for data/tokens")
    args = ap.parse_args()

    labels = LabelSet.from_yaml(resolve(args.labels))
    labeled_dir = resolve(args.labeled_dir)
    if args.inputs:
        files = [resolve(p) for p in args.inputs]
    else:
        files = sorted(p for p in labeled_dir.glob("*.jsonl") if p.name not in SPLIT_FILES)
    if not files:
        raise SystemExit(f"no labeled files found in {labeled_dir}")

    merged: dict[str, dict] = {}
    for path in files:
        n = 0
        for row in read_jsonl(path):
            text = row["text"]
            labels.encode(row.get("labels"))  # validates names and values early
            key = text_id(text)
            if key in merged:
                m = merged[key]
                m["labels"] = merge_label_dicts(m["labels"], row.get("labels") or {})
                m["sources"] = sorted(set(m["sources"]) | {row.get("source", path.stem)})
            else:
                merged[key] = {"id": key, "text": text, "labels": dict(row.get("labels") or {}),
                               "sources": [row.get("source", path.stem)]}
            n += 1
        print(f"{path.name}: {n:,} rows", flush=True)

    splits: dict[str, list] = {"train": [], "val": [], "test": []}
    n_eligible = 0
    for row in merged.values():
        share = test_share(row["text"], row["sources"], args.pretrain_sources, args.pretrain_val_frac,
                           args.clean_test_frac)
        n_eligible += share > 0
        splits[assign_split(row["text"], share, args.val_frac)].append(row)
    print(f"{n_eligible:,} of {len(merged):,} prompts never seen in pretraining (test-eligible)")

    for name, rows in splits.items():
        write_jsonl(labeled_dir / f"{name}.jsonl", rows)
        known, pos = Counter(), Counter()
        for r in rows:
            for k, v in r["labels"].items():
                if v is not None:
                    known[k] += 1
                    pos[k] += float(v) >= 0.5
        stats = ", ".join(f"{k} {pos[k]}/{known[k]}" for k in labels.names if known[k])
        print(f"{name}: {len(rows):,} prompts | positives/labeled: {stats}")
        if name in ("val", "test") and known["unsafe"] and pos["unsafe"] < 30:
            print(f"  warning: only {pos['unsafe']} unsafe positives in {name} (calibration needs >= 30 in val)")
        if name == "test":
            by_src = Counter(s for r in rows for s in r["sources"])
            print(f"  test sources: {dict(by_src.most_common())}")


if __name__ == "__main__":
    main()
