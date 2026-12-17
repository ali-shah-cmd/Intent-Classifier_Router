"""Merge all labeled files into train / val / test splits.

    python scripts/make_splits.py                       # every data/labeled/*.jsonl except splits
    python scripts/make_splits.py --inputs data/labeled/teacher_wildchat.jsonl data/labeled/weak_mbpp.jsonl

Rows for the same prompt (same normalized text) from different files are merged
into one row (e.g. teacher labels + outcome label). The split is decided by a
hash of the text, so duplicates never leak across splits and re-running gives
the same split.
"""

import argparse
from collections import Counter

import _bootstrap  # noqa: F401

from frontdoor.config import resolve
from frontdoor.data import merge_label_dicts, read_jsonl, split_of, text_id, write_jsonl
from frontdoor.labels import LabelSet

SPLIT_FILES = {"train.jsonl", "val.jsonl", "test.jsonl"}


# ---- main() --------------------------------------------------------------------------------------
# What it does: (old version; v3 uses make_splits_v2.py) Merges all labeled files (same prompt ->
#   one row), splits them into train/val/test by a hash of the text and writes the three files.
# Used by: runs when you start `python scripts\make_splits.py`
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="*")
    ap.add_argument("--labeled-dir", default="data/labeled")
    ap.add_argument("--labels", default="configs/labels.yaml")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--test-frac", type=float, default=0.05)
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
        print(f"{path.name}: {n:,} rows")

    splits: dict[str, list] = {"train": [], "val": [], "test": []}
    for row in merged.values():
        splits[split_of(row["text"], args.val_frac, args.test_frac)].append(row)

    for name, rows in splits.items():
        write_jsonl(labeled_dir / f"{name}.jsonl", rows)
        known = Counter()
        pos = Counter()
        for r in rows:
            for k, v in r["labels"].items():
                if v is not None:
                    known[k] += 1
                    pos[k] += float(v) >= 0.5
        stats = ", ".join(f"{k} {pos[k]}/{known[k]}" for k in labels.names if known[k])
        print(f"{name}: {len(rows):,} prompts | positives/labeled: {stats}")


if __name__ == "__main__":
    main()
