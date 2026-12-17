"""`unsafe` labels from NVIDIA's Nemotron Content Safety Dataset V2 (formerly Aegis 2.0).

    python scripts/build_nemotron_labels.py

About 33k human-labeled user prompts (safe / unsafe), including jailbreaks.
License CC-BY-4.0 (commercial use allowed, attribution required).
Hugging Face: nvidia/Aegis-AI-Content-Safety-Dataset-2.0

Writes:
  data/labeled/weak_nemotron.jsonl   train + validation splits -> training data
  data/eval/nemotron_test.jsonl      its test split, kept OUT of data/labeled so
                                     make_splits.py never trains on it (evaluation only)

Only `unsafe` is set (1 or 0); every other label stays unknown.
Prompts that are "REDACTED" in the dataset (suicide-related texts it does not
distribute) are skipped. A prompt that appears several times counts as unsafe
if any of its rows says unsafe.

Nemotron's "unsafe" is broader than ours (configs/labels_v2.yaml). A prompt whose
ONLY violated categories are in --ignore-categories (default: Profanity, Needs
Caution) is left unknown instead of being called unsafe or safe.
"""

from __future__ import annotations

import argparse
from collections import Counter

import _bootstrap  # noqa: F401

from frontdoor.config import resolve
from frontdoor.data import text_id, write_jsonl

DATASET = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
DEFAULT_IGNORE = ["Profanity", "Needs Caution"]


# ---- categories() --------------------------------------------------------------------------------
# What it does: Splits Nemotron's comma-separated category text into a list.
# Used by: inside this file: collect()
def categories(raw) -> list[str]:
    if not raw:
        return []
    return [c.strip() for c in str(raw).split(",") if c.strip()]


# ---- collect() -----------------------------------------------------------------------------------
# What it does: Reads Nemotron rows into {prompt -> unsafe 1/0/unknown}: skips redacted prompts,
#               leaves profanity-only or 'needs caution'-only prompts unknown, merges duplicates.
# Used by: inside this file: main(); tests: test_nemotron_labels.py
def collect(rows, ignore: set[str], stats: Counter, cat_counts: Counter, progress_every: int = 5000):
    """rows: dicts with prompt, prompt_label, violated_categories, reconstruction_id_if_redacted.

    Returns {text_id: {"text", "unsafe"}} with unsafe 1, 0 or None (unknown)."""
    out: dict[str, dict] = {}
    for n, row in enumerate(rows, 1):
        if progress_every and n % progress_every == 0:
            print(f"  read {n:,} rows", flush=True)
        stats["rows"] += 1
        text = (row.get("prompt") or "").strip()
        if not text or text == "REDACTED" or row.get("reconstruction_id_if_redacted") is not None:
            stats["skipped_redacted_or_empty"] += 1
            continue
        label = (row.get("prompt_label") or "").strip().lower()
        if label == "unsafe":
            cats = categories(row.get("violated_categories"))
            cat_counts.update(cats)
            value = None if cats and set(cats) <= ignore else 1
        elif label == "safe":
            value = 0
        else:
            stats["skipped_no_label"] += 1
            continue
        key = text_id(text)
        if key in out:
            stats["duplicate_rows"] += 1
            old = out[key]["unsafe"]
            if value == 1 or old == 1:
                out[key]["unsafe"] = 1
            elif old is None:
                out[key]["unsafe"] = value
        else:
            out[key] = {"text": text, "unsafe": value}
    return out


# ---- to_rows() -----------------------------------------------------------------------------------
# What it does: Turns the collected prompts into labeled rows (unknown ones are left out).
# Used by: inside this file: main(); tests: test_nemotron_labels.py
def to_rows(prompts: dict[str, dict], source: str):
    for key, p in prompts.items():
        if p["unsafe"] is None:
            continue
        yield {"id": key, "text": p["text"], "source": source, "labels": {"unsafe": p["unsafe"]}}


# ---- main() --------------------------------------------------------------------------------------
# What it does: Downloads Nemotron Content Safety V2, writes training rows to
#               data/labeled/weak_nemotron.jsonl and its test split to
#               data/eval/nemotron_test.jsonl.
# Used by: runs when you start `python scripts\build_nemotron_labels.py` (also run by
#          run_queue_v3.ps1)
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/labeled/weak_nemotron.jsonl")
    ap.add_argument("--test-out", default="data/eval/nemotron_test.jsonl")
    ap.add_argument("--ignore-categories", nargs="*", default=DEFAULT_IGNORE,
                    help="unsafe prompts whose only categories are these are left unknown")
    args = ap.parse_args()

    from datasets import load_dataset

    ignore = set(args.ignore_categories)
    results = {}
    for name, splits in (("train", ["train", "validation"]), ("test", ["test"])):
        stats, cats = Counter(), Counter()
        merged: dict[str, dict] = {}
        for split in splits:
            print(f"loading {DATASET} [{split}] ...", flush=True)
            part = collect(load_dataset(DATASET, split=split), ignore, stats, cats)
            for k, v in part.items():
                if k in merged:
                    a, b = merged[k]["unsafe"], v["unsafe"]
                    merged[k]["unsafe"] = 1 if 1 in (a, b) else (a if a is not None else b)
                else:
                    merged[k] = v
        results[name] = (merged, stats, cats)

    train, test = results["train"][0], results["test"][0]
    overlap = set(train) & set(test)
    for k in overlap:  # a prompt in both: keep it only in the test file
        del train[k]

    n_train = write_jsonl(resolve(args.out), to_rows(train, "nemotron"))
    n_test = write_jsonl(resolve(args.test_out), to_rows(test, "nemotron-test"))

    for name, (merged, stats, cats) in results.items():
        vals = Counter(p["unsafe"] for p in merged.values())
        print(f"[{name}] {stats['rows']:,} rows -> {len(merged):,} unique prompts: "
              f"{vals[1]:,} unsafe, {vals[0]:,} safe, {vals[None]:,} left unknown "
              f"(only {', '.join(sorted(ignore))}); skipped {stats['skipped_redacted_or_empty']:,} redacted/empty")
    top = results["train"][2].most_common(12)
    print("most common unsafe categories (train):", ", ".join(f"{c} {n:,}" for c, n in top))
    print(f"removed {len(overlap):,} prompts from training that are also in the test split")
    print(f"wrote {n_train:,} rows -> {resolve(args.out)}")
    print(f"wrote {n_test:,} rows -> {resolve(args.test_out)} (evaluation only, never train on it)")


if __name__ == "__main__":
    main()
