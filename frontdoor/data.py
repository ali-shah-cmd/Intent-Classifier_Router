# ================================================================================================
# WHAT THIS FILE DOES
#   Small tools for the .jsonl data files (one JSON row per line).
#   - read_jsonl / write_jsonl: read and write rows one line at a time (big files never need to fit
#     in memory; non-English text is kept as is).
#   - normalize_for_dedup / text_id: a short fixed id from the prompt's lower-cased text, so the same
#     prompt always gets the same id and duplicates are recognised (review files store only ids).
#   - split_of: train / val / test chosen from that hash: looks random, but re-running gives the
#     same split and duplicates always land in the same pile (no leaks into the test set).
#   - merge_label_dicts: same prompt labeled in two files -> known beats unknown; two known values
#     are averaged.
# USED FOR: almost every data script (extract_prompts, teacher labeling, fix_labels_*, make_splits*)
#   and the training / evaluation scripts. NEEDS: standard library only.
# ================================================================================================
"""Small JSONL helpers shared by the data scripts (torch-free)."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Iterator


# ---- read_jsonl() --------------------------------------------------------------------------------
# What it does: Reads a .jsonl file one example (line) at a time.
# Used by: benchmark.py, evaluate_review.py, evaluate_v3.py, finetune.py, finetune_v3.py,
#          finetune_v3b.py, fix_labels_v3.py, fix_labels_v4.py, make_splits.py, make_splits_v2.py,
#          outcome_label.py, teacher_label.py, teacher_label_v2.py; tests: test_labels_and_data.py
def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({e})") from e


# ---- write_jsonl() -------------------------------------------------------------------------------
# What it does: Writes examples to a .jsonl file, one per line, and returns how many were written.
# Used by: build_nemotron_labels.py, build_weak_labels.py, extract_prompts.py, fix_labels_v3.py,
#          fix_labels_v4.py, make_splits.py, make_splits_v2.py; tests: test_labels_and_data.py
def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]], append: bool = False) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


# ---- normalize_for_dedup() -----------------------------------------------------------------------
# What it does: Lower-cases a prompt and collapses whitespace, so near-identical copies look the
#               same.
# Used by: make_splits_v2.py; inside this file: split_of(), text_id()
def normalize_for_dedup(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split())


# ---- text_id() -----------------------------------------------------------------------------------
# What it does: A short stable id for a prompt (a hash of its normalised text); copies get the same
#               id.
# Used by: build_nemotron_labels.py, build_weak_labels.py, extract_prompts.py, make_splits.py,
#          make_splits_v2.py; tests: test_labels_and_data.py
def text_id(text: str) -> str:
    """Stable id for a prompt; near-identical prompts (case/whitespace) collide on purpose."""
    return hashlib.sha1(normalize_for_dedup(text).encode("utf-8")).hexdigest()[:16]


# ---- split_of() ----------------------------------------------------------------------------------
# What it does: Decides train / val / test for a prompt from a hash of its text, so the same prompt
#               always lands in the same pile.
# Used by: make_splits.py, make_splits_v2.py; tests: test_labels_and_data.py
def split_of(text: str, val_frac: float, test_frac: float) -> str:
    """Deterministic train/val/test assignment from the text hash.

    Duplicates always land in the same split, so there is no leakage.
    """
    if val_frac < 0 or test_frac < 0 or val_frac + test_frac >= 1:
        raise ValueError("need 0 <= val_frac, test_frac and val_frac + test_frac < 1")
    h = int(hashlib.sha1(("split:" + normalize_for_dedup(text)).encode("utf-8")).hexdigest()[:8], 16)
    u = h / 0xFFFFFFFF
    if u < test_frac:
        return "test"
    if u < test_frac + val_frac:
        return "val"
    return "train"


# ---- merge_label_dicts() -------------------------------------------------------------------------
# What it does: Combines labels for the same prompt from two files: a known value beats unknown; two
#               known values are averaged.
# Used by: make_splits.py, make_splits_v2.py; tests: test_labels_and_data.py
def merge_label_dicts(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Combine labels for the same prompt from two sources.

    Known values win over unknown (None). If both are known, the average is
    used, which gives a soft label when sources disagree.
    """
    out = dict(a)
    for k, v in b.items():
        if v is None:
            out.setdefault(k, None)
        elif out.get(k) is None:
            out[k] = v
        else:
            out[k] = (float(out[k]) + float(v)) / 2.0
    return out
