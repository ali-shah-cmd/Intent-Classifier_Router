"""Small JSONL helpers shared by the data scripts (torch-free)."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Iterator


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


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]], append: bool = False) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def normalize_for_dedup(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split())


def text_id(text: str) -> str:
    """Stable id for a prompt; near-identical prompts (case/whitespace) collide on purpose."""
    return hashlib.sha1(normalize_for_dedup(text).encode("utf-8")).hexdigest()[:16]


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
