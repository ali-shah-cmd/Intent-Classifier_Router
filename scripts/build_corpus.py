"""Stream the pretraining corpus from the Hugging Face Hub into JSONL shards.

    python scripts/build_corpus.py                      # full size (configs/corpus.yaml)
    python scripts/build_corpus.py --scale 0.001        # tiny smoke-test corpus
    python scripts/build_corpus.py --only wikipedia     # one source

Output: data/corpus/<source>/shard_00000.jsonl, ... with {"text": ...} per line.
Re-running a source overwrites it. Some datasets need `huggingface-cli login`
(and accepting their terms on the website) before they can be streamed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401

from frontdoor.config import load_yaml, resolve


# ---- iter_texts() --------------------------------------------------------------------------------
# What it does: Streams one source from Hugging Face and gives back its documents one at a time;
#   for WildChat it takes only the user's turns in the chosen language and skips exact duplicates.
# Used by: inside this file: build_source()
def iter_texts(src: dict, seen: set[bytes]):
    """Yield documents. Chat user turns are filtered by language and de-duplicated
    (WildChat repeats many template prompts thousands of times); `seen` is shared
    across sources in one run, so prompts in both WildChat releases are kept once."""
    from datasets import load_dataset

    ds = load_dataset(src["hf_path"], src.get("hf_config"), split=src.get("split", "train"),
                      streaming=True)
    kind, field = src.get("kind", "text"), src["field"]
    language = src.get("language")  # e.g. "English"; None keeps every language
    for row in ds:
        if language and kind == "chat_user_turns" and row.get("language") != language:
            continue
        if kind == "text":
            text = row.get(field)
            if isinstance(text, str):
                yield text
        elif kind == "chat_user_turns":
            for turn in row.get(field) or []:
                if isinstance(turn, dict) and turn.get("role") == "user":
                    text = turn.get("content")
                    if isinstance(text, str):
                        key = hashlib.blake2b(text.strip().encode("utf-8"), digest_size=8).digest()
                        if key in seen:
                            continue
                        seen.add(key)
                        yield text
        else:
            raise ValueError(f"unknown kind {kind!r} for source {src['name']}")


# ---- build_source() ------------------------------------------------------------------------------
# What it does: Builds one source: deletes its old shards, writes documents (min 20 chars, cut to
#   max_doc_chars) into shard files of docs_per_shard each until the source's character cap,
#   and prints progress.
# Used by: inside this file: main()
def build_source(src: dict, out_root: Path, scale: float, docs_per_shard: int, max_doc_chars: int,
                 seen: set[bytes]) -> None:
    target = int(float(src["target_chars"]) * scale)
    out_dir = out_root / src["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("shard_*.jsonl"):
        old.unlink()

    chars = docs = shard = in_shard = 0
    f = open(out_dir / f"shard_{shard:05d}.jsonl", "w", encoding="utf-8")
    t0 = time.time()
    try:
        for text in iter_texts(src, seen):
            text = text.strip()
            if len(text) < 20:
                continue
            text = text[:max_doc_chars]
            if in_shard >= docs_per_shard:
                f.close()
                shard += 1
                in_shard = 0
                f = open(out_dir / f"shard_{shard:05d}.jsonl", "w", encoding="utf-8")
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            chars += len(text)
            docs += 1
            in_shard += 1
            if docs % 50000 == 0:
                rate = chars / max(time.time() - t0, 1e-6) / 1e6
                print(f"  [{src['name']}] {docs:,} docs, {chars / 1e9:.2f}B chars ({rate:.1f}M chars/s)",
                      flush=True)
            if chars >= target:
                break
    finally:
        f.close()
    print(f"[{src['name']}] done: {docs:,} docs, {chars / 1e9:.3f}B chars, {shard + 1} shard(s)")


# ---- main() --------------------------------------------------------------------------------------
# What it does: Reads configs/corpus.yaml and builds every source (or only those given with --only).
# Used by: runs when you start `python scripts\build_corpus.py`
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/corpus.yaml")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every target_chars by this")
    ap.add_argument("--only", nargs="*", help="source names to build (default: all)")
    args = ap.parse_args()

    cfg = load_yaml(resolve(args.config))
    out_root = resolve(cfg["output_dir"])
    names = {s["name"] for s in cfg["sources"]}
    if args.only:
        missing = set(args.only) - names
        if missing:
            raise SystemExit(f"unknown source(s): {sorted(missing)}; available: {sorted(names)}")
    seen: set[bytes] = set()  # chat-turn hashes, shared across sources
    for src in cfg["sources"]:
        if args.only and src["name"] not in args.only:
            continue
        build_source(src, out_root, args.scale, int(cfg.get("docs_per_shard", 100000)),
                     int(cfg.get("max_doc_chars", 20000)), seen)


if __name__ == "__main__":
    main()
