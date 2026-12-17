"""Tokenize the corpus shards into flat uint16 token files for pretraining.

    python scripts/tokenize_corpus.py

Writes data/tokens/train.bin and data/tokens/val.bin. Documents are joined
with [SEP]; pretraining samples random 126-token windows from these files.
About 0.5% of documents (chosen by hash, so it is reproducible) go to val.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401

from frontdoor.config import ModelConfig, load_yaml, resolve
from frontdoor.encoding import SPECIAL_TOKENS


# ---- is_val() ------------------------------------------------------------------------------------
# What it does: True if a document goes to the pretraining val split (md5 of its first 2,000
#               characters < 0.005). The clean test set relies on this exact rule.
# Used by: inside this file: main(); tests: test_make_splits_v2.py
def is_val(text: str, val_frac: float) -> bool:
    h = int(hashlib.md5(text[:2000].encode("utf-8")).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < val_frac


# ---- main() --------------------------------------------------------------------------------------
# What it does: Tokenizes all corpus shards into data/tokens/train.bin and val.bin (documents joined
#               with [SEP]).
# Used by: runs when you start `python scripts\tokenize_corpus.py`
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus-config", default="configs/corpus.yaml")
    ap.add_argument("--model-config", default="configs/model.yaml")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer/tokenizer.json")
    ap.add_argument("--out-dir", default="data/tokens")
    ap.add_argument("--val-frac", type=float, default=0.005)
    ap.add_argument("--batch-docs", type=int, default=2000)
    args = ap.parse_args()

    from tokenizers import Tokenizer

    mcfg = ModelConfig.from_yaml(resolve(args.model_config))
    tok = Tokenizer.from_file(str(resolve(args.tokenizer)))
    if [tok.token_to_id(t) for t in SPECIAL_TOKENS] != mcfg.special_ids:
        raise SystemExit("tokenizer special ids do not match configs/model.yaml")
    if tok.get_vocab_size() > mcfg.vocab_size:
        raise SystemExit(f"tokenizer vocab {tok.get_vocab_size()} > model vocab_size {mcfg.vocab_size}")
    sep = mcfg.sep_id

    ccfg = load_yaml(resolve(args.corpus_config))
    root = resolve(ccfg["output_dir"])
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {"train": open(out_dir / "train.bin", "wb"), "val": open(out_dir / "val.bin", "wb")}
    totals = {"train": 0, "val": 0}

    # Helper inside main(): tokenizes a batch of documents, appends their ids (each followed by [SEP]) to
    # train.bin or val.bin and returns how many tokens were written.
    def flush(batch: list[str], split: str) -> int:
        if not batch:
            return 0
        encs = tok.encode_batch(batch, add_special_tokens=False)
        n = 0
        parts = []
        for e in encs:
            parts.append(np.asarray(e.ids, dtype=np.uint16))
            parts.append(np.asarray([sep], dtype=np.uint16))
            n += len(e.ids) + 1
        np.concatenate(parts).tofile(files[split])
        totals[split] += n
        return n

    t0 = time.time()
    try:
        for src in ccfg["sources"]:
            shard_dir = root / src["name"]
            if not shard_dir.is_dir():
                print(f"[{src['name']}] missing, skipped")
                continue
            src_tokens = 0
            buf = {"train": [], "val": []}
            for shard in sorted(shard_dir.glob("shard_*.jsonl")):
                with open(shard, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        text = json.loads(line)["text"]
                        split = "val" if is_val(text, args.val_frac) else "train"
                        buf[split].append(text)
                        if len(buf[split]) >= args.batch_docs:
                            src_tokens += flush(buf[split], split)
                            buf[split] = []
            for split in ("train", "val"):
                src_tokens += flush(buf[split], split)
            print(f"[{src['name']}] {src_tokens / 1e6:,.1f}M tokens "
                  f"({time.time() - t0:,.0f}s elapsed)", flush=True)
    finally:
        for fh in files.values():
            fh.close()

    for split, n in totals.items():
        print(f"{split}: {n:,} tokens -> {out_dir / (split + '.bin')}")
    if totals["val"] < 10_000:
        print("warning: the validation split is very small; use a bigger corpus or a larger --val-frac")


if __name__ == "__main__":
    main()
