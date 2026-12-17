"""Train a byte-level BPE tokenizer from scratch on the corpus shards.

    python scripts/train_tokenizer.py
    python scripts/train_tokenizer.py --vocab-size 16384 --max-docs 2000000

Byte-level BPE never produces [UNK]: any text (code, emoji, Urdu, Chinese)
is representable. Special tokens get ids 0..4 in the order the model config expects.
"""

import argparse
import itertools
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from frontdoor.config import ModelConfig, load_yaml, resolve
from frontdoor.encoding import SPECIAL_TOKENS


# ---- iter_source() -------------------------------------------------------------------------------
# What it does: Reads one source's shard files and gives back each document's text (cut to max_chars).
# Used by: inside this file: main()
def iter_source(shard_dir: Path, max_chars: int):
    for shard in sorted(shard_dir.glob("shard_*.jsonl")):
        with open(shard, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)["text"][:max_chars]


# ---- round_robin() -------------------------------------------------------------------------------
# What it does: Takes documents from each source in turn, so every source is represented even when
#   --max-docs stops early.
# Used by: inside this file: main()
def round_robin(iterators):
    """Alternate between sources so every source is represented even with --max-docs."""
    active = list(iterators)
    while active:
        still = []
        for it in active:
            try:
                yield next(it)
                still.append(it)
            except StopIteration:
                pass
        active = still


# ---- main() --------------------------------------------------------------------------------------
# What it does: Trains the 16,384-piece byte-level BPE tokenizer on up to --max-docs documents, checks
#   the special tokens got ids 0-4, and saves artifacts/tokenizer/tokenizer.json. Do not re-run
#   casually: a new tokenizer makes every trained model unusable.
# Used by: runs when you start `python scripts\train_tokenizer.py`
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus-config", default="configs/corpus.yaml")
    ap.add_argument("--model-config", default="configs/model.yaml")
    ap.add_argument("--vocab-size", type=int, default=None, help="default: vocab_size from the model config")
    ap.add_argument("--max-docs", type=int, default=2_000_000)
    ap.add_argument("--max-doc-chars", type=int, default=4000)
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--out", default="artifacts/tokenizer/tokenizer.json")
    args = ap.parse_args()

    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    mcfg = ModelConfig.from_yaml(resolve(args.model_config))
    vocab_size = args.vocab_size or mcfg.vocab_size
    if vocab_size > mcfg.vocab_size:
        raise SystemExit(f"--vocab-size {vocab_size} is larger than the model's vocab_size {mcfg.vocab_size}")

    ccfg = load_yaml(resolve(args.corpus_config))
    root = resolve(ccfg["output_dir"])
    dirs = [root / s["name"] for s in ccfg["sources"] if (root / s["name"]).is_dir()]
    if not dirs:
        raise SystemExit(f"no corpus found under {root}; run scripts/build_corpus.py first")
    print("sources:", ", ".join(d.name for d in dirs))
    texts = itertools.islice(round_robin([iter_source(d, args.max_doc_chars) for d in dirs]), args.max_docs)

    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(texts, trainer=trainer)

    got = [tok.token_to_id(t) for t in SPECIAL_TOKENS]
    if got != mcfg.special_ids:
        raise SystemExit(f"special token ids {got} != model config {mcfg.special_ids}")
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    print(f"saved {out} (vocab {tok.get_vocab_size():,})")
    sample = "def add(a, b):\n    return a + b  # What's the weather in Lahore today?"
    enc = tok.encode(sample, add_special_tokens=False)
    print(f"example: {len(sample)} chars -> {len(enc.ids)} tokens")
    print(enc.tokens[:24])


if __name__ == "__main__":
    main()
