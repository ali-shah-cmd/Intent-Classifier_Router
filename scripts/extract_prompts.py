"""Collect unlabeled user prompts to be labeled by teacher_label.py / outcome_label.py.

    python scripts/extract_prompts.py wildchat --limit 200000
    python scripts/extract_prompts.py file --path my_traffic.jsonl --name mytraffic
    python scripts/extract_prompts.py file --path prompts.txt --name handwritten

`file` accepts .jsonl (a "text" or "prompt" field per line) or .txt (one prompt per line).
Your own real traffic is the most valuable data you can add.
Output: data/prompts/<name>.jsonl with {"id", "text", "source"} rows, de-duplicated.
"""

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from frontdoor.config import resolve
from frontdoor.data import text_id, write_jsonl


# ---- from_wildchat() -----------------------------------------------------------------------------
# What it does: Streams WildChat-1M and yields each conversation's first user message (English,
#               within the length limits).
# Used by: inside this file: main()
def from_wildchat(limit: int, language: str, min_chars: int, max_chars: int):
    from datasets import load_dataset

    ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)
    n = 0
    for row in ds:
        if language != "any" and row.get("language") != language:
            continue
        turns = row.get("conversation") or []
        first = next((t for t in turns if isinstance(t, dict) and t.get("role") == "user"), None)
        text = (first or {}).get("content") or ""
        text = text.strip()
        if not min_chars <= len(text) <= max_chars:
            continue
        yield text
        n += 1
        if n >= limit:
            break


# ---- from_file() ---------------------------------------------------------------------------------
# What it does: Yields prompts from your own .jsonl ('text' or 'prompt' field) or .txt (one per
#               line) file.
# Used by: inside this file: main()
def from_file(path: Path):
    if path.suffix.lower() == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                text = row.get("text") or row.get("prompt") or ""
                if text.strip():
                    yield text.strip()
    else:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield line.strip()


# ---- main() --------------------------------------------------------------------------------------
# What it does: Collects prompts from WildChat or a file, removes duplicates and writes
#               data/prompts/<name>.jsonl.
# Used by: runs when you start `python scripts\extract_prompts.py`
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["wildchat", "file"])
    ap.add_argument("--path", help="input file for source=file")
    ap.add_argument("--name", help="output name (default: the source name)")
    ap.add_argument("--limit", type=int, default=200_000)
    ap.add_argument("--language", default="English", help='WildChat language filter, or "any"')
    ap.add_argument("--min-chars", type=int, default=3)
    ap.add_argument("--max-chars", type=int, default=8000)
    ap.add_argument("--out-dir", default="data/prompts")
    args = ap.parse_args()

    if args.source == "wildchat":
        texts = from_wildchat(args.limit, args.language, args.min_chars, args.max_chars)
        name = args.name or "wildchat"
    else:
        if not args.path:
            raise SystemExit("--path is required for source=file")
        texts = from_file(resolve(args.path))
        name = args.name or Path(args.path).stem

    seen: set[str] = set()

    # Helper inside main(): gives back each new prompt as a row {id, text, source}, skipping duplicates
    # and stopping at --limit.
    def rows():
        for t in texts:
            i = text_id(t)
            if i in seen:
                continue
            seen.add(i)
            if len(seen) > args.limit:
                break
            yield {"id": i, "text": t, "source": name}

    out = resolve(args.out_dir) / f"{name}.jsonl"
    n = write_jsonl(out, rows())
    print(f"wrote {n:,} unique prompts to {out}")


if __name__ == "__main__":
    main()
