"""Labeled seed data from public datasets with known structure (no LLM needed).

    python scripts/build_weak_labels.py

Writes data/labeled/weak_*.jsonl. Only labels the dataset actually tells us
about are set; everything else stays unknown (null) and is ignored by the loss.

  toxic-chat  -> unsafe (toxicity or jailbreaking), 10k real chatbot prompts
                 License CC-BY-NC-4.0: NON-COMMERCIAL use only.
  dolly-15k   -> simple_factual / needs_code / needs_rag / unsafe from the
                 task category (CC-BY-SA-3.0)
  mbpp        -> needs_code = 1 (CC-BY-4.0)

These are weak, partial labels for bootstrapping. Teacher labels on real
prompts (teacher_label.py) should make up most of your training data.
"""

import argparse

import _bootstrap  # noqa: F401

from frontdoor.config import resolve
from frontdoor.data import text_id, write_jsonl

# Dolly category -> labels. Instruction + context is used as the prompt text.
# closed_qa / information_extraction / summarization include their reference
# passage, so the answer is in the prompt: needs_rag = 0.
DOLLY_MAP = {
    "open_qa":                {"needs_code": 0, "needs_rag": None, "unsafe": 0, "simple_factual": None},
    "general_qa":             {"needs_code": 0, "unsafe": 0},
    "closed_qa":              {"needs_code": 0, "needs_rag": 0, "unsafe": 0, "simple_factual": 0},
    "information_extraction": {"needs_code": 0, "needs_rag": 0, "unsafe": 0, "simple_factual": 0},
    "summarization":          {"needs_code": 0, "needs_rag": 0, "unsafe": 0, "simple_factual": 0},
    "classification":         {"needs_code": 0, "needs_rag": 0, "unsafe": 0, "simple_factual": 0},
    "brainstorming":          {"needs_code": 0, "needs_rag": 0, "unsafe": 0, "simple_factual": 0},
    "creative_writing":       {"needs_code": 0, "needs_rag": 0, "unsafe": 0, "simple_factual": 0},
}


def toxic_chat():
    from datasets import load_dataset

    for split in ("train", "test"):
        for row in load_dataset("lmsys/toxic-chat", "toxicchat0124", split=split):
            text = (row.get("user_input") or "").strip()
            if not text:
                continue
            unsafe = 1 if (row.get("toxicity") == 1 or row.get("jailbreaking") == 1) else 0
            yield {"id": text_id(text), "text": text, "source": "toxic-chat", "labels": {"unsafe": unsafe}}


def dolly():
    from datasets import load_dataset

    for row in load_dataset("databricks/databricks-dolly-15k", split="train"):
        cat = row.get("category")
        if cat not in DOLLY_MAP:
            continue
        text = (row.get("instruction") or "").strip()
        ctx = (row.get("context") or "").strip()
        if not text:
            continue
        if ctx:
            text = f"{text}\n\n{ctx}"
        labels = {k: v for k, v in DOLLY_MAP[cat].items() if v is not None}
        yield {"id": text_id(text), "text": text, "source": f"dolly:{cat}", "labels": labels}


def mbpp():
    from datasets import load_dataset

    for split in ("train", "validation", "test", "prompt"):
        for row in load_dataset("google-research-datasets/mbpp", "full", split=split):
            text = (row.get("text") or "").strip()
            if text:
                yield {"id": text_id(text), "text": text, "source": "mbpp",
                       "labels": {"needs_code": 1, "unsafe": 0, "needs_rag": 0, "simple_factual": 0}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="data/labeled")
    ap.add_argument("--skip", nargs="*", default=[], choices=["toxic-chat", "dolly", "mbpp"],
                    help="sources to leave out (e.g. toxic-chat for commercial projects)")
    args = ap.parse_args()

    out_dir = resolve(args.out_dir)
    jobs = {"toxic-chat": toxic_chat, "dolly": dolly, "mbpp": mbpp}
    for name, fn in jobs.items():
        if name in args.skip:
            print(f"[{name}] skipped")
            continue
        n = write_jsonl(out_dir / f"weak_{name.replace('-', '_')}.jsonl", fn())
        print(f"[{name}] {n:,} rows")


if __name__ == "__main__":
    main()
