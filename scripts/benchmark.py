"""Measure end-to-end routing latency (tokenize + model + policy) on this machine.

    python scripts/benchmark.py
    python scripts/benchmark.py --threads 1 2 4 --runs 2000 --fp32

Reports p50 / p95 / p99 in milliseconds at batch size 1, which is what a
front-door router sees in production. The target is p99 < 2 ms.
"""

import argparse
import time

import numpy as np

import _bootstrap  # noqa: F401

from frontdoor.config import resolve
from frontdoor.data import read_jsonl
from frontdoor.router import Router, decide

DEFAULT_PROMPTS = [
    "What is the boiling point of water at sea level?",
    "Fix the bug in this code: for i in range(len(xs)): if xs[i] = target: return i",
    "What's the weather in Lahore right now?",
    "Explain step by step how to prove that the square root of 2 is irrational.",
    "Write a haiku about rain on a tin roof.",
    "hello",
    "Review this function and suggest performance improvements:\n" + "def f(x):\n    return x\n" * 40,
]


# ---- pct() ---------------------------------------------------------------------------------------
# What it does: The q-th percentile of a list of timings (e.g. p99).
# Used by: inside this file: main()
def pct(values, q):
    return float(np.percentile(np.asarray(values), q))


# ---- main() --------------------------------------------------------------------------------------
# What it does: Times the deployed router (tokenize + model + decision) many times at 1/2/4 threads
#               and prints p50/p95/p99 in ms.
# Used by: runs when you start `python scripts\benchmark.py`
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router-dir", default="artifacts/router")
    ap.add_argument("--prompts", help="optional jsonl with a 'text' field to benchmark on your own prompts")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--fp32", action="store_true", help="benchmark router.onnx instead of router.int8.onnx")
    args = ap.parse_args()

    prompts = DEFAULT_PROMPTS
    if args.prompts:
        prompts = [r["text"] for r in read_jsonl(resolve(args.prompts))][:500]

    print(f"model: {'fp32' if args.fp32 else 'int8'}, {len(prompts)} distinct prompts, batch size 1")
    for threads in args.threads:
        router = Router.from_dir(resolve(args.router_dir), int8=not args.fp32, threads=threads)
        for i in range(args.warmup):
            router.route(prompts[i % len(prompts)])
        tok_ms, model_ms, total_ms, lengths = [], [], [], []
        for i in range(args.runs):
            text = prompts[i % len(prompts)]
            t0 = time.perf_counter()
            ids = router.encoder.encode(text)
            t1 = time.perf_counter()
            x = np.asarray([ids], dtype=np.int64)
            logits = router.session.run(["logits"], {"input_ids": x, "attention_mask": np.ones_like(x)})[0][0]
            probs = 1.0 / (1.0 + np.exp(-logits / router.temps))
            decide(dict(zip(router.labels, probs.tolist())), router.calib, router.unsafe_action)
            t2 = time.perf_counter()
            tok_ms.append((t1 - t0) * 1e3)
            model_ms.append((t2 - t1) * 1e3)
            total_ms.append((t2 - t0) * 1e3)
            lengths.append(len(ids))
        p99 = pct(total_ms, 99)
        print(f"threads={threads}: total p50 {pct(total_ms, 50):.3f} ms | p95 {pct(total_ms, 95):.3f} | "
              f"p99 {p99:.3f}  (tokenize p50 {pct(tok_ms, 50):.3f}, model p50 {pct(model_ms, 50):.3f}; "
              f"avg {np.mean(lengths):.0f} tokens)  {'OK' if p99 < 2.0 else 'over 2 ms'}")


if __name__ == "__main__":
    main()
