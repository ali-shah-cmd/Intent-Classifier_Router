"""Outcome labels: is the LOCAL model's answer good enough for this prompt?

For each prompt: the local model answers, the cloud model answers, and a
judge model compares them. The result is stored as the `local_ok` label
(a probability). This teaches the router YOUR local model's real weak spots,
which category labels cannot capture (the idea behind RouteLLM).

    python scripts/outcome_label.py --in data/prompts/wildchat.jsonl --limit 20000 \
        --local-url http://localhost:1234/v1 --local-model qwen2.5-1.5b-instruct \
        --cloud-url https://api.openai.com/v1 --cloud-model gpt-4o --cloud-key-env OPENAI_API_KEY \
        --judge-url https://api.openai.com/v1 --judge-model gpt-4o --judge-key-env OPENAI_API_KEY

Restartable: ids already in the output file are skipped.
Output: data/labeled/outcome_<input-name>.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import _bootstrap  # noqa: F401

from frontdoor.config import resolve
from frontdoor.data import read_jsonl
from frontdoor.llm_client import ChatClient, coerce_probability, extract_json_object

JUDGE_SYSTEM = (
    "You compare two answers to the same user prompt. Answer A comes from a small local model, "
    "answer B from a strong reference model. Decide whether a typical user would be just as "
    "satisfied with A as with B: A must be correct, complete enough and follow the instructions. "
    "Small differences in style or length do not matter. If B refuses and A does not, judge A on "
    "correctness alone.\n"
    'Reply with only one JSON object: {"local_ok": <probability 0.0-1.0 that A is as good as B>}'
)


# ---- clip() --------------------------------------------------------------------------------------
# What it does: Cuts a long text to n characters and marks it as truncated.
# Used by: inside this file: judge_message(), main()
def clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n] + "\n[...truncated...]"


# ---- judge_message() -----------------------------------------------------------------------------
# What it does: Builds the message for the judge: the prompt, answer A (local) and answer B (cloud).
# Used by: inside this file: main(); tests: test_llm_and_labeling.py
def judge_message(prompt: str, a: str, b: str, max_chars: int) -> str:
    return (f"User prompt:\n<<<\n{clip(prompt, max_chars)}\n>>>\n\n"
            f"Answer A (local):\n<<<\n{clip(a, max_chars)}\n>>>\n\n"
            f"Answer B (reference):\n<<<\n{clip(b, max_chars)}\n>>>")


# ---- parse_judge() -------------------------------------------------------------------------------
# What it does: Reads the judge's JSON reply and returns local_ok as a probability (None if unusable).
# Used by: inside this file: main(); tests: test_llm_and_labeling.py
def parse_judge(reply: str) -> float | None:
    obj = extract_json_object(reply)
    if obj is None:
        return None
    return coerce_probability(obj.get("local_ok"))


# ---- make_client() -------------------------------------------------------------------------------
# What it does: Creates a ChatClient for one model (local, cloud or judge), reading its API key from
#   the named environment variable; stops if that variable is not set.
# Used by: inside this file: main()
def make_client(url: str, model: str, key_env: str | None, max_tokens: int) -> ChatClient:
    key = os.environ.get(key_env) if key_env else None
    if key_env and not key:
        raise SystemExit(f"environment variable {key_env} is not set")
    return ChatClient(url, model, api_key=key, temperature=0.0, max_tokens=max_tokens)


# ---- main() --------------------------------------------------------------------------------------
# What it does: For each prompt: the local model answers, the cloud model answers, the judge compares
#   them; saves local_ok per prompt. Skips prompts already done, so it can be stopped and restarted.
#   Not run yet (needs a cloud model).
# Used by: runs when you start `python scripts\outcome_label.py`
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out")
    ap.add_argument("--local-url", required=True)
    ap.add_argument("--local-model", required=True)
    ap.add_argument("--local-key-env")
    ap.add_argument("--cloud-url", required=True)
    ap.add_argument("--cloud-model", required=True)
    ap.add_argument("--cloud-key-env")
    ap.add_argument("--judge-url", required=True)
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--judge-key-env")
    ap.add_argument("--answer-max-tokens", type=int, default=1024)
    ap.add_argument("--max-chars", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    inp = resolve(args.inp)
    out = resolve(args.out) if args.out else resolve("data/labeled") / f"outcome_{inp.stem}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [r for r in read_jsonl(inp) if r["id"] not in done]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(done):,} already done, {len(todo):,} to go")
    if not todo:
        return

    local = make_client(args.local_url, args.local_model, args.local_key_env, args.answer_max_tokens)
    cloud = make_client(args.cloud_url, args.cloud_model, args.cloud_key_env, args.answer_max_tokens)
    judge = make_client(args.judge_url, args.judge_model, args.judge_key_env, 100)

    # Helper inside main(): handles one prompt (local answer, cloud answer, judge verdict); several run
    # in parallel (--workers).
    def work(row):
        msgs = [{"role": "user", "content": clip(row["text"], args.max_chars)}]
        a = local.chat(msgs)
        b = cloud.chat(msgs)
        reply = judge.chat([{"role": "system", "content": JUDGE_SYSTEM},
                            {"role": "user", "content": judge_message(row["text"], a, b, args.max_chars)}])
        return row, parse_judge(reply), reply

    lock = threading.Lock()
    ok = bad = 0
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(work, r) for r in todo]):
            try:
                row, p, reply = fut.result()
            except Exception as e:
                bad += 1
                print(f"  error: {e}")
                continue
            if p is None:
                bad += 1
                if bad <= 5:
                    print(f"  could not parse judge reply: {reply[:160]!r}")
                continue
            rec = {"id": row["id"], "text": row["text"], "source": f"outcome:{row.get('source', '')}",
                   "labels": {"local_ok": round(p, 4)},
                   "local_model": args.local_model, "cloud_model": args.cloud_model}
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            ok += 1
            if ok % 200 == 0:
                print(f"  {ok:,} done, {bad:,} failed", flush=True)
    print(f"done: {ok:,} labeled, {bad:,} failed -> {out}")


if __name__ == "__main__":
    main()
