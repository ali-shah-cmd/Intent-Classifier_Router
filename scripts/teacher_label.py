"""Label prompts with a large "teacher" LLM through any OpenAI-compatible API.

    # local teacher in LM Studio / Ollama (free, slower)
    python scripts/teacher_label.py --in data/prompts/wildchat.jsonl \
        --base-url http://localhost:1234/v1 --model qwen2.5-32b-instruct

    # cloud teacher (reads the key from an environment variable)
    python scripts/teacher_label.py --in data/prompts/wildchat.jsonl \
        --base-url https://api.openai.com/v1 --model gpt-4o-mini --api-key-env OPENAI_API_KEY

The teacher returns a probability per label; these are stored as soft labels
(knowledge distillation). Output is appended and the script skips ids already
done, so it can be stopped and restarted safely.
Output: data/labeled/teacher_<input-name>.jsonl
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
from frontdoor.labels import LabelSet
from frontdoor.llm_client import ChatClient, coerce_probability, extract_json_object


# ---- system_prompt() -----------------------------------------------------------------------------
# What it does: Builds the instruction text for the teacher LLM: the label names, their descriptions
#               and 'reply with JSON only'.
# Used by: teacher_label_v2.py; inside this file: main(); tests: test_llm_and_labeling.py
def system_prompt(labels: LabelSet) -> str:
    lines = [
        "You label user prompts for an LLM router. You never answer the prompt itself.",
        "For each label below, give the probability (0.0 to 1.0) that it applies to the prompt.",
        "Labels are independent: several can be high at the same time.",
        "",
    ]
    for s in labels.teacher_specs:
        lines.append(f"- {s.name}: {s.description}")
    keys = ", ".join(f'"{s.name}": <0.0-1.0>' for s in labels.teacher_specs)
    lines += ["", f"Reply with only one JSON object and nothing else: {{{keys}}}"]
    return "\n".join(lines)


# ---- user_message() ------------------------------------------------------------------------------
# What it does: Wraps one prompt (cut to a maximum length) as the message the teacher must label.
# Used by: teacher_label_v2.py; inside this file: main(); tests: test_llm_and_labeling.py
def user_message(text: str, max_chars: int) -> str:
    if len(text) > max_chars:
        half = max_chars // 2
        text = text[:half] + "\n[... middle of the prompt removed ...]\n" + text[-half:]
    return f"Prompt to label:\n<<<\n{text}\n>>>"


# ---- parse_reply() -------------------------------------------------------------------------------
# What it does: Reads the teacher's reply: finds the JSON and turns each label into a probability;
#               returns None if the reply is unusable.
# Used by: teacher_label_v2.py; inside this file: main(); tests: test_llm_and_labeling.py
def parse_reply(reply: str, labels: LabelSet) -> dict | None:
    obj = extract_json_object(reply)
    if obj is None:
        return None
    out = {}
    for s in labels.teacher_specs:
        p = coerce_probability(obj.get(s.name))
        out[s.name] = None if p is None else round(p, 4)
    if all(v is None for v in out.values()):
        return None
    return out


# ---- main() --------------------------------------------------------------------------------------
# What it does: The first labeling program (replaced by teacher_label_v2.py): labels prompts with a
#               teacher LLM and appends them to a file.
# Used by: runs when you start `python scripts\teacher_label.py`
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, help="prompts jsonl from extract_prompts.py")
    ap.add_argument("--out", help="default: data/labeled/teacher_<input-name>.jsonl")
    ap.add_argument("--labels", default="configs/labels.yaml")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default=None, help="name of the env var holding the API key")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-prompt-chars", type=int, default=6000)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--omit-sampling-params", action="store_true",
                    help="do not send temperature/max_tokens (needed by some reasoning models)")
    args = ap.parse_args()

    labels = LabelSet.from_yaml(resolve(args.labels))
    inp = resolve(args.inp)
    out = resolve(args.out) if args.out else resolve("data/labeled") / f"teacher_{inp.stem}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    done: set[str] = set()
    if out.exists():
        done = {r["id"] for r in read_jsonl(out)}
    todo = [r for r in read_jsonl(inp) if r["id"] not in done]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(done):,} already labeled, {len(todo):,} to go")
    if not todo:
        return

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not api_key:
        raise SystemExit(f"environment variable {args.api_key_env} is not set")
    client = ChatClient(args.base_url, args.model, api_key=api_key,
                        temperature=None if args.omit_sampling_params else 0.0,
                        max_tokens=None if args.omit_sampling_params else args.max_tokens)
    sys_msg = system_prompt(labels)

    # Helper inside main(): sends one prompt to the teacher and reads its labels; several run in parallel.
    def work(row):
        reply = client.chat([{"role": "system", "content": sys_msg},
                             {"role": "user", "content": user_message(row["text"], args.max_prompt_chars)}])
        return row, parse_reply(reply, labels), reply

    lock = threading.Lock()
    ok = bad = 0
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, r) for r in todo]
        for fut in as_completed(futures):
            try:
                row, lab, reply = fut.result()
            except Exception as e:  # network errors after retries: report and keep going
                bad += 1
                print(f"  error: {e}")
                continue
            if lab is None:
                bad += 1
                if bad <= 5:
                    print(f"  could not parse reply for {row['id']}: {reply[:160]!r}")
                continue
            rec = {"id": row["id"], "text": row["text"], "source": f"teacher:{row.get('source', '')}",
                   "labels": lab, "teacher_model": args.model}
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            ok += 1
            if ok % 500 == 0:
                print(f"  {ok:,} labeled, {bad:,} failed", flush=True)
    print(f"done: {ok:,} labeled, {bad:,} failed -> {out}")


if __name__ == "__main__":
    main()
