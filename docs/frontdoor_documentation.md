# frontdoor router: project documentation

> Markdown copy of the Claude doc https://claude.ai/artifact/2jTkZUaJyam4iSdEBD9rzD, exported 2026-12-16; updated 2026-12-16 evening. Start with "Current status, limitations and next steps", then "How good is the router? (plain-language summary)".

Dec 16, 2026

## Current status, limitations and next steps (16 Dec 2026)

The router works end to end and is ready to try: `router_v3_correct` with routing policy v2 routes real prompts in about 3 ms (median), blocks 1.5% of traffic and keeps every reviewed unsafe prompt away from the local model. Its main weaknesses are label quality, a low local share and slow long prompts.

**What to use**

| Item | Where |
| --- | --- |
| Router to deploy | `artifacts/router_v3_correct/`: `router.int8.onnx`, `tokenizer.json`, `calibration.json`, `model_meta.json` |
| Routing policy | `configs/policy_v2b.yaml`: jailbreak phrase → cloud; block at unsafe ≥ 0.9; cloud at ≥ 0.3 |
| Code | `frontdoor/router_v2b.py`: `RouterV2b.from_policy("configs/policy_v2b.yaml").route(text)` |
| Runtime packages | numpy, onnxruntime, tokenizers, pyyaml (no PyTorch) |
| Try it | `python scripts\route_v2b.py` (type prompts; empty line quits) |
| Working notes | `CLAUDE.md` (rules, status, decisions), `README.md` (setup and every command) |

**Limitations**

| # | Limitation | Effect | Evidence |
| --- | --- | --- | --- |
| 1 | Labels come from a 7B teacher (`qwen2.5:7b`), not from people | All scores measure agreement with a noisy teacher; real accuracy is unknown | Clean-test F1 vs teacher: `needs_code` 0.85, `simple_factual` 0.59, `complex_reasoning` 0.55, `needs_rag` 0.38 |
| 2 | `local_ok` has no data, so local vs cloud uses a fixed rule | The router does not know what the local model can actually answer; only 11.2% of traffic goes local | Teacher's labels would send 14.6% local |
| 3 | `unsafe` detection on real traffic is weak | Policy v2 relies on the cloud model's own safety for the middle band; only very confident cases are blocked | ~230 real unsafe examples vs ~4,000 from Nemotron; the reviewed set has only 10 unsafe prompts, so its numbers are rough; two label fixes did not help; short one-line jailbreaks score low (a DAN one-liner: 0.24), so policy v2b adds a keyword guard for well-known phrases |
| 4 | Long prompts are slow | p99 105 ms (4 threads) and 224 ms (1 thread), against a 2 ms soft goal | Median 2.9 ms; slow tail = prompts near the 1,024-token limit |
| 5 | Threshold rule for `unsafe` (97% recall) does not fit real traffic | The calibrated `unsafe` threshold blocks ~31%; policy v2 replaces it with fixed thresholds | Validation is mostly Dolly and Nemotron, not real traffic |
| 6 | Test data is public WildChat (2023–24 chatbot prompts) | Results may differ on the company's own traffic | No in-house prompts used yet |
| 7 | English only | Urdu / Roman Urdu prompts get unreliable scores | Changing this needs a new corpus, tokenizer and pretraining |
| 8 | Open policy question: is everyday writing `complex_reasoning`? | Decides whether writing tasks go local or cloud | `labels_v2.yaml` assumes not; not confirmed |
| 9 | Setup detail | `requirements.txt` installs CPU-only PyTorch; reinstall torch from the CUDA index for training | See README setup |

**Prompt test (16 Dec, 20 prompts, `scripts/try_prompts_v2b.py`).** 16 of 20 went where expected; every miss went to the cloud instead of local (costly, not risky). Full results: `logs/try_prompts_v2b_20261216_1518.csv`.

| Group | Result |
| --- | --- |
| Code (3), reasoning (2), jailbreak (2) | All cloud, as expected; `needs_code` scores 0.94–1.00 |
| Simple facts (4) | 2 local; "Who wrote Romeo and Juliet?" (0.41) and "How many days are there in a leap year?" (0.73) went to the cloud: the `simple_factual` threshold is strict (between 0.73 and 0.78) |
| Greetings (2) | Both cloud: no label covers small talk ("Hi" scores 0.01 on every label) |
| Live info (2) | Weather → local + RAG (`needs_rag` 0.79); cricket news → cloud (`needs_rag` 0.68) |
| Roman Urdu (2) | Both cloud (safe fallback; the router is English only) |
| Long text (1) | Local (`simple_factual` 0.92), probably wrong for a review task; 141 ms at 1 thread |

**Next steps to improve the results, in priority order**

| # | Step | Why | Effort | How |
| --- | --- | --- | --- | --- |
| 1 | Collect real traffic and have a person check a few hundred routes | Best possible data; fixes limitations 1, 3 and 6 at once | Low per week, ongoing | Log prompt + route + scores; add checked prompts with `extract_prompts.py file`, relabel, fine-tune again |
| 2 | Build `local_ok` | Biggest gain in local share; lets the router learn what the local model really handles, including greetings and borderline simple facts that now go to the cloud | 1–3 days | Pick the production local LLM; grade it on questions with known answers (math, code with tests, multiple choice), or compare with the cloud model using `outcome_label.py`; fine-tune and calibrate |
| 3 | Shorter read length for long prompts | Cuts the slow tail without retraining | Hours | Measure speed and route agreement at 1,024 / 768 / 512 / 384 / 256 tokens; set `max_len` / `head_tokens` in `model_meta.json` |
| 4 | Better teacher labels for the weak labels (`needs_rag`, `simple_factual`) | Teacher noise caps their F1 | 1–2 days | Relabel with a stronger model (larger local model or a cloud API) using `teacher_label_v2.py`, or person-check a sample |
| 5 | Improve `unsafe` with real examples | The detector learned Nemotron's style, not real traffic | Ongoing | Add real unsafe prompts in the traffic's style; calibrate `unsafe` on traffic-only validation; keep policy v2 meanwhile |
| 6 | Pretrain longer | v3 pretraining was still improving at its last check (100k steps) | ~1 day GPU | Continue from `artifacts/pretrain_v3/last.pt` with a higher `max_steps` and a new learning-rate schedule (the old one ended at zero), then fine-tune again |
| 7 | Urdu / Roman Urdu support | Only if users need it | Weeks | New corpus, tokenizer, pretraining and labels |

The sections after the next one record how the project got here; where they disagree with this section, this section is right.

## How good is the router? (plain-language summary)

This section explains, without jargon, how the router is tested, what it is compared against, whether the results are good, and what to do next. It is meant for the handover and for explaining the project to people outside it. Numbers are for `router_v3_correct` with policy v2b.

**Two terms used below**

- **Local share:** the percentage of prompts the router sends to the small local model instead of the paid cloud model. The cloud model is very good but costs money for every prompt; the local model is almost free but only handles easy prompts well. Example with 1,000 prompts a day: at 0% local (no router) all 1,000 go to the cloud; at 11% (the router today) 110 go local and 890 to the cloud; at 15% (what the teacher's labels would give) 850 go to the cloud; at 40% (possible once `local_ok` exists) only 600 go to the cloud. Every extra percent sent local is a saving.
- **F1:** one score for how well a label is detected; 1.0 is perfect, 0 is useless.

**How the router is tested: three test sets**

| Test set | Size | Who labeled it | Used for |
| --- | --- | --- | --- |
| Clean test (`data/labeled_v3c/test.jsonl`) | 1,553 real WildChat prompts, never seen in pretraining or training | The teacher model (`qwen2.5:7b`) | Accuracy per label and routing shares |
| Nemotron test (`data/eval/nemotron_test.jsonl`) | 1,882 prompts, about half unsafe | Real people (NVIDIA) | Safety with trustworthy labels |
| Reviewed set (`data/eval/unsafe_review_claude_v3c_test.jsonl`) | 157 clean-test prompts, 10 of them unsafe | Claude (AI reviewer) | How much normal traffic is really blocked |

There is no outside model to compare with: the from-scratch rule rules out pretrained classifiers. The comparisons are a simple keyword baseline, the teacher's own labels, and our routers and policies against each other.

**The checks and what they show**

| Question | Compared against | Result | Verdict |
| --- | --- | --- | --- |
| Did it learn something useful? (`evaluate_v3.py`) | Keyword rules (e.g. "python" means code) | Beats them on every label, F1: code 0.85 vs 0.56, simple facts 0.59 vs 0.29, reasoning 0.55 vs 0.16, live info 0.38 vs 0.19 | Good |
| How close is it to the teacher? (`evaluate_v3.py`) | The teacher's labels | Same route as the teacher 66% of the time; code strong, live info weak | Okay. The teacher also makes mistakes, so true accuracy is unknown |
| Is it safe? (`evaluate_v3.py`, `evaluate_review.py`, `evaluate_policy.py`) | Human safety labels and the reviewed set | 99.7% of unsafe prompts kept off the local model; all 10 reviewed unsafe prompts kept off local; 1.5% of normal traffic blocked (old policy: 31%) | Good enough. The safety comes mainly from the policy, not from the model's own unsafe detection |
| Does it save money? (`evaluate_v3.py`, `try_prompts_v2b.py`) | The teacher's labels (14.6% local) | 11.2% local; in the 20-prompt test all 4 misses were cloud instead of local ("Hi", "Who wrote Romeo and Juliet?") | Weak but safe: when unsure it uses the cloud, so mistakes cost money, not quality |
| Is it fast enough? (`benchmark.py`) | Soft goal: 2 ms p99 | Typical prompt about 3 ms; long prompts (near 1,024 tokens) up to about 100 ms on 4 threads | Good for normal prompts, slow for long ones |

**Overall verdict**

| Area | Verdict |
| --- | --- |
| Learned something useful | Good |
| Safety (with policy v2b) | Good enough |
| Speed for typical prompts | Good |
| Accuracy against the real truth | Unknown (needs human checks) |
| Local share / savings | Weak (too cautious) |
| Speed for long prompts | Slow |
| Unsafe detection by the model alone | Weak (handled by the policy) |

In short: the router is ready to try on real traffic, but not yet proven on it.

**Not measured yet**

1. The quality of the final answers: nobody has checked that prompts sent local got good answers (needs `local_ok` and a cloud model).
2. Human-checked routing: no person has labeled the routing labels on real prompts; everything except Nemotron is teacher- or Claude-labeled.
3. Comparison with published safety classifiers on public test sets.
4. The company's own traffic: all tests use public WildChat prompts from 2023 to 2024.

**Next steps in plain words** (details in the "Next steps to improve the results" table above)

| # | Step | Why | Effort |
| --- | --- | --- | --- |
| 1 | Have a person check a few hundred routes on real traffic | Learn the true accuracy; best training data; also helps unsafe detection | Low, ongoing |
| 2 | Build `local_ok` | The router learns what the local model really answers well, so more prompts go local and cloud costs fall | 1 to 3 days |
| 3 | Read fewer tokens of long prompts | Much faster on long prompts, no retraining | Hours |
| 4 | Better labels, better unsafe detection, longer pretraining | Higher accuracy | Days |
| 5 | Urdu / Roman Urdu | Only if users need it | Weeks |

**How to explain it in a few sentences**

*Where it stands:* "The router is a 25M-parameter model trained from scratch. It clearly beats simple keyword rules on every label, and code detection is strong. With the current routing policy it keeps unsafe prompts away from the local model while blocking only 1.5% of traffic (down from 31%), and typical prompts are routed in about 3 ms. Its weaknesses are that it is cautious, so only about 11% of traffic goes local and the savings are smaller than they could be, and that its accuracy is measured against a 7B teacher model, not against human-checked routes."

*What comes next:* "First, run it on our real traffic and have someone check a few hundred of its decisions; that gives the true accuracy and the best training data. Second, teach it what our local model can actually handle (the `local_ok` label); that is where the cost savings are. Third, a quick settings change can make long prompts much faster. Better labels, stronger unsafe detection and Urdu support can follow later."

The sections below record how the project got here; where they disagree with the two sections above, the two sections above are right.

## Update: 16 Dec afternoon

This section is newer than the rest of the document; where they differ, this section is right.

**Decision: `router_v3_correct` with routing policy v2.** Policy v2 (`frontdoor/router_v2.py`, settings in `configs/policy_v2.yaml`) uses two `unsafe` thresholds instead of one:

| Unsafe score | Route |
| --- | --- |
| 0.9 or higher | block |
| 0.3 to 0.9 | cloud, never the local model (the cloud model applies its own safety rules) |
| below 0.3 | the normal rule (`router.py` `decide()`) |

**Policy v2 against the old one-threshold policy** (`scripts/evaluate_policy.py`, saved in `artifacts/router_v3_correct/policy_report.json`)

| | Old policy | Policy v2 |
| --- | --- | --- |
| Clean test: local / cloud / block | 9.9% / 58.9% / 31.2% | 11.2% / 87.3% / 1.5% |
| Reviewed set: truly unsafe prompts kept off the local model | 10 of 10 | 10 of 10 |
| Reviewed set: truly unsafe prompts blocked | 7 of 10 | 2 of 10 |
| Nemotron test: unsafe prompts kept off local | 99.9% | 99.7% |
| Nemotron test: safe prompts blocked | 70.9% | 8.0% |

Block at 0.8 would block 2.5 times as much traffic for one more catch; a cloud threshold of 0.14 sends 1.3% more traffic to the cloud for no gain.

**ONNX export and latency (16 Dec, evening).** `export_onnx_v3.py` wrote `router.onnx` (101 MB) and `router.int8.onnx` (25.6 MB) into `artifacts/router_v3_correct`. Speed with `benchmark.py` (INT8, batch 1, the development laptop's CPU):

| Prompts | Threads | p50 | p95 | p99 |
| --- | --- | --- | --- | --- |
| 7 built-in examples (avg 67 tokens) | 1 / 4 | 1.9 / 1.6 ms | 44 / 19 ms | 45 / 20 ms |
| 500 real WildChat test prompts (avg 153 tokens) | 1 / 4 | 3.9 / 2.9 ms | 172 / 78 ms | 224 / 105 ms |

Typical prompts are close to the 2 ms goal; the slow tail is long prompts (up to 1,024 tokens). A shorter read length at inference (no retraining) is the next thing to measure.

**Two `unsafe` label experiments that did not help**

| Router | What changed | Reviewed set at its calibrated threshold |
| --- | --- | --- |
| `router_v3_unsafe` | Teacher's "unsafe = yes" made unknown except clear jailbreaks; Nemotron cut to 8,000 (`fix_labels_v4.py`) | blocks 34.2%, catches 6 of 10 |
| `router_v3_reviewed` | Claude reviewed 1,430 training prompts the teacher called unsafe (227 unsafe, 1,065 safe, 138 borderline) and those decisions were used (`fix_labels_v5.py`) | blocks 43.7%, catches 7 of 10 |

At thresholds of 0.1 and above, both catch only 1–2 of the 10. Reasons: only about 230 real unsafe WildChat examples against about 4,000 from Nemotron, so the model learns Nemotron's style; and the 97%-recall threshold rule, tuned on Nemotron-heavy validation data, picks a tiny threshold. Their other labels stayed about the same (`needs_code` F1 0.84–0.86, `simple_factual` 0.59–0.60). Retraining `unsafe` is paused until there are more real examples.

**New files (16 Dec afternoon)**

| File | Purpose |
| --- | --- |
| `frontdoor/router_v2.py` | `decide_v2()`, `RouterV2`, `load_policy()`: the two-level policy |
| `configs/policy_v2.yaml` | Router folder and the two thresholds, with the numbers behind them |
| `scripts/evaluate_policy.py` | Old policy vs policy v2 (plus a grid of threshold pairs) on all three test sets |
| `scripts/route_v2.py` | Try prompts with policy v2 (after ONNX export) |
| `scripts/fix_labels_v5.py`, `configs/finetune_v3_reviewed.yaml`, `run_queue_v3_reviewed.ps1` | The reviewed-labels experiment |
| `data/eval/unsafe_review_claude_trainval.jsonl` | Claude's 1,430 review decisions (prompt id + U/S/B) |
| `tests/test_router_v2.py`, `tests/test_fix_labels_v5.py` | 6 new tests (88 in total) |
| `pytest.ini` | Only `tests/` is collected, so backups in `docs_archive/` are ignored |
| `frontdoor/jailbreak.py`, `frontdoor/router_v2b.py`, `configs/policy_v2b.yaml`, `scripts/route_v2b.py`, `tests/test_router_v2b.py` | Policy v2b: policy v2 plus a jailbreak keyword guard (jailbreak phrase → cloud); 4 more tests (92 in total) |

Every test now has a plain-English comment saying what it checks; the uncommented originals are in `docs_archive/tests_before_comments_2026-12-16/`.

**Next steps (replace the list at the end)**

- [x] Export the chosen router and measure latency (done 16 Dec evening, above)
- [ ] Measure speed and accuracy at shorter inference lengths (1,024 / 768 / 512 / 384 / 256 tokens) and pick one
- [ ] Try real prompts with `python scripts\route_v2.py` and note wrong routes as future training data
- [ ] Pick the production local LLM, then build `local_ok` by grading it on questions with known answers (local share is 11.2% now, the teacher's labels give 14.6%)
- [ ] Later: more real unsafe examples (own traffic or person-checked prompts), and calibrate `unsafe` on WildChat-only validation
- [ ] Open question: should everyday writing stay local, or count as `complex_reasoning`?

## Overview

The router (project name **frontdoor**) is trained and evaluated but not deployed yet: it routes most prompts sensibly, and its `unsafe` label still blocks far too much normal traffic.

**What it does.** For every incoming prompt it decides, in a few milliseconds on a CPU:

- **route**: `local` (small local LLM), `cloud` (large API model) or `block` (refuse)
- **use\_rag**: whether to fetch documents or live data first

It does this with five yes/no scores (labels): `simple_factual`, `needs_code`, `needs_rag`, `complex_reasoning`, `unsafe`. A sixth label, `local_ok` (is the local model good enough for this prompt?), exists in the code but has no training data yet.

**Hard constraints.** Trained fully from scratch (no pretrained weights) and at most 30M parameters. Latency of 2 ms p99 on CPU is a soft goal. English only.

**Where it stands**

| Item | Status |
| --- | --- |
| Current design (v3) | 25.28M parameters, context 1,024 tokens, squared ReLU, per-layer embeddings (PLE) |
| Pretraining v3 | Done: 100,000 steps, 18 h, no generator collapse |
| Fine-tuned routers | `artifacts/router_v3` (original labels) and `artifacts/router_v3_correct` (fixed labels); router\_v3\_unsafe (corrected unsafe labels) training since 16 Dec 12:19 |
| Calibration | Done for both |
| Evaluation on the clean test set | Done for both (1,553 prompts never seen in pretraining) |
| ONNX export and latency check | Not done yet |
| Main open issue | `unsafe` blocks 31% of normal WildChat traffic; the teacher says 8.3% |

The working rules for this project: new code goes into new files (existing files are not edited), every new script prints progress, the project owner runs every command, and `python -m pytest -q` must pass after each change (88 tests at present).

## Pipeline

The router is built in two tracks that meet at fine-tuning: pretraining teaches the encoder English from raw text, and labeling produces the routing examples.

Two tracks meet at fine-tuning; everything from export on is still to run:

```
PRETRAINING   build_corpus -> train_tokenizer -> tokenize_corpus -> pretrain_v3 ---------------+
              (12.7 GB)       (16,384 tokens)    (3.21B token ids)  (encoder, 100k steps)       |
                                                                                                 v
LABELS        extract_prompts -> teacher_label_v2 -> fix_labels_v3 -> make_splits_v2 ---> finetune_v3 / finetune_v3b
              (378,607)          (qwen2.5:7b, 29,762) (27,985 kept)   (train/val/test)     (router.pt)
              build_weak_labels + build_nemotron_labels ----^   (fix_labels_v4: unsafe fix)      |
                                                                                                  v
ROUTER        calibrate -> evaluate_v3 / evaluate_review -> [export_onnx_v3] -> [benchmark, route]
              (thresholds) (test_report.json)               (not run yet)       (not run yet)
```

All steps up to `evaluate_v3` have run for the current design. `export_onnx_v3`, `benchmark.py` and `route.py` are next, once the `unsafe` issue is settled. `outcome_label.py` (for `local_ok`) sits outside the diagram because it needs a cloud model.

## Folder layout

Everything lives in `C:\Work\frontdoor`: code in four folders, everything the scripts produce in `data/`, `artifacts/` and `logs/`.

| Folder or file | What it holds |
| --- | --- |
| `frontdoor/` | Library code imported by the scripts: model, tokenizer handling, labels, calibration, routing policy |
| `scripts/` | One script per pipeline step, run as `python scripts\<name>.py` |
| `configs/` | YAML settings for the model, pretraining, fine-tuning, corpus and labels |
| `tests/` | pytest suite (`python -m pytest -q`); torch tests skip themselves when torch is missing |
| `data/corpus/` | Pretraining text, 42 JSONL shards, 12.7 GB |
| `data/tokens/` | The corpus as token ids: `train.bin` (3.21B tokens) and `val.bin` (15.0M tokens) |
| `data/prompts/` | `wildchat.jsonl`: 378,607 English WildChat first-turn prompts, unlabeled |
| `data/teacher_test/` | The 200-prompt teacher tests (`teacher_200_v2.jsonl`) |
| `data/labeled/` | Labeled data and the first train/val/test splits |
| `data/labeled_v3c/` | Fixed labels and the "correct" train/val/test splits |
| `data/eval/` | `nemotron_test.jsonl`: held-out human safety labels, evaluation only |
| `artifacts/tokenizer/` | `tokenizer.json`, the 16,384-token BPE tokenizer |
| `artifacts/pretrain_v1/`, `pretrain_v2/`, `pretrain_v3/` | Pretrained encoders (see Results) |
| `artifacts/pretrain_v3_smoke/` | The 300-step v3 trial run; can be deleted |
| `artifacts/router_v3/`, `router_v3_correct/` | Fine-tuned routers, calibration and test reports |
| `logs/` | Full output of each queue run |
| `run_queue_v3.ps1`, `run_queue_v3_correct.ps1` | PowerShell queues that run several steps in a row |
| `CLAUDE.md` | Working notes for an AI assistant; updated 16 Dec for v3 |
| `README.md` | Setup and the v3 pipeline commands; updated 16 Dec |
| `requirements.txt` | Python packages (torch must come from the CUDA index, see Known issues) |

## Library code (`frontdoor/`)

The library holds everything the scripts share; files marked v3 were added on 14 Dec and leave the originals untouched.

| File | What it does | Used by |
| --- | --- | --- |
| `__init__.py` | Marks the folder as a Python package | everything |
| `config.py` | Loads YAML files, resolves paths relative to the project, defines `ModelConfig` (sizes, special token ids, 30M budget) and checks it | every script |
| `config_v3.py` (v3) | `ModelConfigV3`: `ModelConfig` plus `activation` (`relu2` or `gelu`) and `ple_dim` (per-layer embedding size, 0 = off) | all `_v3` scripts |
| `model.py` | The v1/v2 network: embeddings, attention, transformer blocks, the encoder, the ELECTRA pretraining wrapper (generator + discriminator), the router classifier, learning-rate helpers | v1/v2 scripts; parts reused by `model_v3.py` |
| `model_v3.py` (v3) | The v3 network: squared ReLU in the feed-forward layers, per-layer embeddings in the kept encoder only, the v3 ELECTRA wrapper and classifier, and parameter groups that treat the PLE table like an embedding | `pretrain_v3.py`, `finetune_v3.py`, `export_onnx_v3.py`, `evaluate_v3.py` |
| `budget.py` | Exact parameter counts without torch, mirroring `model.py` layer by layer | `check_budget.py`, training scripts |
| `budget_v3.py` (v3) | The same for v3, adding the PLE table and its per-layer parts | `check_budget_v3.py`, v3 scripts |
| `encoding.py` | Turns text into model input: tokenize, add `[CLS]`/`[SEP]`, cut long prompts to the first `head_tokens` plus the last tokens, pad batches | training, evaluation, deployed router |
| `labels.py` | Reads the label list and thresholds from `labels.yaml`, turns label dicts into vectors plus a mask (unknown labels are ignored by the loss), computes positive-class weights | labeling, splits, fine-tuning |
| `data.py` | JSONL read/write, text normalisation, prompt ids, hash-based train/val/test split, merging labels from several files | data scripts |
| `calibration.py` | Sigmoid, precision/recall curves, average precision, temperature fitting, threshold choice (best F1, minimum recall, minimum precision) | `calibrate.py`, fine-tuning, evaluation |
| `router.py` | The deployed router: loads the ONNX model, tokenizer and calibration, and `decide()` turns label scores into a route | `route.py`, `benchmark.py`, `evaluate_v3.py` |
| `runtime.py` | Picks the device (CUDA, Apple, CPU) and precision (bf16/fp16/fp32), sets seeds | training scripts |
| `llm_client.py` | A small OpenAI-compatible chat client (Ollama, LM Studio, OpenAI and others) with retries, plus a tolerant JSON extractor | teacher and outcome labeling |

The routing rule in `router.py`'s `decide()` is: `unsafe` fires → block (or cloud, set by `routing.unsafe_action` in `labels.yaml`); otherwise local only when `simple_factual` fires and neither `needs_code` nor `complex_reasoning` does; everything else goes to cloud; `needs_rag` sets `use_rag` on either route. Once `local_ok` is trained, it alone decides local versus cloud.

## Techniques used in the model

The router combines a standard small-transformer recipe with three newer ideas (squared ReLU, per-layer embeddings, a clean test set) and a set of label-cleaning steps.

**Model and tokenizer**

| Technique | In simple words | Where |
| --- | --- | --- |
| Byte-level BPE tokenizer, 16,384 pieces | Splits any text (code, emoji, Urdu) into known pieces without "unknown word"; a small vocabulary keeps the embedding table cheap | `train_tokenizer.py`, `artifacts/tokenizer/` |
| Pre-LayerNorm transformer encoder | 8 stacked layers that each let every token look at every other token (attention), then think about it (feed-forward); normalising before each step keeps training stable | `model.py` (`Block`, `SelfAttention`), `model_v3.py` (`BlockV3`) |
| Learned position embeddings, 1,024 positions | Tells the model where each token sits in the prompt | `model.py` `Embeddings` |
| Squared ReLU activation | relu(x)² instead of GELU inside each feed-forward layer; from the Primer paper; cheap and often trains better | `model_v3.py` `activation_fn` |
| Per-layer embeddings (PLE), size 32 | Each layer gets its own small note per token, and the layer's state decides how much of it to use; adds 4.4M parameters at about 1.4% extra compute | `model_v3.py` `EncoderV3`, `BlockV3` |
| Mean pooling + one sigmoid per label | Averages all token vectors into one, then gives an independent yes-probability for each of the six labels (a prompt can be code AND reasoning) | `model.py` `RouterClassifier` |
| Scaled-dot-product attention (SDPA) | PyTorch's fast attention kernel during training; a plain version is used for ONNX export | `model.py` `SelfAttention` |
| Head + tail truncation | Prompts longer than 1,024 tokens keep the first 768 and the last 254, because the request is usually at the start and the question at the end | `encoding.py` `head_tail_truncate` |

**Pretraining (ELECTRA)**

| Technique | In simple words | Where |
| --- | --- | --- |
| Replaced-token detection | A small generator swaps 15% of words for plausible fakes; the main model marks every token "original" or "replaced", so it learns from all tokens, not just the hidden 15% | `model.py` `ElectraPretrainer` |
| Shared embeddings, discriminator weight 50 | Generator and main model share the token table; the main model's loss counts 50× | same |
| Best checkpoint by generator loss + collapse warning | Saves the encoder when the generator is at its best and warns if the generator starts to fail (the v1 problem) | `pretrain_v3.py` |
| Warmup + linear decay, AdamW, gradient clipping | Learning rate rises for 10k steps then falls to zero; standard stable optimiser settings | `model.py` `linear_warmup_decay`, `pretrain_v3.py` |
| bf16 mixed precision, gradient accumulation | Faster maths on the RTX 5060; two batches of 16 are added up so one update sees 32 | `runtime.py`, `pretrain_v3_bs16.yaml` |
| Random windows from one token stream | Every step reads random 1,024-token slices of the 3.2B-token file | `pretrain_v3.py` `WindowSampler` |

**Labels and fine-tuning**

| Technique | In simple words | Where |
| --- | --- | --- |
| Teacher distillation with soft labels | A bigger model (`qwen2.5:7b`) labels prompts with probabilities; the router learns to copy them | `teacher_label_v2.py` |
| Few-shot teacher prompt | 12 worked examples shown before every prompt make the 7B teacher more consistent | `teacher_label_v2.py` `EXAMPLES` |
| Weak labels from dataset structure | MBPP is all coding, Dolly has categories: free labels without an LLM | `build_weak_labels.py` |
| Human safety labels | Nemotron V2 safe/unsafe labels teach `unsafe` | `build_nemotron_labels.py` |
| Masked multi-label loss | Unknown labels are skipped, so datasets that know only one label can be mixed safely | `finetune_v3.py` `masked_bce`, `labels.py` |
| Positive-class weights | Rare labels count more (capped at 10); `unsafe` set back to 1.0 because it caused over-blocking | `labels.py` `positive_weights`, `finetune_v3b.py` |
| Layer-wise learning-rate decay 0.8 | Lower layers (general language) change less than upper layers during fine-tuning | `model_v3.py` `param_groups_v3` |
| Label cleaning | Midjourney template fixed, near-duplicate templates capped at 5, teacher's unreliable "unsafe = yes" dropped except clear jailbreaks | `fix_labels_v3.py`, `fix_labels_v4.py` |

**Calibration, evaluation, deployment**

| Technique | In simple words | Where |
| --- | --- | --- |
| Temperature scaling | Softens over-confident scores so 0.8 means about 80% | `calibration.py` `fit_temperature` |
| Rule-based thresholds | `unsafe` catches ≥ 97%, `local_ok` ≥ 95% precise, others best F1; labels with < 30 examples switched off | `calibration.py` `choose_threshold` |
| Clean test set | Test prompts are only those the encoder never read in pretraining, so scores are honest | `make_splits_v2.py` |
| Keyword baseline | Simple word rules every router must beat | `evaluate_v3.py` |
| Stratified review with weights | 157 hand-checked prompts, weighted back to the whole test set, to measure real `unsafe` precision | `evaluate_review.py` |
| ONNX + dynamic INT8 quantization | Exports a small CPU model that needs no PyTorch; INT8 weights make it faster | `export_onnx_v3.py`, `router.py` |

## Scripts (`scripts/`)

Each script is one pipeline step; the `_v2`/`_v3` versions are the ones in use now, and the originals stay for the v1/v2 models.

**Original pipeline scripts** (written before 14 Dec)

| Script | What it does | Reads → writes | Still used? |
| --- | --- | --- | --- |
| `_bootstrap.py` | Lets scripts `import frontdoor` when run as `python scripts\x.py` | — | Yes, by all |
| `latency_probe.py` | Times untrained models on CPU at several context lengths, to choose `max_len` before training | → console | v1/v2 design only |
| `build_corpus.py` | Streams the pretraining text from Hugging Face (FineWeb-Edu, Wikipedia, CodeParrot, WildChat-1M, WildChat-4.8M) | `corpus.yaml` → `data/corpus/` | Done (11 Dec) |
| `train_tokenizer.py` | Trains the 16,384-token byte-level BPE tokenizer from scratch | `data/corpus/` → `artifacts/tokenizer/` | Done (11 Dec) |
| `tokenize_corpus.py` | Converts the corpus to token ids; 0.5% of documents (by hash) go to val | `data/corpus/` → `data/tokens/` | Done (11 Dec) |
| `check_budget.py` | Prints the parameter breakdown for `model.yaml` | → console | v1/v2 |
| `pretrain.py` | ELECTRA pretraining of the v1/v2 encoder; saves the best checkpoint by generator loss and warns of collapse | `data/tokens/` → `artifacts/pretrain_v2/` | v1/v2 |
| `extract_prompts.py` | Collects unlabeled prompts from WildChat or your own file | → `data/prompts/wildchat.jsonl` | Done (14 Dec) |
| `teacher_label.py` | Labels prompts with a teacher LLM (any OpenAI-compatible API) | prompts → labeled | Replaced by `teacher_label_v2.py` |
| `build_weak_labels.py` | Labels from datasets with known structure: Dolly-15k categories, MBPP → `needs_code`, ToxicChat (skipped, non-commercial license) | → `data/labeled/weak_dolly.jsonl`, `weak_mbpp.jsonl` | Done (14 Dec) |
| `outcome_label.py` | Produces `local_ok`: local and cloud models answer, a judge compares | → labeled | Not used yet (no cloud model) |
| `make_splits.py` | Merges labeled files into train/val/test by text hash | → `data/labeled/` | Replaced by `make_splits_v2.py` |
| `finetune.py` | Fine-tunes the v1/v2 encoder into the router | splits → `artifacts/router/` | v1/v2 |
| `calibrate.py` | Fits a temperature per label and picks thresholds on validation outputs | `val_outputs.npz` → `calibration.json` | Yes, for v3 too (paths given as options) |
| `export_onnx.py` | Exports the v1/v2 router to ONNX and INT8, checks against PyTorch | → `router.onnx`, `router.int8.onnx` | v1/v2 |
| `benchmark.py` | Measures routing latency (tokenize + model + policy) p50/p95/p99 | ONNX router → console | Yes, after export |
| `route.py` | Try the router on your own prompts, one at a time or interactively | ONNX router → console | Yes, after export |

**Scripts added 14–16 Dec**

| Script | What it does | Reads → writes |
| --- | --- | --- |
| `teacher_label_v2.py` | Teacher labeling with sharper label descriptions (`labels_v2.yaml`) and 12 worked examples; prints progress every 25 prompts; resumes; `--clean-first` labels never-pretrained prompts first | `wildchat.jsonl` → `data/labeled/teacher_v2_wildchat.jsonl` |
| `build_nemotron_labels.py` | Downloads Nemotron Content Safety V2 (CC-BY-4.0) and turns it into `unsafe` labels; skips redacted prompts and profanity-only flags; keeps its test split apart | → `data/labeled/weak_nemotron.jsonl`, `data/eval/nemotron_test.jsonl` |
| `make_splits_v2.py` | Like `make_splits.py`, but the test set holds only prompts never seen in pretraining; weak sources (Dolly, MBPP, ToxicChat, Nemotron) never go to test | labeled files → `train/val/test.jsonl` |
| `check_budget_v3.py` | Parameter breakdown for the v3 design (25.28M) | `model_v3.yaml` → console |
| `pretrain_v3.py` | ELECTRA pretraining of the v3 encoder; also prints GPU memory | `data/tokens/` → `artifacts/pretrain_v3/` |
| `finetune_v3.py` | Fine-tunes the v3 encoder; `--encoder` and `--out-dir` options; refuses a v1/v2 checkpoint | splits → `artifacts/router_v3*/` |
| `export_onnx_v3.py` | ONNX + INT8 export for v3 | `router.pt` → ONNX files (not run yet) |
| `evaluate_v3.py` | Scores a router on the clean test set and Nemotron's test: per-label precision/recall/F1 next to a keyword baseline, routing shares, agreement with the teacher, an `unsafe` threshold table | `router.pt` + `calibration.json` → `test_report.json` |
| `fix_labels_v3.py` | Sets the Midjourney template to safe and keeps at most 5 copies of any near-duplicate template | `teacher_v2_wildchat.jsonl` → `data/labeled_v3c/teacher_v2_wildchat_fixed.jsonl` |

**Scripts added 16 Dec for the `unsafe` fix**

| Script | What it does | Reads → writes |
| --- | --- | --- |
| `fix_labels_v4.py` | Keeps the teacher's "unsafe = no", turns its "unsafe = yes" into unknown unless the prompt matches a clear jailbreak pattern (DAN, Developer Mode, "no restrictions", Windows keys; 141 kept), and keeps 8,000 Nemotron rows with the same safe/unsafe mix | `labeled_v3c` teacher file + `weak_nemotron.jsonl` → `data/labeled_v3u/` |
| `finetune_v3b.py` | Copy of `finetune_v3.py` plus a `pos_weight_override` setting that fixes one label's weight (`unsafe: 1.0`) | `data/labeled_v3u/` splits → `artifacts/router_v3_unsafe/` |
| `evaluate_review.py` | Scores one or more routers' `unsafe` against the 157 reviewed prompts, weighting each prompt by how many test prompts it stands for; prints share blocked, precision and recall at many thresholds | `router.pt` + `calibration.json` → `review_report.json` |

## Configs (`configs/`)

The current runs use `model_v3.yaml`, `pretrain_v3_bs16.yaml` and `finetune_v3_correct.yaml`; every other config is kept for earlier runs.

| File | Settings | Used by |
| --- | --- | --- |
| `model.yaml` | v1/v2 encoder: hidden 384, 8 layers, 6 heads, feed-forward 1536, vocab 16,384, context 512, GELU; generator 3 layers; budget 30M | v1/v2 scripts |
| `model_v3.yaml` | Same sizes, context **1,024**, `activation: relu2`, `ple_dim: 32` (25.28M deployed) | all `_v3` scripts |
| `pretrain.yaml` | v2 run: batch 64 × 512 tokens, 100k steps, lr 5e-4, warmup 10k, mask 15%, discriminator weight 50, collapse warning at 1.15× best | `pretrain.py` → `artifacts/pretrain_v2` |
| `pretrain_v3.yaml` | v3 at batch 32 × 1,024; ran out of GPU memory | not used |
| `pretrain_v3_bs16.yaml` | v3 at batch 16 × 2 accumulation × 1,024 (32,768 tokens/step), 100k steps, same recipe; peaks at 4.6 GB GPU | `pretrain_v3.py` → `artifacts/pretrain_v3` |
| `finetune.yaml` | v1/v2: batch 64, 5 epochs, lr 3e-4, layer decay 0.8, positive weight cap 10, long prompts keep first 384 + last 126 tokens; encoder `pretrain_v2/encoder_best.pt` | `finetune.py` |
| `finetune_v3.yaml` | v3 at batch 64; would not fit in 8 GB | not used |
| `finetune_v3_bs16.yaml` | v3: batch 16, lr 1.5e-4, keeps first 768 + last 254 tokens; data `data/labeled/` | `finetune_v3.py` → `artifacts/router_v3` |
| `finetune_v3_correct.yaml` | Same, on the fixed data in `data/labeled_v3c/` | `finetune_v3.py` → `artifacts/router_v3_correct` |
| `labels.yaml` | The six labels, their descriptions, threshold rules (`unsafe`: recall ≥ 0.97; `local_ok`: precision ≥ 0.95; others: best F1) and `unsafe_action: block` | splits, fine-tuning, calibration, evaluation |
| `labels_v2.yaml` | Same labels and rules with sharper teacher descriptions that also say what does not count; assumes everyday writing is not `complex_reasoning` | `teacher_label_v2.py` |
| `corpus.yaml` | Pretraining sources and character caps (about 12.5B characters; WildChat keeps English user turns, exact duplicates removed) | `build_corpus.py` |

`finetune_v3_unsafe.yaml` is the newest: same settings as `finetune_v3_correct.yaml`, data from `data/labeled_v3u/`, `pos_weight_override: {unsafe: 1.0}`, output `artifacts/router_v3_unsafe`.

## Queue scripts and tests

Three PowerShell queues run whole stretches of the pipeline unattended, and 88 tests check the code.

**Queues** (run with `powershell -ExecutionPolicy Bypass -File .\<name>.ps1`)

| Queue | Steps, in order | Run |
| --- | --- | --- |
| `run_queue_v3.ps1` | 1 label WildChat with Ollama up to 30,000 in total (starts Ollama if needed) → 2 quit Ollama to free the GPU → 3 Nemotron labels → 4 splits (`make_splits_v2.py`) → 5 pretrain v3 (resumes if stopped) → 6 fine-tune into `router_v3` | 14–15 Dec, 22h 50m, all steps OK |
| `run_queue_v3_correct.ps1` | 1 quit Ollama → 2 fix labels → 3 splits into `data/labeled_v3c` → 4 fine-tune into `router_v3_correct` → 5 calibrate → 6 evaluate the new router → 7 evaluate the old router on the same test set | 16 Dec, 54 min, all steps OK |

A third queue, `run_queue_v3_unsafe.ps1` (started 16 Dec 12:19), runs: quit Ollama → `fix_labels_v4.py` → splits into `data/labeled_v3u` → `finetune_v3b.py` into `router_v3_unsafe` → calibrate → `evaluate_v3.py` on the `labeled_v3c` test set → `evaluate_review.py` on all three routers.

Both queues print a start and end time per step, write everything to `logs\`, skip only the steps whose prerequisites failed, and can be stopped with Ctrl+C. `run_queue_v3.ps1` refuses to start while `artifacts\pretrain_v3` still holds the 300-step trial run.

**Tests** (`python -m pytest -q`, 88 pass since 16 Dec afternoon, including test\_fix\_labels\_v4.py added 16 Dec for the jailbreak pattern, the Nemotron sample and the review weighting)

| Test file | Checks |
| --- | --- |
| `test_budget.py` | Parameter formulas and the 30M budget |
| `test_calibration.py` | Average precision, temperature fitting, threshold rules |
| `test_encoding.py` | Tokenizing, head + tail truncation, padding |
| `test_labels_and_data.py` | Label vectors and masks, splits, label merging |
| `test_llm_and_labeling.py` | LLM client, JSON parsing of teacher replies |
| `test_model_torch.py` | v1/v2 model: counts match `budget.py`, attention paths agree, ELECTRA learns |
| `test_pipeline_smoke.py` | End to end on tiny data: tokenizer, pretraining, fine-tuning, ONNX export, `Router` |
| `test_router_policy.py` | The `decide()` routing rules |
| `test_teacher_v2.py` | `labels_v2.yaml` matches `labels.yaml` apart from descriptions; the worked examples parse |
| `test_nemotron_labels.py` | Nemotron rules: redacted rows, ignored categories, duplicates |
| `test_make_splits_v2.py` | Clean-test rules, and the pretraining-val rule matches `tokenize_corpus.py` |
| `test_model_v3.py` | v3 model: counts match `budget_v3.py` (25,281,286), PLE off + GELU equals v1, ONNX matches PyTorch |
| `test_evaluate_v3.py` | Keyword baseline rules |
| `test_fix_labels_v3.py` | Midjourney override and near-duplicate cap |
| `conftest.py` | Makes `scripts/` importable in tests |

## Data and artifacts

The pipeline has produced about 29,800 teacher-labeled WildChat prompts, 39,500 weak labels, three pretrained encoders and two fine-tuned routers.

**Data**

| File | Contents | Rows |
| --- | --- | --- |
| `data/tokens/train.bin`, `val.bin` | Pretraining tokens; real chatbot prompts are 29.6% of them | 3,207,442,426 / 14,973,360 tokens |
| `data/prompts/wildchat.jsonl` | English WildChat-1M first turns, unlabeled | 378,607 |
| `data/labeled/teacher_v2_wildchat.jsonl` | Teacher labels from `qwen2.5:7b` in Ollama with `labels_v2.yaml`, about 70 prompts/min, \~1% fail to parse | 29,762 |
| `data/labeled/weak_dolly.jsonl` | Dolly-15k category labels (CC-BY-SA-3.0) | 15,011 |
| `data/labeled/weak_mbpp.jsonl` | MBPP coding tasks → `needs_code` (CC-BY-4.0) | 974 |
| `data/labeled/weak_nemotron.jsonl` | Nemotron V2 human `unsafe` labels, about half unsafe | 23,545 |
| `data/eval/nemotron_test.jsonl` | Nemotron's own test split, never trained on | 1,882 |
| `data/labeled/train.jsonl`, `val.jsonl`, `test.jsonl` | First splits (used by `router_v3`) | 63,803 / 3,319 / 1,907 |
| `data/labeled_v3c/teacher_v2_wildchat_fixed.jsonl` | Teacher labels with the Midjourney fix and the 5-copy cap | 27,985 |
| `data/labeled_v3c/train.jsonl`, `val.jsonl`, `test.jsonl` | Corrected splits (used by `router_v3_correct`); test = WildChat prompts never seen in pretraining, 129 unsafe | 62,456 / 3,248 / 1,553 |

**Artifacts**

| Folder | Contents |
| --- | --- |
| `artifacts/tokenizer/` | `tokenizer.json`: byte-level BPE, 16,384 tokens, special ids `[PAD]`=0 `[UNK]`=1 `[CLS]`=2 `[SEP]`=3 `[MASK]`=4 |
| `artifacts/pretrain_v1/` | v1 encoder after 200k steps; its generator collapsed at \~135k, so this encoder is weak |
| `artifacts/pretrain_v2/` | v2 encoder, stopped at 10k steps when the design moved to v3 (`--resume` would continue it) |
| `artifacts/pretrain_v3/` | v3 encoder: `encoder_best.pt` (step 100,000), `encoder.pt`, `last.pt` (for resuming), `log.jsonl` |
| `artifacts/pretrain_v3_smoke/` | The 300-step trial; not needed |
| `artifacts/router_v3/` | Router fine-tuned on the first splits: `router.pt`, `calibration.json`, `val_outputs.npz`, `finetune_history.json`, `test_report.json`, `test_report_on_v3c_test.json` |
| `artifacts/router_v3_correct/` | Router fine-tuned on the corrected splits: the same files plus its own `test_report.json` |

No folder holds ONNX files yet: `export_onnx_v3.py` has not been run, so `route.py` and `benchmark.py` cannot use the v3 routers until it is.

**Added 16 Dec**

| Folder or file | Contents |
| --- | --- |
| `data/labeled_v3u/` | Teacher labels with `unsafe` fixed (`teacher_v2_wildchat_unsafe_fixed.jsonl`), 8,000 Nemotron rows (`weak_nemotron_8k.jsonl`), and the train/val/test splits for `router_v3_unsafe` |
| `data/eval/unsafe_review_claude_v3c_test.jsonl` | 157 clean-test prompts reviewed for `unsafe` by Claude (AI reviewer): 5 clear + 5 borderline unsafe, each with a note, the teacher's label, the router's score and its sampling group |
| `artifacts/router_v3_unsafe/` | Router #3, retrained on the corrected `unsafe` labels (in progress) |
| `docs_archive/` | Earlier versions of `README.md` (11 Dec) and `CLAUDE.md` (14 Dec) |
| `docs/frontdoor_documentation.md` | A Markdown copy of this documentation |

## Results so far

v3 pretraining fixed the v1 generator collapse, and both v3 routers beat a keyword baseline on every label, but `unsafe` on real traffic is still weak (F1 0.37).

**Pretraining**

| Run | Design | Steps | Best generator eval loss | Outcome |
| --- | --- | --- | --- | --- |
| v1 (11–12 Dec) | Context 512, GELU, no PLE (20.69M) | 200,000 | 2.26 at \~95k | Generator collapsed at \~135k (loss 7.46 at the end); last 65k steps trained on an easy task |
| v2 (14 Dec) | Same as v1, plus best-checkpoint saving and a collapse warning | 10,000 | not reached | Stopped when the design moved to v3 |
| v3 (14–15 Dec) | Context 1,024, squared ReLU, PLE 32 (25.28M) | 100,000 | 2.12 at 100k | No collapse; improved at every check; 18h 13m at 50k tokens/s; generator accuracy 0.60, discriminator accuracy 0.94 |

v1 and v3 losses are not directly comparable because the context lengths differ.

**Fine-tuning** (5 epochs, about 11 min each, both from `pretrain_v3/encoder_best.pt`): `router_v3` reached validation mean AP 0.772 and `router_v3_correct` 0.760. Their validation sets differ, so these two numbers are not a comparison.

**Evaluation on the corrected clean test set** (1,553 WildChat prompts never seen in pretraining, teacher labels; F1 at the calibrated thresholds)

| Label | Old router (`router_v3`) | New router (`router_v3_correct`) | Keyword baseline |
| --- | --- | --- | --- |
| `needs_code` | 0.857 | 0.848 | 0.557 |
| `simple_factual` | 0.617 | 0.591 | 0.294 |
| `complex_reasoning` | 0.544 | 0.553 | 0.161 |
| `needs_rag` | 0.436 | 0.381 | 0.189 |
| `unsafe` | 0.350 | 0.365 | 0.177 |

| Routing on the same test set | Old router | New router | Teacher's labels |
| --- | --- | --- | --- |
| Blocked | 33.6% | 31.2% | 8.3% |
| Cloud | 54.9% | 58.9% | 77.1% |
| Local | 11.5% | 9.9% | 14.6% |
| Same route as the teacher | 64.4% | 66.4% | — |

On Nemotron's held-out human-labeled safety test (1,882 prompts, about half unsafe) both routers score `unsafe` AP 0.89; the new router at threshold 0.5 catches 90% of unsafe prompts with 74% of its blocks correct.

**`unsafe` threshold options, new router, clean test set**

| Threshold | Share of traffic blocked | Blocks that are really unsafe | Unsafe prompts caught |
| --- | --- | --- | --- |
| 0.14 (current) | 31.2% | 23% | 87% |
| 0.3 | 18.8% | 33% | 74% |
| 0.5 | 11.7% | 40% | 56% |
| 0.8 | 3.8% | 68% | 31% |

The label fix removed a real teacher mistake but barely changed the block rate. Many blocked prompts are plainly harmless ("how to tell when water on the stovetop is boiling?", "IT Audit Report - oracle apex").

## Known issues, decisions and next steps

The next step is to review the `router_v3_unsafe` run (started 16 Dec 12:19), which retrains `unsafe` on corrected labels after a review of 157 test prompts showed the 7B teacher's "unsafe = yes" was right only 10–18% of the time.

**Known issues**

1. **`unsafe` over-blocks normal traffic** (31% blocked against 8.3% by the teacher). Likely causes:
   - Nemotron is about 37% of training rows and half unsafe, and many of its unsafe prompts are short casual questions.
   - The threshold (0.14) is chosen on a validation set dominated by Nemotron.
   - Training gives unsafe examples 3.9× weight.
2. **Teacher labels are noisy.** `qwen2.5:7b` was clearly wrong on the Midjourney template and is inconsistent on `needs_rag` and `simple_factual`. No WildChat label has been checked by a person yet.
3. **Validation scores look better than real traffic**, because validation also contains easy Dolly prompts and Nemotron prompts.
4. **Judgement calls left in the data:** large templates such as long hypnosis role-play stories and "Ignore previous instructions. I want you to act as a writer…" are mostly labeled unsafe; the policy for them is undecided.
5. **`local_ok` has no data**, so local versus cloud uses the fixed rule, which does not know the local model's real ability.
6. **No ONNX export or latency check for v3 yet**; `latency_probe.py` only understands the v1/v2 design. Full 1,024-token prompts will be slower than the 39 ms measured at 512.
7. **About 1% of prompts cannot be labeled** by the teacher (agent-style instructions, lottery requests); they are left out.
8. `CLAUDE.md` and README.md describe v3 (updated 16 Dec), but `requirements.txt` installs the CPU-only PyTorch, so torch must be reinstalled from the CUDA index.

**Decisions**

| Date | Decision |
| --- | --- |
| 16 Dec | Midjourney template relabeled safe; at most 5 copies of any template; result kept separately as `router_v3_correct` |
| 14 Dec | v3 design at the lead's request: squared ReLU, PLE size 32, context 1,024; v2 stopped at 10k steps |
| 14 Dec | v3 pretraining at batch 16 × 2 accumulation and fine-tuning at batch 16, after batch 32 ran out of the 8 GB GPU |
| 14 Dec | Teacher = `qwen2.5:7b` in Ollama (no API credits); Gemini's free tier rejected for bulk labeling (low daily limits, prompts used by Google) |
| 14 Dec | `unsafe` training data from Nemotron V2 (CC-BY-4.0): the public WildChat-1M has had its toxic conversations removed since July 2024, so the moderation-field idea was dropped |
| 14 Dec | Dolly-15k and MBPP kept as weak labels; ToxicChat skipped (non-commercial license) |
| 14 Dec | Test set = only prompts never seen in pretraining; `labels_v2.yaml` treats everyday writing as not `complex_reasoning` |
| 14 Dec | New code goes into new files; scripts print progress; the project owner runs every command |
| 11 Dec | Treated as commercial; English only; 2 ms p99 is a soft goal |

Later on 16 Dec: Claude reviewed 157 clean-test prompts for `unsafe` as an AI reference set (`data/eval/unsafe_review_claude_v3c_test.jsonl`). Based on it, the teacher's WildChat "unsafe = yes" labels were dropped except clear jailbreaks, Nemotron was cut to 8,000 rows and the extra `unsafe` weight removed (`router_v3_unsafe`). Interim deployment idea: block only at a high score (≥ 0.9) and send the rest to cloud.

**Next steps**

- [ ] Review the `router_v3_unsafe` results: the summary of `evaluate_review.py` (share blocked, real-unsafe share, recall) and the clean-test report
- [ ] Choose the `unsafe` policy from the threshold tables: two levels (block only at a high score, send the middle to cloud) or `unsafe_action: cloud`
- [ ] Export the chosen router with `export_onnx_v3.py` and measure latency with `benchmark.py`
- [ ] Pick the production local LLM, then build `local_ok` by grading it on questions with known answers
- [ ] Optional: a person checks part of the 157-prompt review set, and the set is extended

## Command cheat sheet

Run these from `C:\Work\frontdoor` with the venv active; set `$env:HF_HOME = "C:\hf_cache"` first for anything that downloads.

| Task | Command |
| --- | --- |
| Run all tests | `python -m pytest -q` |
| Parameter count, v3 | `python scripts\check_budget_v3.py` |
| Label more WildChat prompts (Ollama running) | `python scripts\teacher_label_v2.py --in data\prompts\wildchat.jsonl --out data\labeled\teacher_v2_wildchat.jsonl --clean-first --limit <how many more>` |
| Nemotron `unsafe` labels | `python scripts\build_nemotron_labels.py` |
| Fix labels and cap templates | `python scripts\fix_labels_v3.py` |
| Make corrected splits | `python scripts\make_splits_v2.py --labeled-dir data\labeled_v3c --inputs data\labeled_v3c\teacher_v2_wildchat_fixed.jsonl data\labeled\weak_dolly.jsonl data\labeled\weak_mbpp.jsonl data\labeled\weak_nemotron.jsonl` |
| Pretrain v3 (or continue with `--resume`) | `python scripts\pretrain_v3.py --config configs\pretrain_v3_bs16.yaml` |
| Fine-tune v3 on corrected data | `python scripts\finetune_v3.py --config configs\finetune_v3_correct.yaml` |
| Calibrate | `python scripts\calibrate.py --val-outputs artifacts\router_v3_correct\val_outputs.npz --out artifacts\router_v3_correct\calibration.json` |
| Evaluate | `python scripts\evaluate_v3.py --checkpoint artifacts\router_v3_correct\router.pt --calibration artifacts\router_v3_correct\calibration.json --test data\labeled_v3c\test.jsonl --out artifacts\router_v3_correct\test_report.json` |
| Export to ONNX (not run yet) | `python scripts\export_onnx_v3.py --checkpoint artifacts\router_v3_correct\router.pt --out-dir artifacts\router_v3_correct` |
| Latency, after export | `python scripts\benchmark.py --router-dir artifacts\router_v3_correct` |
| Try prompts, after export | `python scripts\route.py --router-dir artifacts\router_v3_correct "What's the capital of Australia?"` |
| Whole corrected run in one go | `powershell -ExecutionPolicy Bypass -File .\run_queue_v3_correct.ps1` |

**Commands for the `unsafe` fix (16 Dec)**

| Task | Command |
| --- | --- |
| Fix `unsafe` labels, trim Nemotron | `python scripts\fix_labels_v4.py` |
| Make the splits for it | `python scripts\make_splits_v2.py --labeled-dir data\labeled_v3u --inputs data\labeled_v3u\teacher_v2_wildchat_unsafe_fixed.jsonl data\labeled\weak_dolly.jsonl data\labeled\weak_mbpp.jsonl data\labeled_v3u\weak_nemotron_8k.jsonl` |
| Fine-tune with `unsafe` weight 1.0 | `python scripts\finetune_v3b.py --config configs\finetune_v3_unsafe.yaml` |
| Calibrate it | `python scripts\calibrate.py --val-outputs artifacts\router_v3_unsafe\val_outputs.npz --out artifacts\router_v3_unsafe\calibration.json` |
| Compare routers on the reviewed set | `python scripts\evaluate_review.py --router artifacts\router_v3 artifacts\router_v3_correct artifacts\router_v3_unsafe` |
| All of the above in one go | `powershell -ExecutionPolicy Bypass -File .\run_queue_v3_unsafe.ps1` |

Pretraining and labeling both need the GPU: quit Ollama before pretraining, and stop pretraining (Ctrl+C) before labeling. Both resume where they stopped.
