# frontdoor: LLM router / intent classifier

Context for an AI assistant (or a new developer) picking up this project.
Owner: Ali. Last updated 2026-12-16 (evening).

**Start here (16 Dec 2026):** the current status, limitations and prioritized next steps are in the section "Current status, limitations and next steps" at the top of `docs/frontdoor_documentation.md` (also the PDF in `docs/`). Read it first.

## Working rules
- **Ask Ali before running any command on this machine.** He runs every pipeline step himself; give the exact command and wait for his output.
- **New code goes into new files.** Do not edit existing scripts, configs or tests; copy into a new file (`_v2`, `_v3`, `_v4`, `_v5`, `b` suffix) and say what differs. Edit an existing file only when Ali explicitly asks for that file to change (he did for CLAUDE.md, README.md and adding comments).
- **Back up before editing an existing file** into `docs_archive/`. Backups of `test_*.py` must not keep a name pytest collects; `pytest.ini` now limits pytest to `tests/` (a backup with the same names broke collection once).
- **Every new script prints progress** (counts, speed, time left) so Ali can see it is alive.
- **Go step by step.** Ali prefers one step or one decision at a time, in simple English, with the exact command. Do not list many options at once; recommend one and say why.
- **Comment new code** the way the existing files are commented: a `# ---- name() ----` header before every function or class with "What it does" and "Used by" (tests: "What it checks" and "Tests").
- After any code change, `python -m pytest -q` must pass (94 tests on 2026-12-16); say what changed and why.
- Keep the hard constraints below. Do not suggest pretrained models (MiniLM, TinyBERT, DistilBERT, EdgeCoder, etc.).
- Ali works in Windows PowerShell with the venv in `.venv`. GPU: RTX 5060 Laptop, 8 GB. Ollama and training both need the GPU: quit Ollama before training, stop training (Ctrl+C) before labeling. Both resume.
- Long unattended runs go into a PowerShell queue (`run_queue_*.ps1`): steps in order, a log in `logs/`, failed steps only skip the steps that need them.

## Goal
A front-door classifier that reads every incoming prompt and decides quickly (2 ms p99 on CPU is a soft goal):
- **route**: `local` (small local LLM), `cloud` (large API model) or `block` (refuse)
- **use_rag**: whether to fetch documents or live data first

**Hard constraints:** trained fully from scratch (no pretrained weights), at most 30M parameters. English only. Treated as commercial.

## Status (2026-12-16, afternoon)
- **Current design: v3** (25.28M parameters, context 1,024, squared ReLU, per-layer embeddings). Pretrained 100k steps, no collapse.
- **Chosen router: `artifacts/router_v3_correct` with routing policy v2** (`configs/policy_v2.yaml`, code `frontdoor/router_v2.py`): unsafe score ≥ 0.9 → block, ≥ 0.3 → cloud, otherwise the normal rule. On the clean test set: local 11.2%, cloud 87.3%, block 1.5% (the old one-threshold policy blocked 31.2%).
- **Recommended:** policy v2b (`configs/policy_v2b.yaml`, `frontdoor/router_v2b.py`) = policy v2 plus a jailbreak keyword guard (`frontdoor/jailbreak.py`): prompts with a well-known jailbreak phrase (DAN, Developer Mode, "no restrictions", ...) always go to the cloud, never local. Added because a one-line DAN prompt scored `unsafe` 0.24 and was kept off the local model only by luck. 7 of 1,553 clean-test prompts match, so normal routing barely changes.
- Four v3 routers, all fine-tuned from `artifacts/pretrain_v3/encoder_best.pt`:
  - `router_v3`: original labels.
  - `router_v3_correct`: Midjourney label fix + near-duplicate cap. **Best overall; used by policy v2.**
  - `router_v3_unsafe`: teacher `unsafe = yes` dropped except jailbreaks. Worse: misses real unsafe WildChat prompts.
  - `router_v3_reviewed`: `unsafe` labels set by Claude's review of 1,430 training prompts. No better than v3_unsafe on real traffic.
- ONNX export and latency check done (see Results): typical prompts ~3 ms, the longest 1% ~100 ms (4 threads).
- Not done yet: `local_ok`; choosing a shorter inference length to cut the slow tail.
- Full file-by-file documentation: the Claude doc "frontdoor router: project documentation" (Markdown copy in `docs/frontdoor_documentation.md`).

## Design (v3, `configs/model_v3.yaml`, code in `frontdoor/model_v3.py`)
- **Tokenizer:** byte-level BPE, 16,384 tokens, trained from scratch (`artifacts/tokenizer/tokenizer.json`). Special ids `[PAD]`=0, `[UNK]`=1, `[CLS]`=2, `[SEP]`=3, `[MASK]`=4.
- **Encoder:** pre-LN transformer, hidden 384, 8 layers, 6 heads, feed-forward 1,536, learned positions, mean pooling, dropout 0.1.
  - Activation: squared ReLU (`relu(x)**2`) in the feed-forward layers (v1/v2 used GELU).
  - Per-layer embeddings (PLE), size 32: each layer gets its own small per-token vector, gated by the hidden state and added as an extra residual. Only in the kept encoder, not the generator.
- **Context:** 1,024 tokens including `[CLS]`/`[SEP]`. Longer prompts keep the first 768 and the last 254 tokens (`head_tokens: 768`).
- **Size:** 25,281,286 deployed parameters (`python scripts/check_budget_v3.py`): token + position embeddings 6.69M, PLE 4.40M, blocks 14.20M, head 2.3k.
- **Pretraining:** ELECTRA replaced-token detection. Generator 3 layers, feed-forward 768, shares the token embeddings, thrown away afterwards. 100k steps × 16 × 2 accumulation × 1,024 tokens (32,768 tokens/step, about 3.3B tokens), lr 5e-4, warmup 10k, mask 15%, discriminator weight 50, bf16. Saves `encoder_best.pt` at the lowest generator eval loss and warns if it rises above 1.15× the best. 50k tokens/s, 18 h, peak 4.6 GB GPU.
- **Labels:** multi-label, one sigmoid each; unknown labels are masked out of the loss; soft labels allowed. `simple_factual`, `needs_code`, `needs_rag`, `complex_reasoning`, `unsafe`, plus `local_ok` (outcome label, no data yet). Definitions in `configs/labels.yaml`; the clearer teacher wording is in `configs/labels_v2.yaml` (assumes everyday writing is not `complex_reasoning`; Ali has not confirmed).
- **Fine-tuning:** 5 epochs, batch 16, lr 1.5e-4, layer-wise lr decay 0.8, positive-class weight capped at 10 (`unsafe` set to 1.0 in the v3_unsafe and v3_reviewed runs), best epoch by validation mean AP. About 11 min per epoch.
- **Calibration:** per-label temperature. Thresholds: `unsafe` minimum recall 0.97, `local_ok` minimum precision 0.95, others best F1; fewer than 30 validation positives disables a label. The `unsafe` rule picks very low thresholds (0.016–0.14) because validation is mostly Nemotron; policy v2 sets its own `unsafe` thresholds instead.
- **Routing:**
  - Policy v2 (`frontdoor/router_v2.py`, `configs/policy_v2.yaml`, **in use**): `unsafe` ≥ block threshold (0.9) → block; ≥ cloud threshold (0.3) → cloud, never local; otherwise the v1 rule without `unsafe`.
  - v1 rule (`frontdoor/router.py` `decide()`, unchanged): `unsafe` → block (or cloud via `routing.unsafe_action`); once trained, `local_ok` alone decides local vs cloud; until then local only if `simple_factual` fires and neither `needs_code` nor `complex_reasoning` does; otherwise cloud. `needs_rag` sets `use_rag`.
- **Deployment:** ONNX opset 17 + dynamic INT8 (`scripts/export_onnx_v3.py`); runtime needs only numpy, onnxruntime, tokenizers and PyYAML: `RouterV2.from_policy("configs/policy_v2.yaml")` (or `Router.from_dir(<router folder>)` for the v1 rule).

## Pipeline as run for v3
`build_corpus` → `train_tokenizer` → `tokenize_corpus` → `pretrain_v3` (with `configs/pretrain_v3_bs16.yaml`)
`extract_prompts wildchat` → `teacher_label_v2` (Ollama, `qwen2.5:7b`) → `build_weak_labels --skip toxic-chat` + `build_nemotron_labels` → `fix_labels_v3` → `make_splits_v2` → `finetune_v3` → `calibrate` → `evaluate_v3` + `evaluate_review` → `evaluate_policy` → (next) `export_onnx_v3` → `benchmark` / `route_v2`.
Experiments on `unsafe` that did not help: `fix_labels_v4` / `fix_labels_v5` → `finetune_v3b`.
Queues: `run_queue_v3.ps1` (labeling to first router), `run_queue_v3_correct.ps1`, `run_queue_v3_unsafe.ps1`, `run_queue_v3_reviewed.ps1`. Exact commands: `README.md`.

## Data
**Pretraining corpus** (`configs/corpus.yaml`): FineWeb-Edu sample-10BT (6.0e9 chars, ODC-BY), Wikipedia 20231101.en (1.5e9, CC-BY-SA), codeparrot-clean Python (1.5e9), WildChat-1M (1.0e9, ODC-BY), WildChat-4.8M (2.5e9, ODC-BY); English user turns, exact duplicates removed. 12.7 GB, `data/tokens` 3,207,442,426 train / 14,973,360 val tokens; real prompts 29.6% of tokens. Note: the public WildChat-1M has had its toxic conversations removed since 2024-07-22.

**Labeled data:**
- `data/prompts/wildchat.jsonl`: 378,607 English first turns.
- Teacher: `qwen2.5:7b` (4-bit) in Ollama, `OLLAMA_CONTEXT_LENGTH=4096`, `OLLAMA_NUM_PARALLEL=4`, `--workers 4`, about 70 prompts/min, ~1% unparseable. 29,762 labeled (`data/labeled/teacher_v2_wildchat.jsonl`), never-pretrained prompts first.
- Weak labels: Dolly-15k (15,011, CC-BY-SA-3.0), MBPP (974, CC-BY-4.0). ToxicChat skipped (CC-BY-NC).
- Safety: NVIDIA Nemotron Content Safety Dataset V2 (`nvidia/Aegis-AI-Content-Safety-Dataset-2.0`, CC-BY-4.0): 23,545 training prompts; its test split (1,882) is in `data/eval/`, evaluation only.
- Label versions: `data/labeled` (original), `data/labeled_v3c` (Midjourney template set safe, max 5 copies per near-duplicate template, 27,985 teacher rows; **used by the chosen router**), `data/labeled_v3u` (teacher's WildChat "unsafe = yes" → unknown unless a clear jailbreak pattern; Nemotron cut to 8,000), `data/labeled_v3r` (teacher's "unsafe = yes" decided by Claude's review; Nemotron 8,000).
- **Clean test set:** `data/labeled_v3c/test.jsonl`, 1,553 WildChat prompts never seen in pretraining (pretraining val split: md5 of `text[:2000]` < 0.005). All routers are compared on it.
- **Reviewed `unsafe` reference set:** `data/eval/unsafe_review_claude_v3c_test.jsonl`, 157 clean-test prompts labeled by Claude (AI reviewer) on 2026-12-16: 5 clear + 5 borderline unsafe. Drawn in four groups; `scripts/evaluate_review.py` weights them back to the whole test set. Only 10 positives, so its numbers are rough.
- **Reviewed training prompts:** `data/eval/unsafe_review_claude_trainval.jsonl`, Claude's decision (U = unsafe, S = safe, B = borderline) for 1,430 of the 1,622 teacher "unsafe = yes" prompts outside the test set: 227 U, 1,065 S, 138 B. The last 192 were left unreviewed; `fix_labels_v5.py` handles them with the v4 jailbreak rule.

## Results
- **Pretraining:** v1 (512 context, GELU, 200k steps) peaked at generator eval loss 2.26 near 95k, then collapsed at ~135k. v2 stopped at 10k when the design moved to v3. v3 reached 2.12 at 100k with no collapse (generator accuracy 0.60, discriminator 0.94).
- **Clean test set, F1** (router_v3 / router_v3_correct / router_v3_unsafe / router_v3_reviewed / keyword baseline): `needs_code` 0.857 / 0.848 / 0.839 / 0.862 / 0.557; `simple_factual` 0.617 / 0.591 / 0.592 / 0.601 / 0.294; `complex_reasoning` 0.544 / 0.553 / 0.529 / 0.531 / 0.161; `needs_rag` 0.436 / 0.381 / 0.418 / 0.404 / 0.189. The `unsafe` label fixes did not change the other labels much.
- **`unsafe` on the reviewed set** (at each router's calibrated threshold): router_v3 blocks 31.0%, catches 8/10; router_v3_correct 31.1%, 7/10; router_v3_unsafe 34.2%, 6/10; router_v3_reviewed 43.7%, 7/10. At thresholds ≥ 0.1, v3_unsafe and v3_reviewed catch only 1–2 of 10 (a botnet request scores 0.00); v3 and v3_correct still give 0.96–0.99 to the named-person and jailbreak prompts.
- **Why the `unsafe` label fixes failed:** only ~230 real unsafe WildChat examples against ~4,000 Nemotron ones, so the router learns Nemotron's style; and the 97%-recall threshold rule, chosen on Nemotron-heavy validation, picks a tiny threshold that blocks 30–44% of real traffic. The noisy teacher labels (v3, v3_correct) taught a broader "risky" signal that turned out more useful.
- **Policy v2 on router_v3_correct** (`scripts/evaluate_policy.py`, `artifacts/router_v3_correct/policy_report.json`): clean test local 11.2% / cloud 87.3% / block 1.5% (teacher: 14.6% / 77.1% / 8.3%); all 10 reviewed unsafe prompts kept off the local model, 2 blocked; Nemotron test: 99.7% of unsafe prompts kept off local, 62.1% blocked, 8.0% of safe prompts blocked.
- **ONNX export + latency (16 Dec):** `artifacts/router_v3_correct/router.onnx` (101 MB) and `router.int8.onnx` (25.6 MB). INT8, batch 1, Ali's laptop CPU: on 500 real clean-test WildChat prompts (avg 153 tokens) p50 3.9 ms / p95 172 ms / p99 224 ms at 1 thread, p50 2.9 / p95 78 / p99 105 ms at 4 threads. On the 7 built-in short examples (avg 67 tokens) p50 1.6–1.9 ms. Long prompts (up to 1,024 tokens) cause the slow tail.
- **Prompt test (`scripts/try_prompts_v2b.py`, 20 prompts):** 16 of 20 as expected; misses all went to the cloud instead of local: greetings ("Hi", no small-talk label) and borderline simple facts (`simple_factual` threshold is strict, between 0.73 and 0.78). A long review text went local (`simple_factual` 0.92), 141 ms at 1 thread. Results: `logs/try_prompts_v2b_20261216_1518.csv`.
- **Nemotron safety test:** `unsafe` AP 0.89 for router_v3 / v3_correct, 0.864 for v3_unsafe and v3_reviewed.

## Decisions
- 2026-12-16 (evening): **policy v2b** = policy v2 + jailbreak keyword guard (jailbreak phrase → cloud). Found by trying prompts with `route_v2.py`.
- 2026-12-16 (afternoon): **policy v2 on router_v3_correct**, block ≥ 0.9, cloud ≥ 0.3. Rationale: the cloud model has its own safety rules, so a false alarm only costs a cloud call; the real risk is unsafe prompts reaching the small local model. Stop retraining `unsafe` until there are more real unsafe examples.
- 2026-12-16: Claude's review of training prompts applied (`router_v3_reviewed`); no improvement. Teacher `unsafe` positives dropped except clear jailbreaks (`router_v3_unsafe`); worse.
- 2026-12-16: Midjourney template relabeled safe; near-duplicate cap of 5 (`router_v3_correct`).
- 2026-12-14: v3 design at the lead's request (squared ReLU, PLE 32, context 1,024). Batch 16 because batch 32 × 1,024 ran out of GPU memory.
- 2026-12-14: teacher = local `qwen2.5:7b` (no API credits); Gemini free tier rejected for bulk labeling (low daily limits, prompts used by Google). Nemotron V2 for `unsafe`. Clean test set rule.
- 2026-12-11: commercial use, English only, 2 ms p99 is a soft goal.

## Next steps
1. ~~Export the chosen router and measure latency~~ (done 16 Dec, see Results).
2. Cut the slow tail without retraining: proposed `scripts/try_max_len.py` measures speed and route agreement at inference limits 1,024 / 768 / 512 / 384 / 256 tokens (only `max_len`/`head_tokens` in `model_meta.json` change). Waiting for Ali's go-ahead.
3. Ali tries prompts with policy v2b (`python scripts\route_v2b.py`) and notes wrong routes as future training data.
4. Pick the production local LLM, then build `local_ok` cheaply by grading it on questions with known answers (math, code with tests, multiple choice). Local share is now 11.2% vs the teacher's 14.6%.
5. Later, to improve `unsafe` itself: more real unsafe prompts in the WildChat style (Ali's own traffic, or prompts checked by a person), and calibrating `unsafe` on WildChat-only validation instead of Nemotron-heavy validation.
6. Open question for Ali: should everyday writing stay local, or count as `complex_reasoning` (cloud)?
