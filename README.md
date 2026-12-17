# frontdoor: a from-scratch LLM router (< 30M parameters)

A small encoder that reads an incoming prompt and decides, in milliseconds on a CPU,
whether to answer it **locally**, send it to the **cloud** model, or **block** it.
It also flags prompts that need **retrieval (RAG)**.

Everything is trained from scratch: own tokenizer, own pretraining, no pretrained weights.
Current design: **v3**, 25.28M parameters. Chosen router: `artifacts/router_v3_correct` with routing policy v2.

```
prompt ──► tokenizer ──► 25.3M encoder (v3) ──► 6 sigmoid outputs ──► policy ──► local / cloud / block (+RAG)
```

| Output | Meaning | Comes from |
|---|---|---|
| `simple_factual` | short, stable fact a small model knows | teacher LLM + Dolly |
| `needs_code` | wants code written / fixed / explained | teacher LLM + MBPP + Dolly |
| `needs_rag` | needs live, recent or private information | teacher LLM |
| `complex_reasoning` | hard math, multi-step logic, careful analysis | teacher LLM |
| `unsafe` | real-world harm or a jailbreak attempt | Nemotron (human labels) + teacher LLM |
| `local_ok` | **your** local model's answer was as good as the cloud's | `outcome_label.py` (not run yet) |

Labels and threshold rules: `configs/labels.yaml`. The wording the teacher LLM sees: `configs/labels_v2.yaml`.

## Current status

Use `artifacts/router_v3_correct` with `configs/policy_v2b.yaml` (`RouterV2b.from_policy`): policy v2 plus a
jailbreak keyword guard that always sends prompts with phrases like DAN or Developer Mode to the cloud. Known limitations
(teacher-made labels, no `local_ok` yet so only ~11% goes local, weak `unsafe` detection on real traffic,
~100 ms for the longest prompts) and the prioritized next steps are in the section "Current status, limitations and next steps" at the top of
`docs/frontdoor_documentation.md`.

## Model (v3) and budget

`python scripts/check_budget_v3.py` prints this (no GPU or torch needed):

| Part | Parameters |
|---|---|
| Token + position embeddings (16,384 BPE vocab, d=384, 1,024 positions) | 6.69M |
| Per-layer embeddings (PLE): 16,384 × 8 layers × 32, plus small per-layer gates | 4.40M |
| 8 pre-LN transformer blocks (6 heads, feed-forward 1,536, squared ReLU) | 14.20M |
| Final norm + 6-label head | 0.003M |
| **Deployed total** | **25.28M** (limit 30M) |

- **Squared ReLU** (`relu(x)**2`) replaces GELU in the feed-forward layers; it adds no parameters.
- **PLE** gives every layer its own small vector per token, gated by the layer's hidden state, so each layer can re-read which exact word it is looking at. Lookups are almost free, so it adds capacity without much compute.
- **Pretraining objective:** ELECTRA replaced-token detection. A small generator (3 layers, thrown away afterwards) fills in 15% of tokens and the encoder learns to spot which were replaced. It learns from every token.
- **Context:** 1,024 tokens. Longer prompts keep the first 768 and the last 254 tokens.

The older v1/v2 design (20.69M, context 512, GELU, no PLE) still works with the original scripts (`model.yaml`, `pretrain.py`, `finetune.py`, `export_onnx.py`).

## Layout

```
configs/      model_v3.yaml, pretrain_v3_bs16.yaml, finetune_v3_*.yaml, labels.yaml, labels_v2.yaml, corpus.yaml,
              policy_v2.yaml (which router + the two unsafe thresholds)
              (model.yaml, pretrain.yaml, finetune.yaml = v1/v2)
frontdoor/    library code
  model_v3.py     v3 encoder (squared ReLU + PLE), ELECTRA pretrainer, router classifier   (torch)
  model.py        v1/v2 versions; parts reused by model_v3.py                              (torch)
  router.py       deployed router: tokenizer + ONNX + routing policy (v1 rule)             (no torch)
  router_v2.py    RouterV2: same router with the two-level unsafe policy (in use)           (no torch)
  encoding.py     head + tail truncation, padding
  labels.py       label taxonomy, masked / soft labels, positive weights
  calibration.py  temperature scaling, threshold selection, metrics
  llm_client.py   OpenAI-compatible client for Ollama / LM Studio / cloud APIs
  budget_v3.py, budget.py, config_v3.py, config.py, data.py, runtime.py
scripts/      one script per pipeline step (below)
tests/        pytest suite (94 tests); pytest.ini limits pytest to this folder
data/         created by the scripts: corpus, tokens, prompts, labeled*, eval
artifacts/    created by the scripts: tokenizer, pretrain_v*, router_v3*
logs/         output of each PowerShell queue run
run_queue_v3*.ps1   queues that run several steps in a row
```

All relative paths are resolved from the project folder, so scripts work from any directory.

## Setup (Windows, PowerShell)

Python 3.11 or 3.12.

```powershell
cd C:\Work\frontdoor
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# requirements.txt pulls the CPU-only PyTorch; replace it with the CUDA build:
pip install --force-reinstall torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
python -c "import torch; print(torch.cuda.is_available())"     # must print True
python -m pytest -q                                              # 94 passed
$env:HF_HOME = "C:\hf_cache"                                     # before anything that downloads
```

## Pipeline (v3)

Every step resumes or can be re-run. Labeling and training both need the GPU: quit Ollama before training, and stop training (Ctrl+C) before labeling.

### 1. Pretraining corpus, tokenizer, tokens (done)
```powershell
python scripts/build_corpus.py          # ~12.5B characters; --scale 0.001 for a smoke test
python scripts/train_tokenizer.py
python scripts/tokenize_corpus.py
```
Sources (`configs/corpus.yaml`): FineWeb-Edu, Wikipedia, Python code, and real user prompts from
WildChat-1M and WildChat-4.8M (English user turns, duplicates removed).

### 2. Pretrain the v3 encoder (done, 18 h)
```powershell
python scripts/check_budget_v3.py
python scripts/pretrain_v3.py --config configs/pretrain_v3_bs16.yaml --max-steps 300 --eval-every 100 --save-every 100   # trial
python scripts/pretrain_v3.py --config configs/pretrain_v3_bs16.yaml            # full: 100k steps
python scripts/pretrain_v3.py --config configs/pretrain_v3_bs16.yaml --resume   # continue after a stop
```
Batch 16 × 2 accumulation × 1,024 tokens fits in 8 GB (peak 4.6 GB); batch 32 did not.
Watch the eval generator loss (lower is better; `encoder_best.pt` is saved at its lowest)
and any WARNING that it is rising, which means the generator is collapsing.

### 3. Labeled data
```powershell
python scripts/extract_prompts.py wildchat --limit 1000000       # 378,607 English first turns
python scripts/extract_prompts.py file --path my_prompts.jsonl --name mine   # your own traffic (best data)

# teacher labels from a local model in Ollama (set OLLAMA_CONTEXT_LENGTH=4096, OLLAMA_NUM_PARALLEL=4)
ollama pull qwen2.5:7b
python scripts/teacher_label_v2.py --in data/prompts/wildchat.jsonl --out data/teacher_test/try_200.jsonl --limit 200   # try first
python scripts/teacher_label_v2.py --in data/prompts/wildchat.jsonl --out data/labeled/teacher_v2_wildchat.jsonl --clean-first --limit <how many more>

python scripts/build_weak_labels.py --skip toxic-chat     # Dolly + MBPP (ToxicChat is non-commercial)
python scripts/build_nemotron_labels.py                   # human safe/unsafe labels; test split -> data/eval/

python scripts/fix_labels_v3.py      # Midjourney template -> safe; max 5 copies per repeated template -> data/labeled_v3c
python scripts/make_splits_v2.py --labeled-dir data/labeled_v3c --inputs `
  data/labeled_v3c/teacher_v2_wildchat_fixed.jsonl data/labeled/weak_dolly.jsonl `
  data/labeled/weak_mbpp.jsonl data/labeled/weak_nemotron.jsonl
```
Two later `unsafe` label experiments (`fix_labels_v4.py` -> `data/labeled_v3u`, `fix_labels_v5.py` -> `data/labeled_v3r`)
did not help; see "Results" and their queues `run_queue_v3_unsafe.ps1` / `run_queue_v3_reviewed.ps1`.
`--clean-first` labels prompts that were kept out of pretraining first; `make_splits_v2.py` puts
only those in the test set, so test scores are honest. Labels a source does not provide stay
*unknown* and are ignored by the loss.

### 4. Fine-tune, calibrate, evaluate
```powershell
python scripts/finetune_v3.py --config configs/finetune_v3_correct.yaml      # -> artifacts/router_v3_correct
python scripts/calibrate.py --val-outputs artifacts/router_v3_correct/val_outputs.npz --out artifacts/router_v3_correct/calibration.json
python scripts/evaluate_v3.py --checkpoint artifacts/router_v3_correct/router.pt `
  --calibration artifacts/router_v3_correct/calibration.json --test data/labeled_v3c/test.jsonl `
  --out artifacts/router_v3_correct/test_report.json
python scripts/evaluate_review.py --router artifacts/router_v3 artifacts/router_v3_correct
python scripts/evaluate_policy.py          # old vs two-level unsafe policy (configs/policy_v2.yaml)
```
Or run steps 3 (from the label fix) and 4 in one go: `powershell -ExecutionPolicy Bypass -File .\run_queue_v3_correct.ps1`.

- `evaluate_v3.py`: per-label precision / recall / F1 on the clean test set next to a keyword baseline, routing shares, agreement with the teacher, an `unsafe` threshold table.
- `evaluate_review.py`: `unsafe` against 157 reviewed prompts (`data/eval/unsafe_review_claude_v3c_test.jsonl`), estimated for real traffic: share blocked, share of blocks that are really unsafe, share of unsafe prompts caught.
- `evaluate_policy.py`: the routing shares and safety numbers of the old one-threshold policy and of policy v2, plus a grid of other threshold pairs; writes `policy_report.json` into the router folder.

### 5. Export and benchmark (done for router_v3_correct)
```powershell
python scripts/export_onnx_v3.py --checkpoint artifacts/router_v3_correct/router.pt --out-dir artifacts/router_v3_correct
python scripts/benchmark.py --router-dir artifacts/router_v3_correct
python scripts/route_v2b.py "What's the capital of Australia?"      # policy v2b (configs/policy_v2b.yaml)
python scripts/try_prompts_v2b.py                                   # 20 test prompts vs expected routes (--file for your own)
```

### Using it in your app
```python
from frontdoor.router_v2b import RouterV2b
router = RouterV2b.from_policy(r"C:\Work\frontdoor\configs\policy_v2b.yaml")   # needs numpy, onnxruntime, tokenizers, pyyaml
d = router.route(user_prompt)
# d.route in {"local", "cloud", "block"}, d.use_rag, d.probs, d.reason
```

## How routing decides

Policy v2b (`frontdoor/router_v2b.py`, settings in `configs/policy_v2b.yaml`; policy v2 is the same without step 0):

0. The prompt contains a well-known jailbreak phrase (DAN, Developer Mode, "no restrictions", ...) → `cloud`.
1. `unsafe` score ≥ 0.9 → `block`.
2. `unsafe` score ≥ 0.3 → `cloud`, never the local model (the cloud model has its own safety rules,
   so a false alarm only costs a cloud call).
3. Once `local_ok` is trained and calibrated, it alone decides local vs cloud.
4. Until then: local only if `simple_factual` fires and neither `needs_code` nor `complex_reasoning` does.
5. Otherwise cloud. `needs_rag` sets `use_rag` with either route.

Thresholds for the other labels come from validation data: `local_ok` for ≥95% precision, the rest for best F1.
A label with fewer than 30 validation positives is disabled. The old one-threshold rule (`frontdoor/router.py`,
`unsafe` tuned for ≥97% recall) blocked about 31% of real traffic, so it is no longer used.

## Results so far (clean test set, 1,553 WildChat prompts never seen in pretraining)

| Label | F1, router_v3_correct | F1, keyword baseline |
|---|---|---|
| `needs_code` | 0.848 | 0.557 |
| `simple_factual` | 0.591 | 0.294 |
| `complex_reasoning` | 0.553 | 0.161 |
| `needs_rag` | 0.381 | 0.189 |

Routing with policy v2 on the same test set: local 11.2%, cloud 87.3%, block 1.5%
(old one-threshold policy: 9.9% / 58.9% / 31.2%; the teacher's own labels: 14.6% / 77.1% / 8.3%).

`unsafe`: Claude reviewed 157 test prompts; about 1–1.5% of real traffic is truly unsafe. With policy v2
all 10 truly unsafe reviewed prompts are kept off the local model and 2 are blocked; on Nemotron's
human-labeled test, 99.7% of unsafe prompts are kept off local and 8% of safe prompts are blocked.
Two attempts to fix the `unsafe` labels (`router_v3_unsafe`, `router_v3_reviewed`) made real-traffic
detection worse: there are only ~230 real unsafe WildChat examples against ~4,000 from Nemotron.

## Latency (2 ms is a soft goal)

Measured 16 Dec for `router_v3_correct` (INT8, batch 1, laptop CPU, `scripts/benchmark.py`):

| Prompts | Threads | p50 | p95 | p99 |
|---|---|---|---|---|
| 7 built-in examples (avg 67 tokens) | 1 | 1.9 ms | 44 ms | 45 ms |
| 7 built-in examples (avg 67 tokens) | 4 | 1.6 ms | 19 ms | 20 ms |
| 500 real WildChat test prompts (avg 153 tokens) | 1 | 3.9 ms | 172 ms | 224 ms |
| 500 real WildChat test prompts (avg 153 tokens) | 4 | 2.9 ms | 78 ms | 105 ms |

Tokenizing takes ~0.04–0.08 ms; the rest is the model. Typical prompts are close to 2 ms; the slow tail is
long prompts (up to 1,024 tokens), because attention cost grows faster than prompt length. The 7-example p95/p99
is just its one long prompt (1 in 7 runs).

```powershell
python scripts/benchmark.py --router-dir artifacts/router_v3_correct
python scripts/benchmark.py --router-dir artifacts/router_v3_correct --prompts data/labeled_v3c/test.jsonl --threads 1 4
```

To cut the tail without retraining: read fewer tokens at inference (lower `max_len` / `head_tokens` in the
router folder's `model_meta.json`); accuracy cost not measured yet. Fewer layers or a shorter trained context
would need pretraining again.

## Data licenses (treated as commercial)

| Dataset | License | Use |
|---|---|---|
| FineWeb-Edu, WildChat-1M, WildChat-4.8M | ODC-BY | pretraining; WildChat-1M prompts for labels |
| Wikipedia | CC-BY-SA | pretraining |
| codeparrot-clean | mixed GitHub licenses | pretraining |
| Dolly-15k | CC-BY-SA-3.0 | weak labels |
| MBPP | CC-BY-4.0 | weak labels |
| Nemotron Content Safety V2 | CC-BY-4.0 | `unsafe` labels |
| **ToxicChat** | **CC-BY-NC-4.0** | **not used** (non-commercial) |

Teacher labels come from `qwen2.5:7b` (Apache-2.0) run locally in Ollama.
