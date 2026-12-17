# ==================================================================================================
# One end-to-end test on a tiny model: tokenizer -> pretraining steps -> classifier -> ONNX ->
# Router. If it passes, all the pieces of the pipeline fit together.
# Not imported by any project file; pytest finds it because its name starts with test_.
# ==================================================================================================
"""End-to-end smoke test on a tiny model: tokenizer -> pretrain step -> classifier -> ONNX -> Router.

Needs torch, tokenizers, onnx and onnxruntime; skipped otherwise. Takes ~10-30 s on a CPU.
"""

import inspect
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
tokenizers = pytest.importorskip("tokenizers")
pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from frontdoor.config import ModelConfig  # noqa: E402
from frontdoor.encoding import SPECIAL_TOKENS, TextEncoder  # noqa: E402
from frontdoor.model import ElectraPretrainer, RouterClassifier  # noqa: E402
from frontdoor.router import Router  # noqa: E402

TEXTS = [
    "What is the capital of France?", "def add(a, b): return a + b",
    "What's the weather in Lahore today?", "Write a python function to sort a list",
    "Explain how transformers work step by step", "hello there", "Who wrote Hamlet?",
] * 30


# ---- make_tokenizer() --------------------------------------------------------------------------------
# What it does: Helper: trains a tiny byte-level BPE tokenizer (400 tokens) on the example texts, with the
#   5 special tokens at ids 0-4, and saves it.
# Used: used by test_end_to_end
def make_tokenizer(path):
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, min_frequency=1, special_tokens=SPECIAL_TOKENS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(TEXTS, trainer=trainer)
    tok.save(str(path))
    return tok


# ---- test_end_to_end() -------------------------------------------------------------------------------
# What it checks: The whole pipeline in miniature: train tokenizer -> 3 ELECTRA steps -> copy the encoder into a
#   classifier -> export ONNX (scores must match PyTorch) -> load with Router -> route a prompt.
# Tests: tokenizer, model.py, ONNX export, router.Router
def test_end_to_end(tmp_path):
    torch.manual_seed(0)
    tok_path = tmp_path / "tokenizer.json"
    tok = make_tokenizer(tok_path)
    assert [tok.token_to_id(t) for t in SPECIAL_TOKENS] == [0, 1, 2, 3, 4]

    cfg = ModelConfig(vocab_size=512, hidden=32, layers=2, heads=4, ffn=64, max_len=32,
                      gen_layers=1, gen_heads=4, gen_ffn=32)
    enc = TextEncoder.from_file(tok_path, cfg.max_len, 20, cfg.special_ids)

    # a few pretraining steps
    pre = ElectraPretrainer(cfg)
    opt = torch.optim.AdamW(pre.parameters(), lr=1e-3)
    seqs = [s for s in enc.encode_many(TEXTS) if len(s) >= 6][:16]
    width = min(len(s) for s in seqs)
    ids = torch.tensor([s[:width - 1] + [cfg.sep_id] for s in seqs])
    for _ in range(3):
        out = pre(ids, torch.ones_like(ids), 0.15, 50.0)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()

    # classifier initialised from the pretrained encoder
    labels = ["simple_factual", "needs_code", "needs_rag", "complex_reasoning", "unsafe", "local_ok"]
    clf = RouterClassifier(cfg, len(labels))
    clf.encoder.load_state_dict(pre.discriminator.state_dict())
    clf.eval()
    clf.encoder.set_sdpa(False)

    onnx_path = tmp_path / "router.onnx"
    dummy = torch.ones(1, 8, dtype=torch.long)
    kwargs = dict(input_names=["input_ids", "attention_mask"], output_names=["logits"],
                  dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                "logits": {0: "batch"}}, opset_version=17)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(clf, (dummy, torch.ones_like(dummy)), str(onnx_path), **kwargs)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for text in ["hi", "What is the capital of France?", "x " * 200]:
        x = np.asarray([enc.encode(text)], dtype=np.int64)
        ref = clf(torch.from_numpy(x), torch.ones(x.shape, dtype=torch.long)).detach().numpy()
        got = sess.run(["logits"], {"input_ids": x, "attention_mask": np.ones_like(x)})[0]
        assert np.abs(ref - got).max() < 1e-4
        assert x.shape[1] <= cfg.max_len

    # the deployed Router loads the same files and returns a decision
    (tmp_path / "model_meta.json").write_text(json.dumps(
        {"labels": labels, "max_len": cfg.max_len, "head_tokens": 20, "special_ids": cfg.special_ids}))
    cal = {n: {"ready": True, "threshold": 0.5, "temperature": 1.0} for n in labels}
    (tmp_path / "calibration.json").write_text(json.dumps({"labels": cal, "routing": {"unsafe_action": "block"}}))
    router = Router(onnx_path, tok_path, tmp_path / "calibration.json", tmp_path / "model_meta.json")
    d = router.route("What is the capital of France?")
    assert d.route in {"local", "cloud", "block"}
    assert set(d.probs) == set(labels)
