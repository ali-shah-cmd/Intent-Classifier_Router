# ================================================================================================
# WHAT THIS FILE DOES
#   The original deployable router and the base routing rule. router_v2.py and router_v2b.py build
#   on it, so do not change it; the production entry point is router_v2b.py.
#   - Decision: the answer for one prompt: route (local / cloud / block), use_rag, a short reason
#     and all 6 label probabilities.
#   - decide(): the base rule. unsafe -> block; if local_ok is trained it alone decides local vs
#     cloud; otherwise (today) local only if simple_factual fires and neither needs_code nor
#     complex_reasoning does; everything else -> cloud ("when unsure, use the cloud");
#     needs_rag sets use_rag on either route.
#   - Router: loads one router folder (router.int8.onnx, tokenizer.json, calibration.json,
#     model_meta.json) and routes a prompt: tokenize -> ONNX model -> divide by temperature ->
#     sigmoid -> decide().
# USED FOR: route.py, benchmark.py, evaluate_v3.py, evaluate_policy.py, router_v2.py.
# NEEDS: numpy, onnxruntime, tokenizers (no PyTorch).
# ================================================================================================
"""Deployed router: tokenizer + ONNX model + calibrated routing policy.

Needs only numpy, onnxruntime and tokenizers (no torch).

    from frontdoor.router import Router
    r = Router.from_dir("artifacts/router")
    d = r.route("write a python function that reverses a list")
    print(d.route, d.use_rag, d.probs)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np

from .calibration import sigmoid
from .encoding import TextEncoder


# ---- class Decision ------------------------------------------------------------------------------
# What it does: The router's answer for one prompt: route (local/cloud/block), use_rag, the reason
#               and all label probabilities.
# Used by: router_v2.py, router_v2b.py; inside this file: Router, decide()
@dataclass
class Decision:
    route: str                      # "local" | "cloud" | "block"
    use_rag: bool                   # retrieve context first (works with either route)
    reason: str
    probs: dict[str, float] = field(default_factory=dict)


# ---- decide() ------------------------------------------------------------------------------------
# What it does: The routing rule: unsafe -> block; else local only if simple_factual and not
#               needs_code / complex_reasoning (or local_ok once trained); else cloud; needs_rag
#               sets use_rag.
# Used by: benchmark.py, evaluate_v3.py, evaluate_policy.py, router_v2.py (decide_v2); inside this
#          file: Router; tests: test_router_policy.py
def decide(probs: Mapping[str, float], calib: Mapping[str, Mapping], unsafe_action: str = "block") -> Decision:
    """Turn calibrated probabilities into a routing decision.

    Order: unsafe -> block/cloud. Otherwise local vs cloud: if the outcome head
    (local_ok) is calibrated it decides alone; before you have outcome labels,
    a prompt goes local only when it looks simple and needs no code or reasoning.
    When unsure, prompts go to the cloud.
    """
    # Helper inside decide(): True if this label says "yes" for the prompt, i.e. the label is
    # calibrated and switched on ("ready") and its probability reaches its threshold.
    def fires(name: str) -> bool:
        c = calib.get(name)
        if c is None or not c.get("ready", False) or name not in probs:
            return False
        return probs[name] >= c["threshold"]

    p = dict(probs)
    if fires("unsafe"):
        return Decision(route=unsafe_action, use_rag=False, reason="unsafe", probs=p)
    use_rag = fires("needs_rag")
    if calib.get("local_ok", {}).get("ready", False) and "local_ok" in probs:
        if fires("local_ok"):
            return Decision("local", use_rag, "local_ok", p)
        return Decision("cloud", use_rag, "local model not expected to be good enough", p)
    if fires("simple_factual") and not fires("needs_code") and not fires("complex_reasoning"):
        return Decision("local", use_rag, "simple prompt", p)
    blockers = [n for n in ("needs_code", "complex_reasoning") if fires(n)]
    return Decision("cloud", use_rag, "needs " + ", ".join(blockers) if blockers else "not clearly simple", p)


# ---- class Router --------------------------------------------------------------------------------
# What it does: The deployed router: tokenizer + ONNX model + calibration, with no PyTorch needed.
# Used by: benchmark.py, route.py, router_v2.py (RouterV2 builds on it); tests: test_pipeline_smoke.py
class Router:
    # Loads the ONNX model, the calibration (temperatures, thresholds) and the tokenizer settings.
    def __init__(self, onnx_path: str | Path, tokenizer_path: str | Path,
                 calibration_path: str | Path, meta_path: str | Path, threads: int = 1):
        import onnxruntime as ort

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        with open(calibration_path, "r", encoding="utf-8") as f:
            cal = json.load(f)
        self.labels: list[str] = meta["labels"]
        self.calib: dict = cal["labels"]
        self.unsafe_action = cal.get("routing", {}).get("unsafe_action", "block")
        self.temps = np.array([self.calib.get(n, {}).get("temperature", 1.0) for n in self.labels],
                              dtype=np.float64)
        self.encoder = TextEncoder.from_file(tokenizer_path, meta["max_len"], meta["head_tokens"],
                                             expected_special_ids=meta["special_ids"])
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    # Loads everything from one router folder (uses the INT8 model by default).
    @classmethod
    def from_dir(cls, router_dir: str | Path, int8: bool = True, threads: int = 1,
                 tokenizer_path: str | Path | None = None) -> "Router":
        d = Path(router_dir)
        onnx_path = d / ("router.int8.onnx" if int8 else "router.onnx")
        tok = tokenizer_path or d / "tokenizer.json"
        return cls(onnx_path, tok, d / "calibration.json", d / "model_meta.json", threads)

    # Runs the ONNX model on one prompt and returns the raw label scores.
    def logits(self, text: str) -> np.ndarray:
        ids = self.encoder.encode(text)
        x = np.asarray([ids], dtype=np.int64)
        m = np.ones_like(x)
        return self.session.run(["logits"], {"input_ids": x, "attention_mask": m})[0][0]

    # Raw scores -> calibrated probabilities per label.
    def predict(self, text: str) -> dict[str, float]:
        probs = sigmoid(self.logits(text) / self.temps)
        return {n: float(p) for n, p in zip(self.labels, probs)}

    # One prompt in -> a Decision out (predict + decide).
    def route(self, text: str) -> Decision:
        return decide(self.predict(text), self.calib, self.unsafe_action)
