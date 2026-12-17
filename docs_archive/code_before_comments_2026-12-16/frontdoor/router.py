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


@dataclass
class Decision:
    route: str                      # "local" | "cloud" | "block"
    use_rag: bool                   # retrieve context first (works with either route)
    reason: str
    probs: dict[str, float] = field(default_factory=dict)


def decide(probs: Mapping[str, float], calib: Mapping[str, Mapping], unsafe_action: str = "block") -> Decision:
    """Turn calibrated probabilities into a routing decision.

    Order: unsafe -> block/cloud. Otherwise local vs cloud: if the outcome head
    (local_ok) is calibrated it decides alone; before you have outcome labels,
    a prompt goes local only when it looks simple and needs no code or reasoning.
    When unsure, prompts go to the cloud.
    """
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


class Router:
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

    @classmethod
    def from_dir(cls, router_dir: str | Path, int8: bool = True, threads: int = 1,
                 tokenizer_path: str | Path | None = None) -> "Router":
        d = Path(router_dir)
        onnx_path = d / ("router.int8.onnx" if int8 else "router.onnx")
        tok = tokenizer_path or d / "tokenizer.json"
        return cls(onnx_path, tok, d / "calibration.json", d / "model_meta.json", threads)

    def logits(self, text: str) -> np.ndarray:
        ids = self.encoder.encode(text)
        x = np.asarray([ids], dtype=np.int64)
        m = np.ones_like(x)
        return self.session.run(["logits"], {"input_ids": x, "attention_mask": m})[0][0]

    def predict(self, text: str) -> dict[str, float]:
        probs = sigmoid(self.logits(text) / self.temps)
        return {n: float(p) for n, p in zip(self.labels, probs)}

    def route(self, text: str) -> Decision:
        return decide(self.predict(text), self.calib, self.unsafe_action)
