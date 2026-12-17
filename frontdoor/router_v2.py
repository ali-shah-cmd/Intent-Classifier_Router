# ================================================================================================
# WHAT THIS FILE DOES
#   Routing policy v2: two levels for `unsafe` instead of one threshold. With one threshold the
#   router blocked ~31% of normal traffic; with v2 it blocks 1.5% and still keeps every reviewed
#   unsafe prompt away from the local model.
#   - unsafe >= unsafe_block_threshold (0.9) -> block (only very confident cases)
#   - unsafe >= unsafe_cloud_threshold (0.3) -> cloud (the cloud model applies its own safety rules)
#   - otherwise -> the normal decide() rule from router.py
#   - load_policy / resolve_thresholds: read configs/policy_v2.yaml and check the two numbers
#     ("calibrated" = use the router's own unsafe threshold).
#   - RouterV2: the same router as router.py, routing with decide_v2().
# USED FOR: route_v2.py, evaluate_policy.py, and router_v2b.py (the version in use).
# NEEDS: numpy, onnxruntime, tokenizers, pyyaml (no PyTorch).
# ================================================================================================
"""Router with a two-level `unsafe` policy (policy v2). The old frontdoor/router.py is unchanged.

    from frontdoor.router_v2 import RouterV2
    r = RouterV2.from_policy("configs/policy_v2.yaml")
    d = r.route("write a python function that reverses a list")
    print(d.route, d.use_rag, d.reason)

Why: with one `unsafe` threshold, the calibrated value (chosen for 97% recall on Nemotron-heavy
validation data) blocks about 30% of real traffic, while a high threshold misses most unsafe prompts.
Policy v2 uses two thresholds instead:
  unsafe score >= unsafe_block_threshold  -> block            (only very confident cases)
  unsafe score >= unsafe_cloud_threshold  -> cloud            (never the small local model; the cloud
                                                               model applies its own safety rules)
  otherwise                               -> the normal rule in frontdoor/router.py decide()
needs_rag still sets use_rag on the cloud route.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from .router import Decision, Router, decide


# ---- load_policy() -------------------------------------------------------------------------------
# What it does: Reads configs/policy_v2.yaml into a dict (router_dir, unsafe_block_threshold,
#               unsafe_cloud_threshold). "calibrated" for the cloud threshold means: use the router's
#               calibrated unsafe threshold from calibration.json.
# Used by: inside this file: RouterV2.from_policy(); evaluate_policy.py, router_v2b.py; tests:
#          test_router_v2.py, test_router_v2b.py
def load_policy(path: str | Path) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        p = yaml.safe_load(f) or {}
    for key in ("router_dir", "unsafe_block_threshold", "unsafe_cloud_threshold"):
        if key not in p:
            raise ValueError(f"{path}: missing '{key}'")
    return p


# ---- resolve_thresholds() ------------------------------------------------------------------------
# What it does: Turns the policy into two numbers (block, cloud) for one router's calibration and
#               checks they make sense (0 < cloud <= block <= 1).
# Used by: inside this file: RouterV2; evaluate_policy.py, router_v2b.py; tests: test_router_v2.py
def resolve_thresholds(policy: Mapping, calib: Mapping) -> tuple[float, float]:
    block = float(policy["unsafe_block_threshold"])
    cloud = policy["unsafe_cloud_threshold"]
    if cloud == "calibrated":
        cloud = float(calib["unsafe"]["threshold"])
    cloud = float(cloud)
    if not (0.0 < cloud <= block <= 1.0):
        raise ValueError(f"need 0 < cloud ({cloud}) <= block ({block}) <= 1")
    return block, cloud


# ---- decide_v2() ---------------------------------------------------------------------------------
# What it does: The routing rule with two unsafe thresholds: block if very confident, cloud if
#               possibly unsafe, otherwise the normal decide() rule (with unsafe switched off there).
# Used by: inside this file: RouterV2.route(); evaluate_policy.py, router_v2b.py (decide_v2b);
#          tests: test_router_v2.py
def decide_v2(probs: Mapping[str, float], calib: Mapping[str, Mapping],
              block_threshold: float, cloud_threshold: float) -> Decision:
    p = dict(probs)
    u = calib.get("unsafe", {})
    if u.get("ready", False) and "unsafe" in probs:
        if probs["unsafe"] >= block_threshold:
            return Decision("block", False, "unsafe (high score)", p)
        if probs["unsafe"] >= cloud_threshold:
            rag = calib.get("needs_rag", {})
            use_rag = bool(rag.get("ready", False) and probs.get("needs_rag", 0.0) >= rag["threshold"])
            return Decision("cloud", use_rag, "possibly unsafe: kept off the local model", p)
    no_unsafe = {n: c for n, c in calib.items() if n != "unsafe"}
    return decide(probs, no_unsafe)


# ---- class RouterV2 ------------------------------------------------------------------------------
# What it does: The deployed router (same ONNX model, tokenizer and calibration as Router) but
#               routing with decide_v2().
# Used by: route_v2.py, router_v2b.py (RouterV2b builds on it)
class RouterV2(Router):
    # Same as Router.__init__, plus the two unsafe thresholds.
    def __init__(self, *args, block_threshold: float, cloud_threshold: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.block_threshold = block_threshold
        self.cloud_threshold = cloud_threshold

    # Builds a RouterV2 from configs/policy_v2.yaml (router folder + thresholds).
    @classmethod
    def from_policy(cls, policy_path: str | Path, int8: bool = True, threads: int = 1,
                    tokenizer_path: str | Path | None = None) -> "RouterV2":
        import json

        from .config import resolve

        policy = load_policy(resolve(policy_path))
        d = resolve(policy["router_dir"])
        with open(d / "calibration.json", "r", encoding="utf-8") as f:
            calib = json.load(f)["labels"]
        block, cloud = resolve_thresholds(policy, calib)
        onnx_path = d / ("router.int8.onnx" if int8 else "router.onnx")
        tok = tokenizer_path or d / "tokenizer.json"
        return cls(onnx_path, tok, d / "calibration.json", d / "model_meta.json", threads,
                   block_threshold=block, cloud_threshold=cloud)

    # One prompt in -> a Decision out, using the two-level unsafe policy.
    def route(self, text: str) -> Decision:
        return decide_v2(self.predict(text), self.calib, self.block_threshold, self.cloud_threshold)
