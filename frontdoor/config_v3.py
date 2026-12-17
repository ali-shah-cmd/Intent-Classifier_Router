# ================================================================================================
# WHAT THIS FILE DOES
#   The v3 "spec sheet": everything in config.py's ModelConfig plus two v3 settings:
#   - activation: "relu2" (squared ReLU, used by v3) or "gelu" (used by v1/v2)
#   - ple_dim: size of the per-layer embeddings (32 in v3; 0 switches them off)
#   It runs all of ModelConfig's checks, then checks these two. Written as a new file so config.py
#   stays unchanged for the older v1/v2 scripts.
# USED FOR: every _v3 script (pretrain_v3, finetune_v3/v3b, export_onnx_v3, evaluate_v3, ...),
#   model_v3.py and budget_v3.py. Settings come from configs/model_v3.yaml.
# NEEDS: no PyTorch.
# ================================================================================================
"""Model config for the v3 design (torch-free). frontdoor/config.py is unchanged.

v3 = the v1/v2 encoder plus two changes:
  activation  "relu2" (squared ReLU, relu(x)**2) in the feed-forward layers instead of GELU
  ple_dim     per-layer embeddings (PLE): every encoder layer gets its own small
              per-token vector of this size (0 = off)
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import ModelConfig

ACTIVATIONS = ("gelu", "relu2")


# ---- class ModelConfigV3 -------------------------------------------------------------------------
# What it does: The v3 model settings: everything in ModelConfig plus 'activation' (relu2 or gelu)
#               and 'ple_dim' (size of the per-layer embeddings, 0 = off).
# Used by: budget_v3.py, check_budget_v3.py, evaluate_review.py, evaluate_v3.py, export_onnx_v3.py,
#          finetune_v3.py, finetune_v3b.py, model_v3.py, pretrain_v3.py; tests: test_model_v3.py
@dataclass
class ModelConfigV3(ModelConfig):
    activation: str = "relu2"
    ple_dim: int = 32

    # Runs the normal checks, then also checks the activation name and that ple_dim is not negative.
    def __post_init__(self) -> None:
        super().__post_init__()
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}, got {self.activation!r}")
        if self.ple_dim < 0:
            raise ValueError("ple_dim must be >= 0 (0 turns PLE off)")
