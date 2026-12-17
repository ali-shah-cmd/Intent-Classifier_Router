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


@dataclass
class ModelConfigV3(ModelConfig):
    activation: str = "relu2"
    ple_dim: int = 32

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}, got {self.activation!r}")
        if self.ple_dim < 0:
            raise ValueError("ple_dim must be >= 0 (0 turns PLE off)")
