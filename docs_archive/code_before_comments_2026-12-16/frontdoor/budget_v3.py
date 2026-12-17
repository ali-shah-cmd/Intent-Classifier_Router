"""Exact parameter counts for the v3 design (mirrors frontdoor/model_v3.py).

frontdoor/budget.py is unchanged; this reuses its formulas and adds PLE.
tests/test_model_v3.py checks these numbers against the real torch modules.
"""

from __future__ import annotations

from . import budget
from .budget import layer_norm, linear
from .config_v3 import ModelConfigV3


def ple(cfg: ModelConfigV3, n_layers: int | None = None) -> int:
    """PLE table (vocab x layers*ple_dim) + per layer: LayerNorm, gate (d->p) and up (p->d), no biases."""
    if cfg.ple_dim == 0:
        return 0
    n = cfg.layers if n_layers is None else n_layers
    d, p = cfg.hidden, cfg.ple_dim
    return cfg.vocab_size * n * p + n * (layer_norm(d) + d * p + p * d)


def encoder(cfg: ModelConfigV3) -> int:
    """The kept encoder (discriminator): v1 encoder + PLE. ReLU^2 has no parameters."""
    return budget.encoder(cfg) + ple(cfg)


def classifier(cfg: ModelConfigV3, num_labels: int) -> int:
    return encoder(cfg) + linear(cfg.hidden, num_labels)


def pretrainer(cfg: ModelConfigV3) -> int:
    """Generator has no PLE (it is thrown away after pretraining) and shares the token embeddings."""
    return budget.pretrainer(cfg) + ple(cfg)


def breakdown(cfg: ModelConfigV3, num_labels: int) -> dict[str, int]:
    return {
        "embeddings": budget.embeddings(cfg),
        "ple_table": cfg.vocab_size * cfg.layers * cfg.ple_dim,
        "ple_per_layer_parts": ple(cfg) - cfg.vocab_size * cfg.layers * cfg.ple_dim,
        "encoder_blocks": cfg.layers * budget.block(cfg.hidden, cfg.ffn),
        "final_norm": layer_norm(cfg.hidden),
        "head": linear(cfg.hidden, num_labels),
        "total_deployed": classifier(cfg, num_labels),
        "pretraining_only_total": pretrainer(cfg),
    }


def approx_flops_per_token(cfg: ModelConfigV3) -> int:
    """Rough forward FLOPs per token: 2 x non-embedding weights (table lookups are free)."""
    return budget.approx_flops_per_token(cfg) + 2 * cfg.layers * 2 * cfg.hidden * cfg.ple_dim
