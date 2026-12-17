# ================================================================================================
# WHAT THIS FILE DOES
#   The same parameter counting as budget.py, for the v3 design. It reuses budget.py's formulas and
#   adds the per-layer embeddings (PLE): one table of 16,384 tokens x 8 layers x 32 numbers, plus a
#   small LayerNorm, gate and up layer in each block. With configs/model_v3.yaml the deployed router
#   has exactly 25,281,286 parameters (limit 30M). The generator used in pretraining is not counted
#   in the deployed size because it is thrown away afterwards.
# USED FOR: scripts/check_budget_v3.py (prints the table), pretrain_v3.py, finetune_v3.py/v3b.py.
#   tests/test_model_v3.py checks the numbers against the real PyTorch model.
# ================================================================================================
"""Exact parameter counts for the v3 design (mirrors frontdoor/model_v3.py).

frontdoor/budget.py is unchanged; this reuses its formulas and adds PLE.
tests/test_model_v3.py checks these numbers against the real torch modules.
"""

from __future__ import annotations

from . import budget
from .budget import layer_norm, linear
from .config_v3 import ModelConfigV3


# ---- ple() ---------------------------------------------------------------------------------------
# What it does: Parameter count of the per-layer embeddings: the table (16,384 x 8 x 32) plus each
#               layer's small LayerNorm, gate and up layers.
# Used by: pretrain_v3.py; inside this file: breakdown(), encoder(), pretrainer()
def ple(cfg: ModelConfigV3, n_layers: int | None = None) -> int:
    """PLE table (vocab x layers*ple_dim) + per layer: LayerNorm, gate (d->p) and up (p->d), no biases."""
    if cfg.ple_dim == 0:
        return 0
    n = cfg.layers if n_layers is None else n_layers
    d, p = cfg.hidden, cfg.ple_dim
    return cfg.vocab_size * n * p + n * (layer_norm(d) + d * p + p * d)


# ---- encoder() -----------------------------------------------------------------------------------
# What it does: Parameter count of the v3 encoder (v1 encoder + PLE; squared ReLU adds nothing).
# Used by: pretrain_v3.py; inside this file: classifier(); tests: test_model_v3.py
def encoder(cfg: ModelConfigV3) -> int:
    """The kept encoder (discriminator): v1 encoder + PLE. ReLU^2 has no parameters."""
    return budget.encoder(cfg) + ple(cfg)


# ---- classifier() --------------------------------------------------------------------------------
# What it does: Parameter count of the deployed v3 router (25,281,286 with model_v3.yaml).
# Used by: finetune_v3.py, finetune_v3b.py; inside this file: breakdown(); tests: test_model_v3.py
def classifier(cfg: ModelConfigV3, num_labels: int) -> int:
    return encoder(cfg) + linear(cfg.hidden, num_labels)


# ---- pretrainer() --------------------------------------------------------------------------------
# What it does: Parameter count of everything used during v3 pretraining.
# Used by: inside this file: breakdown(); tests: test_model_v3.py
def pretrainer(cfg: ModelConfigV3) -> int:
    """Generator has no PLE (it is thrown away after pretraining) and shares the token embeddings."""
    return budget.pretrainer(cfg) + ple(cfg)


# ---- breakdown() ---------------------------------------------------------------------------------
# What it does: All v3 counts in one dictionary, for printing.
# Used by: check_budget_v3.py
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


# ---- approx_flops_per_token() --------------------------------------------------------------------
# What it does: Rough maths per token for v3 (PLE adds about 1.4%).
# Used by: check_budget_v3.py
def approx_flops_per_token(cfg: ModelConfigV3) -> int:
    """Rough forward FLOPs per token: 2 x non-embedding weights (table lookups are free)."""
    return budget.approx_flops_per_token(cfg) + 2 * cfg.layers * 2 * cfg.hidden * cfg.ple_dim
