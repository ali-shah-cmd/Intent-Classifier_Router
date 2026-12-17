# ================================================================================================
# WHAT THIS FILE DOES
#   Counts the parameters (learned numbers) of the v1/v2 model with plain arithmetic, without
#   building the model or needing PyTorch. Each function counts one part (a linear layer, the
#   embedding tables, one transformer block, the whole encoder, the deployed classifier, everything
#   used in pretraining) and breakdown() puts them in one table.
# WHY: to check the hard 30M-parameter limit instantly, and to try design changes on paper.
#   tests/test_model_torch.py checks these numbers equal what PyTorch counts on the real model.
# USED FOR: scripts/check_budget.py, pretrain.py, finetune.py; budget_v3.py reuses these formulas.
# ================================================================================================
"""Exact parameter counting without torch.

The formulas mirror frontdoor/model.py one module at a time;
tests/test_model_torch.py checks they agree with the real torch modules.
"""

from __future__ import annotations

from .config import ModelConfig


# ---- linear() ------------------------------------------------------------------------------------
# What it does: Parameter count of a linear layer (weights + bias).
# Used by: budget_v3.py; inside this file: block(), breakdown(), classifier(), pretrainer()
def linear(n_in: int, n_out: int) -> int:
    return n_in * n_out + n_out


# ---- layer_norm() --------------------------------------------------------------------------------
# What it does: Parameter count of a LayerNorm (scale + shift).
# Used by: budget_v3.py; inside this file: block(), breakdown(), embeddings(), encoder(),
#          pretrainer()
def layer_norm(d: int) -> int:
    return 2 * d


# ---- embeddings() --------------------------------------------------------------------------------
# What it does: Parameter count of the token + position tables and their LayerNorm.
# Used by: budget_v3.py; inside this file: breakdown(), encoder(); tests: test_budget.py
def embeddings(cfg: ModelConfig) -> int:
    # token embedding + learned position embedding + LayerNorm
    return cfg.vocab_size * cfg.hidden + cfg.max_len * cfg.hidden + layer_norm(cfg.hidden)


# ---- block() -------------------------------------------------------------------------------------
# What it does: Parameter count of one transformer layer.
# Used by: budget_v3.py; inside this file: approx_flops_per_token(), breakdown(), encoder(); tests:
#          test_budget.py
def block(d: int, ffn: int) -> int:
    # pre-LN transformer block: ln1, qkv, out-proj, ln2, fc1, fc2
    return (
        layer_norm(d)
        + linear(d, 3 * d)
        + linear(d, d)
        + layer_norm(d)
        + linear(d, ffn)
        + linear(ffn, d)
    )


# ---- encoder() -----------------------------------------------------------------------------------
# What it does: Parameter count of the whole v1/v2 encoder.
# Used by: budget_v3.py, pretrain.py; inside this file: classifier(), pretrainer(); tests:
#          test_model_torch.py
def encoder(cfg: ModelConfig, n_layers: int | None = None, ffn: int | None = None,
            include_embeddings: bool = True) -> int:
    n_layers = cfg.layers if n_layers is None else n_layers
    ffn = cfg.ffn if ffn is None else ffn
    total = n_layers * block(cfg.hidden, ffn) + layer_norm(cfg.hidden)  # + final norm
    if include_embeddings:
        total += embeddings(cfg)
    return total


# ---- classifier() --------------------------------------------------------------------------------
# What it does: Parameter count of the deployed v1/v2 router (encoder + label head).
# Used by: finetune.py, latency_probe.py; inside this file: breakdown(); tests: test_budget.py,
#          test_model_torch.py
def classifier(cfg: ModelConfig, num_labels: int) -> int:
    """Deployed router: encoder + linear head on the mean-pooled output."""
    return encoder(cfg) + linear(cfg.hidden, num_labels)


# ---- pretrainer() --------------------------------------------------------------------------------
# What it does: Parameter count of everything used during pretraining (discriminator + generator +
#               heads).
# Used by: budget_v3.py; inside this file: breakdown(); tests: test_model_torch.py
def pretrainer(cfg: ModelConfig) -> int:
    """ELECTRA pretraining model (embeddings counted once, they are shared)."""
    d = cfg.hidden
    disc = encoder(cfg)
    gen = encoder(cfg, n_layers=cfg.gen_layers, ffn=cfg.gen_ffn, include_embeddings=False)
    gen_head = linear(d, d) + layer_norm(d) + cfg.vocab_size  # output bias; weights tied to embeddings
    disc_head = linear(d, d) + linear(d, 1)
    return disc + gen + gen_head + disc_head


# ---- breakdown() ---------------------------------------------------------------------------------
# What it does: All the counts above in one dictionary, for printing.
# Used by: check_budget.py
def breakdown(cfg: ModelConfig, num_labels: int) -> dict[str, int]:
    return {
        "embeddings": embeddings(cfg),
        "encoder_blocks": cfg.layers * block(cfg.hidden, cfg.ffn),
        "final_norm": layer_norm(cfg.hidden),
        "head": linear(cfg.hidden, num_labels),
        "total_deployed": classifier(cfg, num_labels),
        "pretraining_only_total": pretrainer(cfg),
    }


# ---- approx_flops_per_token() --------------------------------------------------------------------
# What it does: Rough amount of maths per token (about 2 x the non-embedding weights), a speed
#               estimate.
# Used by: budget_v3.py, check_budget.py
def approx_flops_per_token(cfg: ModelConfig) -> int:
    """Rough forward FLOPs per token (2 * non-embedding weights)."""
    return 2 * cfg.layers * block(cfg.hidden, cfg.ffn)
