"""Exact parameter counting without torch.

The formulas mirror frontdoor/model.py one module at a time;
tests/test_model_torch.py checks they agree with the real torch modules.
"""

from __future__ import annotations

from .config import ModelConfig


def linear(n_in: int, n_out: int) -> int:
    return n_in * n_out + n_out


def layer_norm(d: int) -> int:
    return 2 * d


def embeddings(cfg: ModelConfig) -> int:
    # token embedding + learned position embedding + LayerNorm
    return cfg.vocab_size * cfg.hidden + cfg.max_len * cfg.hidden + layer_norm(cfg.hidden)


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


def encoder(cfg: ModelConfig, n_layers: int | None = None, ffn: int | None = None,
            include_embeddings: bool = True) -> int:
    n_layers = cfg.layers if n_layers is None else n_layers
    ffn = cfg.ffn if ffn is None else ffn
    total = n_layers * block(cfg.hidden, ffn) + layer_norm(cfg.hidden)  # + final norm
    if include_embeddings:
        total += embeddings(cfg)
    return total


def classifier(cfg: ModelConfig, num_labels: int) -> int:
    """Deployed router: encoder + linear head on the mean-pooled output."""
    return encoder(cfg) + linear(cfg.hidden, num_labels)


def pretrainer(cfg: ModelConfig) -> int:
    """ELECTRA pretraining model (embeddings counted once, they are shared)."""
    d = cfg.hidden
    disc = encoder(cfg)
    gen = encoder(cfg, n_layers=cfg.gen_layers, ffn=cfg.gen_ffn, include_embeddings=False)
    gen_head = linear(d, d) + layer_norm(d) + cfg.vocab_size  # output bias; weights tied to embeddings
    disc_head = linear(d, d) + linear(d, 1)
    return disc + gen + gen_head + disc_head


def breakdown(cfg: ModelConfig, num_labels: int) -> dict[str, int]:
    return {
        "embeddings": embeddings(cfg),
        "encoder_blocks": cfg.layers * block(cfg.hidden, cfg.ffn),
        "final_norm": layer_norm(cfg.hidden),
        "head": linear(cfg.hidden, num_labels),
        "total_deployed": classifier(cfg, num_labels),
        "pretraining_only_total": pretrainer(cfg),
    }


def approx_flops_per_token(cfg: ModelConfig) -> int:
    """Rough forward FLOPs per token (2 * non-embedding weights)."""
    return 2 * cfg.layers * block(cfg.hidden, cfg.ffn)
