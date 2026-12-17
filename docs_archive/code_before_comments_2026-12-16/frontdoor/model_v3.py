"""v3 encoder: the v1/v2 model (frontdoor/model.py, unchanged) + squared ReLU + per-layer embeddings.

Changes against frontdoor/model.py:
  * Feed-forward activation: relu(x)**2 when cfg.activation == "relu2" (GELU otherwise).
  * Per-layer embeddings (PLE), in the spirit of Gemma 3n / Gemma 4 E-models:
      - one extra table (vocab x layers*ple_dim) gives each token a small vector per layer
      - in layer i, after attention and feed-forward:
            g = gelu(W_gate(LayerNorm(x)))        # d -> ple_dim, the context decides...
            x = x + W_up(g * ple_i(token))        # ...how much of the token's note to use
    Only the kept encoder (discriminator) has PLE; the ELECTRA generator does not.
Attention, embeddings, init, mean pooling and the ELECTRA objective are reused from
frontdoor/model.py. Parameter counts match frontdoor/budget_v3.py exactly.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config_v3 import ModelConfigV3
from .model import (ElectraPretrainer, Embeddings, RouterClassifier, SelfAttention,  # noqa: F401
                    count_parameters, init_weights, linear_warmup_decay)


def activation_fn(name: str):
    if name == "relu2":
        return lambda x: F.relu(x).square()
    if name == "gelu":
        return F.gelu
    raise ValueError(f"unknown activation {name!r}")


class BlockV3(nn.Module):
    def __init__(self, hidden: int, heads: int, ffn: int, dropout: float, attn_dropout: float,
                 eps: float, activation: str, ple_dim: int = 0):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden, eps=eps)
        self.attn = SelfAttention(hidden, heads, attn_dropout, dropout)
        self.ln2 = nn.LayerNorm(hidden, eps=eps)
        self.fc1 = nn.Linear(hidden, ffn)
        self.fc2 = nn.Linear(ffn, hidden)
        self.drop = nn.Dropout(dropout)
        self.act = activation_fn(activation)
        self.ple_dim = ple_dim
        if ple_dim:
            self.ple_ln = nn.LayerNorm(hidden, eps=eps)
            self.ple_gate = nn.Linear(hidden, ple_dim, bias=False)
            self.ple_up = nn.Linear(ple_dim, hidden, bias=False)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor,
                ple_vec: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), key_mask)
        x = x + self.drop(self.fc2(self.act(self.fc1(self.ln2(x)))))
        if self.ple_dim:
            gate = F.gelu(self.ple_gate(self.ple_ln(x)))
            x = x + self.drop(self.ple_up(gate * ple_vec))
        return x


class EncoderV3(nn.Module):
    def __init__(self, cfg: ModelConfigV3, layers: int | None = None, heads: int | None = None,
                 ffn: int | None = None, embeddings: Embeddings | None = None, use_ple: bool = True):
        super().__init__()
        self.cfg = cfg
        self.embeddings = embeddings if embeddings is not None else Embeddings(cfg)
        n_layers = cfg.layers if layers is None else layers
        self.ple_dim = cfg.ple_dim if use_ple else 0
        if self.ple_dim:
            self.ple_table = nn.Embedding(cfg.vocab_size, n_layers * self.ple_dim, padding_idx=cfg.pad_id)
        self.blocks = nn.ModuleList(
            BlockV3(cfg.hidden, heads or cfg.heads, ffn or cfg.ffn, cfg.dropout, cfg.attn_dropout,
                    cfg.layer_norm_eps, cfg.activation, self.ple_dim)
            for _ in range(n_layers)
        )
        self.final_norm = nn.LayerNorm(cfg.hidden, eps=cfg.layer_norm_eps)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        key_mask = attention_mask.bool()
        x = self.embeddings(input_ids)
        ple = None
        if self.ple_dim:
            b, t = input_ids.shape
            ple = self.ple_table(input_ids).view(b, t, len(self.blocks), self.ple_dim)
        for i, blk in enumerate(self.blocks):
            x = blk(x, key_mask, ple[:, :, i, :] if ple is not None else None)
        return self.final_norm(x)

    def set_sdpa(self, enabled: bool) -> None:
        for blk in self.blocks:
            blk.attn.use_sdpa = enabled


class ElectraPretrainerV3(ElectraPretrainer):
    """Same ELECTRA objective as v1/v2 (forward is inherited); v3 encoder; generator without PLE."""

    def __init__(self, cfg: ModelConfigV3):
        nn.Module.__init__(self)
        self.cfg = cfg
        d = cfg.hidden
        self.discriminator = EncoderV3(cfg)
        self.generator = EncoderV3(cfg, layers=cfg.gen_layers, heads=cfg.gen_heads, ffn=cfg.gen_ffn,
                                   embeddings=self.discriminator.embeddings, use_ple=False)
        self.gen_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d, eps=cfg.layer_norm_eps))
        self.gen_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        self.disc_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        init_weights(self)
        special = torch.zeros(cfg.vocab_size, dtype=torch.bool)
        special[cfg.special_ids] = True
        self.register_buffer("special_vocab", special, persistent=False)


class RouterClassifierV3(RouterClassifier):
    """v3 encoder + mean pooling + one sigmoid output per label (forward is inherited)."""

    def __init__(self, cfg: ModelConfigV3, num_labels: int):
        nn.Module.__init__(self)
        self.cfg = cfg
        self.encoder = EncoderV3(cfg)
        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.hidden, num_labels)
        init_weights(self)


def param_groups_v3(model: nn.Module, encoder: EncoderV3, lr: float, weight_decay: float,
                    layer_decay: float = 1.0) -> list[dict]:
    """Like model.param_groups, but the PLE table counts as an embedding (depth 0).

    Depth 0 = embeddings and PLE table, 1..L = blocks (incl. their PLE gate/up),
    L+1 = everything after the encoder. lr(depth) = lr * layer_decay ** (L + 1 - depth).
    """
    n_layers = len(encoder.blocks)
    enc_ids = {id(p): name for name, p in encoder.named_parameters()}
    groups: dict[tuple[int, bool], dict] = {}
    seen: set[int] = set()
    for _, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        enc_name = enc_ids.get(id(p))
        if enc_name is None:
            depth = n_layers + 1
        elif enc_name.startswith(("embeddings.", "ple_table.")):
            depth = 0
        elif enc_name.startswith("blocks."):
            depth = int(enc_name.split(".")[1]) + 1
        else:  # final_norm
            depth = n_layers + 1
        no_decay = p.ndim < 2
        key = (depth, no_decay)
        if key not in groups:
            groups[key] = {"params": [], "lr": lr * layer_decay ** (n_layers + 1 - depth),
                           "weight_decay": 0.0 if no_decay else weight_decay}
        groups[key]["params"].append(p)
    return list(groups.values())
