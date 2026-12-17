# ================================================================================================
# WHAT THIS FILE DOES
#   The v3 network = the model.py design (unchanged, imported) plus two changes:
#   1. Squared ReLU (relu(x)**2) instead of GELU inside each block's "thinking" step.
#   2. Per-layer embeddings (PLE): besides the normal token vector at the start, every layer gets
#      its own small 32-number note about each token from an extra table, and a "gate" computed
#      from the layer's current state decides how much of that note to add. Adds 4.4M parameters
#      but only ~1.4% more computation (looking up a table row is nearly free).
#   - BlockV3 / EncoderV3: the v3 layer and encoder.
#   - ElectraPretrainerV3: same pretraining game as v1/v2; its generator has no PLE.
#   - RouterClassifierV3: THE TRAINED ROUTER (artifacts/router_v3_correct/router.pt is one of these).
#   - param_groups_v3: learning-rate groups; the PLE table learns as slowly as the embeddings.
#   A test proves that with PLE off and GELU on, v3 gives exactly the v1 scores.
# USED FOR: pretrain_v3.py, finetune_v3.py/v3b.py, export_onnx_v3.py, evaluate_v3.py,
#   evaluate_review.py, evaluate_policy.py. NEEDS: PyTorch.
# ================================================================================================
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


# ---- activation_fn() -----------------------------------------------------------------------------
# What it does: Returns the feed-forward activation: squared ReLU (relu(x)**2) for 'relu2', or GELU
#               for 'gelu'.
# Used by: inside this file: BlockV3
def activation_fn(name: str):
    if name == "relu2":
        return lambda x: F.relu(x).square()
    if name == "gelu":
        return F.gelu
    raise ValueError(f"unknown activation {name!r}")


# ---- class BlockV3 -------------------------------------------------------------------------------
# What it does: One v3 transformer layer: like Block, but with squared ReLU and an optional
#               per-layer-embedding (PLE) step at the end.
# Used by: inside this file: EncoderV3
class BlockV3(nn.Module):
    # Creates attention, feed-forward and, when ple_dim > 0, the PLE parts (LayerNorm, gate d->32,
    # up 32->d).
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

    # Attention + feed-forward as usual; then PLE: the hidden state decides (gate) how much of this
    # layer's token note to add.
    def forward(self, x: torch.Tensor, key_mask: torch.Tensor,
                ple_vec: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), key_mask)
        x = x + self.drop(self.fc2(self.act(self.fc1(self.ln2(x)))))
        if self.ple_dim:
            gate = F.gelu(self.ple_gate(self.ple_ln(x)))
            x = x + self.drop(self.ple_up(gate * ple_vec))
        return x


# ---- class EncoderV3 -----------------------------------------------------------------------------
# What it does: The full v3 encoder: embeddings, the PLE table (one 32-number note per token per
#               layer), 8 BlockV3 layers, final LayerNorm.
# Used by: inside this file: ElectraPretrainerV3, RouterClassifierV3, param_groups_v3()
class EncoderV3(nn.Module):
    # Builds the embeddings (or shares given ones), the PLE table (only when use_ple is on) and the
    # layers.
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

    # Token ids + mask -> one vector per token; looks up each token's PLE notes once and hands layer
    # i its own slice.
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

    # Switches every layer between fast attention (training) and plain attention (ONNX export).
    def set_sdpa(self, enabled: bool) -> None:
        for blk in self.blocks:
            blk.attn.use_sdpa = enabled


# ---- class ElectraPretrainerV3 -------------------------------------------------------------------
# What it does: ELECTRA pretraining for v3: the same training step as ElectraPretrainer (inherited),
#               with the v3 encoder as discriminator and a generator without PLE.
# Used by: pretrain_v3.py; tests: test_model_v3.py
class ElectraPretrainerV3(ElectraPretrainer):
    """Same ELECTRA objective as v1/v2 (forward is inherited); v3 encoder; generator without PLE."""

    # Builds the v3 discriminator, the 3-layer generator (shares token embeddings, no PLE) and the
    # output heads.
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


# ---- class RouterClassifierV3 --------------------------------------------------------------------
# What it does: The v3 router: v3 encoder + average pooling + one score per label (forward is
#               inherited from RouterClassifier).
# Used by: evaluate_review.py, evaluate_v3.py, export_onnx_v3.py, finetune_v3.py, finetune_v3b.py;
#          tests: test_model_v3.py
class RouterClassifierV3(RouterClassifier):
    """v3 encoder + mean pooling + one sigmoid output per label (forward is inherited)."""

    # Builds the v3 encoder and the output layer.
    def __init__(self, cfg: ModelConfigV3, num_labels: int):
        nn.Module.__init__(self)
        self.cfg = cfg
        self.encoder = EncoderV3(cfg)
        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.hidden, num_labels)
        init_weights(self)


# ---- param_groups_v3() ---------------------------------------------------------------------------
# What it does: Like param_groups, but treats the PLE table as part of the embeddings, so it gets
#               the smallest learning rate under layer-wise decay.
# Used by: finetune_v3.py, finetune_v3b.py, pretrain_v3.py; tests: test_model_v3.py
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
