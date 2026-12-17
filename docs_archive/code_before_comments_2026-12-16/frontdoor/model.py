"""Encoder, ELECTRA pretraining wrapper and router classifier (PyTorch).

Architecture: pre-LayerNorm transformer encoder with learned positions.
Parameter counts match frontdoor/budget.py exactly.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class Embeddings(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.tok = nn.Embedding(cfg.vocab_size, cfg.hidden, padding_idx=cfg.pad_id)
        self.pos = nn.Embedding(cfg.max_len, cfg.hidden)
        self.norm = nn.LayerNorm(cfg.hidden, eps=cfg.layer_norm_eps)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        return self.drop(self.norm(self.tok(input_ids) + self.pos(positions)))


class SelfAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, attn_dropout: float, dropout: float):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.out = nn.Linear(hidden, hidden)
        self.attn_dropout = attn_dropout
        self.drop = nn.Dropout(dropout)
        # Fused kernel for training; the explicit path is used for ONNX export.
        self.use_sdpa = True

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C); key_mask: (B, T) bool, True = real token
        b, t, c = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each (B, H, T, D)
        mask = key_mask[:, None, None, :]  # (B, 1, 1, T), broadcast over heads and queries
        if self.use_sdpa:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                dropout_p=self.attn_dropout if self.training else 0.0,
            )
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            att = F.dropout(scores.softmax(dim=-1), p=self.attn_dropout, training=self.training)
            y = torch.matmul(att, v)
        y = y.transpose(1, 2).reshape(b, t, c)
        return self.drop(self.out(y))


class Block(nn.Module):
    def __init__(self, hidden: int, heads: int, ffn: int, dropout: float,
                 attn_dropout: float, eps: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden, eps=eps)
        self.attn = SelfAttention(hidden, heads, attn_dropout, dropout)
        self.ln2 = nn.LayerNorm(hidden, eps=eps)
        self.fc1 = nn.Linear(hidden, ffn)
        self.fc2 = nn.Linear(ffn, hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), key_mask)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x


class Encoder(nn.Module):
    def __init__(self, cfg: ModelConfig, layers: int | None = None, heads: int | None = None,
                 ffn: int | None = None, embeddings: Embeddings | None = None):
        super().__init__()
        self.cfg = cfg
        self.embeddings = embeddings if embeddings is not None else Embeddings(cfg)
        n_layers = cfg.layers if layers is None else layers
        self.blocks = nn.ModuleList(
            Block(cfg.hidden, heads or cfg.heads, ffn or cfg.ffn,
                  cfg.dropout, cfg.attn_dropout, cfg.layer_norm_eps)
            for _ in range(n_layers)
        )
        self.final_norm = nn.LayerNorm(cfg.hidden, eps=cfg.layer_norm_eps)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        key_mask = attention_mask.bool()
        x = self.embeddings(input_ids)
        for blk in self.blocks:
            x = blk(x, key_mask)
        return self.final_norm(x)

    def set_sdpa(self, enabled: bool) -> None:
        for blk in self.blocks:
            blk.attn.use_sdpa = enabled


def init_weights(module: nn.Module, std: float = 0.02) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


class ElectraPretrainer(nn.Module):
    """Generator (small MLM) + discriminator (the encoder we keep), sharing embeddings."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden
        self.discriminator = Encoder(cfg)
        self.generator = Encoder(cfg, layers=cfg.gen_layers, heads=cfg.gen_heads,
                                 ffn=cfg.gen_ffn, embeddings=self.discriminator.embeddings)
        self.gen_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d, eps=cfg.layer_norm_eps))
        self.gen_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        self.disc_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        init_weights(self)
        special = torch.zeros(cfg.vocab_size, dtype=torch.bool)
        special[cfg.special_ids] = True
        self.register_buffer("special_vocab", special, persistent=False)

    def choose_mask_positions(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                              mask_prob: float) -> torch.Tensor:
        """Bool (B, T): ~mask_prob of the real, non-special tokens, at least one per row."""
        maskable = attention_mask.bool() & ~self.special_vocab[input_ids]
        rand = torch.rand(input_ids.shape, device=input_ids.device)
        rand = rand.masked_fill(~maskable, 2.0)  # never chosen
        chosen = rand < mask_prob
        # guarantee one masked token per row that has any maskable token
        first = rand.argmin(dim=1, keepdim=True)
        has_any = maskable.any(dim=1, keepdim=True)
        chosen.scatter_(1, first, has_any)
        return chosen & maskable

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                mask_prob: float, disc_weight: float) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        positions = self.choose_mask_positions(input_ids, attention_mask, mask_prob)

        # 1) generator fills in the masked tokens (small masked language model)
        gen_in = input_ids.masked_fill(positions, cfg.mask_id)
        g = self.generator(gen_in, attention_mask)[positions]  # (N, d)
        tok_w = self.discriminator.embeddings.tok.weight  # tied output weights
        gen_logits = (self.gen_head(g) @ tok_w.t()).float() + self.gen_bias.float()
        targets = input_ids[positions]
        mlm_loss = F.cross_entropy(gen_logits, targets)

        # 2) sample replacements (no gradient flows through sampling)
        with torch.no_grad():
            probs = gen_logits.masked_fill(self.special_vocab, float("-inf")).softmax(dim=-1)
            sampled = torch.multinomial(probs, 1).squeeze(-1)
            disc_in = input_ids.clone()
            disc_in[positions] = sampled
            replaced = (disc_in != input_ids).float()

        # 3) discriminator predicts, for every real token, whether it was replaced
        h = self.discriminator(disc_in, attention_mask)
        disc_logits = self.disc_head(h).squeeze(-1).float()
        valid = attention_mask.bool()
        disc_loss = F.binary_cross_entropy_with_logits(disc_logits[valid], replaced[valid])

        with torch.no_grad():
            pred = (disc_logits[valid] > 0).float()
            disc_acc = (pred == replaced[valid]).float().mean()
            replaced_rate = replaced[valid].mean()
            gen_acc = (gen_logits.argmax(-1) == targets).float().mean()

        loss = mlm_loss + disc_weight * disc_loss
        return {"loss": loss, "mlm_loss": mlm_loss.detach(), "disc_loss": disc_loss.detach(),
                "disc_acc": disc_acc, "gen_acc": gen_acc, "replaced_rate": replaced_rate}


class RouterClassifier(nn.Module):
    """Encoder + mean pooling + one sigmoid output per label (multi-label)."""

    def __init__(self, cfg: ModelConfig, num_labels: int):
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg)
        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.hidden, num_labels)
        init_weights(self)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.encoder(input_ids, attention_mask)
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.head(self.drop(pooled))  # raw logits; sigmoid is applied by the caller


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())  # shared tensors are counted once


def param_groups(model: nn.Module, encoder: Encoder, lr: float, weight_decay: float,
                 layer_decay: float = 1.0) -> list[dict]:
    """AdamW groups: no weight decay on biases/LayerNorm, optional layer-wise lr decay.

    Depth 0 = embeddings, 1..L = blocks, L+1 = everything after the encoder.
    lr(depth) = lr * layer_decay ** (L + 1 - depth).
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
        elif enc_name.startswith("embeddings."):
            depth = 0
        elif enc_name.startswith("blocks."):
            depth = int(enc_name.split(".")[1]) + 1
        else:  # final_norm
            depth = n_layers + 1
        no_decay = p.ndim < 2
        key = (depth, no_decay)
        if key not in groups:
            groups[key] = {
                "params": [],
                "lr": lr * layer_decay ** (n_layers + 1 - depth),
                "weight_decay": 0.0 if no_decay else weight_decay,
            }
        groups[key]["params"].append(p)
    return list(groups.values())


def linear_warmup_decay(warmup_steps: int, total_steps: int):
    """LambdaLR multiplier: linear warmup to 1, then linear decay to 0."""
    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    return fn
