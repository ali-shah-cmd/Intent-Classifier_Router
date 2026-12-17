# ==================================================================================================
# Tests the v1 model in frontdoor/model.py (needs PyTorch; skipped if it is missing).
# Not imported by any project file; pytest finds it because its name starts with test_.
# ==================================================================================================
"""Model tests. They need PyTorch and are skipped where it is not installed."""

import pytest

torch = pytest.importorskip("torch")

from frontdoor import budget  # noqa: E402
from frontdoor.config import ModelConfig  # noqa: E402
from frontdoor.model import (ElectraPretrainer, RouterClassifier, count_parameters,  # noqa: E402
                             linear_warmup_decay, param_groups)

TINY = ModelConfig(vocab_size=300, hidden=32, layers=2, heads=4, ffn=64, max_len=24,
                   gen_layers=1, gen_heads=4, gen_ffn=32, dropout=0.0, attn_dropout=0.0)


# ---- test_counts_match_budget_default_and_tiny() -----------------------------------------------------
# What it checks: Builds the real v1 model (full size and a tiny one) and checks PyTorch's parameter count equals what
#   budget.py predicts, and that the full classifier is under 30M.
# Tests: model.RouterClassifier, ElectraPretrainer, budget.py
def test_counts_match_budget_default_and_tiny():
    for cfg in (ModelConfig(), TINY):
        assert count_parameters(RouterClassifier(cfg, 6)) == budget.classifier(cfg, 6)
        pre = ElectraPretrainer(cfg)
        assert count_parameters(pre.discriminator) == budget.encoder(cfg)
        assert count_parameters(pre) == budget.pretrainer(cfg)
    assert count_parameters(RouterClassifier(ModelConfig(), 6)) < 30_000_000


# ---- test_sdpa_and_explicit_attention_agree() --------------------------------------------------------
# What it checks: The fast attention (SDPA, used in training) and the explicit attention (used for ONNX export)
#   must give the same scores, also with padding.
# Tests: encoder.set_sdpa()
def test_sdpa_and_explicit_attention_agree():
    torch.manual_seed(0)
    model = RouterClassifier(TINY, 3).eval()
    ids = torch.randint(5, TINY.vocab_size, (3, 10))
    mask = torch.ones_like(ids)
    mask[1, 6:] = 0
    mask[2, 2:] = 0
    with torch.no_grad():
        a = model(ids, mask)
        model.encoder.set_sdpa(False)
        b = model(ids, mask)
    assert torch.allclose(a, b, atol=1e-5)


# ---- test_padding_does_not_change_output() -----------------------------------------------------------
# What it checks: Adding padding to a prompt must not change its scores (with both attention types).
# Tests: RouterClassifier with attention_mask
def test_padding_does_not_change_output():
    torch.manual_seed(0)
    model = RouterClassifier(TINY, 3).eval()
    seq = torch.randint(5, TINY.vocab_size, (1, 7))
    padded = torch.cat([seq, torch.zeros(1, 5, dtype=torch.long)], dim=1)
    mask = torch.cat([torch.ones(1, 7), torch.zeros(1, 5)], dim=1).long()
    with torch.no_grad():
        for sdpa in (True, False):
            model.encoder.set_sdpa(sdpa)
            assert torch.allclose(model(seq, torch.ones_like(seq)), model(padded, mask), atol=1e-5)


# ---- test_electra_step_runs_and_learns() -------------------------------------------------------------
# What it checks: Trains a tiny ELECTRA model for 60 steps: the loss must never be NaN/inf and must go down.
# Tests: model.ElectraPretrainer, param_groups()
def test_electra_step_runs_and_learns():
    torch.manual_seed(0)
    model = ElectraPretrainer(TINY)
    opt = torch.optim.AdamW(param_groups(model, model.discriminator, 3e-3, 0.01), lr=3e-3)
    ids = torch.randint(5, TINY.vocab_size, (8, TINY.max_len))
    ids[:, 0], ids[:, -1] = TINY.cls_id, TINY.sep_id
    losses = []
    for _ in range(60):
        out = model(ids, torch.ones_like(ids), mask_prob=0.15, disc_weight=50.0)
        assert torch.isfinite(out["loss"])
        losses.append(float(out["mlm_loss"]))
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
    # masks are random each step, so compare averages; the fixed batch gets memorised
    assert sum(losses[-5:]) / 5 < sum(losses[:5]) / 5


# ---- test_mask_positions_skip_specials_and_cover_every_row() -----------------------------------------
# What it checks: The 15% masking never picks [CLS]/[SEP], masks at least one token in every row, and the rate is about right.
# Tests: ElectraPretrainer.choose_mask_positions()
def test_mask_positions_skip_specials_and_cover_every_row():
    model = ElectraPretrainer(TINY)
    ids = torch.randint(5, TINY.vocab_size, (64, 12))
    ids[:, 0], ids[:, -1] = TINY.cls_id, TINY.sep_id
    pos = model.choose_mask_positions(ids, torch.ones_like(ids), 0.15)
    assert pos.any(dim=1).all()
    assert not pos[:, 0].any() and not pos[:, -1].any()
    rate = pos[:, 1:-1].float().mean().item()
    assert 0.08 < rate < 0.3


# ---- test_param_groups_cover_all_params_once() -------------------------------------------------------
# What it checks: Every weight gets a learning rate exactly once; layer-wise decay gives lower rates to lower layers
#   (embeddings lowest, head highest); biases and norms get no weight decay.
# Tests: model.param_groups()
def test_param_groups_cover_all_params_once():
    model = RouterClassifier(TINY, 3)
    groups = param_groups(model, model.encoder, 1e-3, 0.01, layer_decay=0.5)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    lrs = sorted({g["lr"] for g in groups})
    assert lrs == pytest.approx([1e-3 * 0.5 ** k for k in (3, 2, 1, 0)])  # emb, block0, block1, head
    for g in groups:
        if all(p.ndim < 2 for p in g["params"]):
            assert g["weight_decay"] == 0.0


# ---- test_schedule() ---------------------------------------------------------------------------------
# What it checks: The learning rate rises during warmup (10 steps), then falls in a straight line to 0 at the end.
# Tests: model.linear_warmup_decay()
def test_schedule():
    f = linear_warmup_decay(10, 100)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert f(10) == pytest.approx(1.0) and f(55) == pytest.approx(0.5) and f(100) == 0.0
