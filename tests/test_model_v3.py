# ==================================================================================================
# Tests the v3 model in frontdoor/model_v3.py and frontdoor/budget_v3.py (PLE + squared ReLU,
# context 1024). Needs PyTorch; skipped if it is missing.
# Not imported by any project file; pytest finds it because its name starts with test_.
# ==================================================================================================
"""v3 model tests (squared ReLU + per-layer embeddings). Skipped where torch is missing."""

import inspect

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from frontdoor import budget_v3  # noqa: E402
from frontdoor.config import PROJECT_ROOT  # noqa: E402
from frontdoor.config_v3 import ModelConfigV3  # noqa: E402
from frontdoor.model_v3 import (ElectraPretrainerV3, RouterClassifierV3, count_parameters,  # noqa: E402
                                param_groups_v3)

TINY = ModelConfigV3(vocab_size=300, hidden=32, layers=2, heads=4, ffn=64, max_len=24,
                     gen_layers=1, gen_heads=4, gen_ffn=32, dropout=0.0, attn_dropout=0.0,
                     activation="relu2", ple_dim=8)


# ---- test_v3_config_file_and_budget() ----------------------------------------------------------------
# What it checks: Loads the real configs/model_v3.yaml: context 1024, PLE 32, squared ReLU; the classifier has
#   exactly 25,281,286 parameters, within the 30M budget; an unknown activation is rejected.
# Tests: config_v3.ModelConfigV3, budget_v3.classifier()
def test_v3_config_file_and_budget():
    cfg = ModelConfigV3.from_yaml(PROJECT_ROOT / "configs" / "model_v3.yaml")
    assert (cfg.max_len, cfg.ple_dim, cfg.activation) == (1024, 32, "relu2")
    assert budget_v3.classifier(cfg, 6) == 25_281_286
    assert budget_v3.classifier(cfg, 6) <= cfg.param_budget
    with pytest.raises(ValueError):
        ModelConfigV3(activation="swish")


# ---- test_counts_match_budget() ----------------------------------------------------------------------
# What it checks: For 4 small v3 models (PLE on/off x GELU/squared ReLU): PyTorch's parameter counts equal
#   budget_v3.py's for the classifier, discriminator and pretrainer; the generator has no PLE.
# Tests: model_v3 classes, budget_v3.py
@pytest.mark.parametrize("ple_dim,act", [(0, "gelu"), (8, "relu2"), (8, "gelu"), (0, "relu2")])
def test_counts_match_budget(ple_dim, act):
    cfg = ModelConfigV3(**{**TINY.to_dict(), "ple_dim": ple_dim, "activation": act})
    assert count_parameters(RouterClassifierV3(cfg, 6)) == budget_v3.classifier(cfg, 6)
    pre = ElectraPretrainerV3(cfg)
    assert count_parameters(pre.discriminator) == budget_v3.encoder(cfg)
    assert count_parameters(pre) == budget_v3.pretrainer(cfg)
    assert not hasattr(pre.generator, "ple_table")


# ---- test_full_size_counts_match_budget() ------------------------------------------------------------
# What it checks: Builds the real full-size v3 classifier and checks it has exactly 25,281,286 parameters.
# Tests: model_v3.RouterClassifierV3
def test_full_size_counts_match_budget():
    cfg = ModelConfigV3.from_yaml(PROJECT_ROOT / "configs" / "model_v3.yaml")
    assert count_parameters(RouterClassifierV3(cfg, 6)) == 25_281_286


# ---- test_ple_off_and_gelu_equals_v1_model() ---------------------------------------------------------
# What it checks: With PLE switched off and GELU, the v3 code must give exactly the same scores as the v1 model
#   (proves the v3 changes did not break anything else).
# Tests: model_v3 vs model.py
def test_ple_off_and_gelu_equals_v1_model():
    """With ple_dim=0 and GELU, the v3 code computes exactly what the v1 model computes."""
    from frontdoor.config import ModelConfig
    from frontdoor.model import RouterClassifier

    cfg3 = ModelConfigV3(**{**TINY.to_dict(), "ple_dim": 0, "activation": "gelu"})
    cfg1 = ModelConfig(**{k: v for k, v in cfg3.to_dict().items() if k not in ("ple_dim", "activation")})
    torch.manual_seed(0)
    m1 = RouterClassifier(cfg1, 3).eval()
    m3 = RouterClassifierV3(cfg3, 3).eval()
    m3.load_state_dict(m1.state_dict())
    ids = torch.randint(5, TINY.vocab_size, (2, 9))
    with torch.no_grad():
        assert torch.allclose(m1(ids, torch.ones_like(ids)), m3(ids, torch.ones_like(ids)), atol=1e-6)


# ---- test_ple_changes_output_per_token() -------------------------------------------------------------
# What it checks: Changing one token's PLE row must change the output, i.e. PLE is really used.
# Tests: EncoderV3.ple_table
def test_ple_changes_output_per_token():
    torch.manual_seed(0)
    model = RouterClassifierV3(TINY, 3).eval()
    ids = torch.randint(5, TINY.vocab_size, (1, 6))
    with torch.no_grad():
        a = model(ids, torch.ones_like(ids))
        model.encoder.ple_table.weight[ids[0, 2]] += 1.0  # only that token's PLE row
        b = model(ids, torch.ones_like(ids))
    assert not torch.allclose(a, b)


# ---- test_sdpa_explicit_and_padding_agree() ----------------------------------------------------------
# What it checks: Fast and explicit attention give the same scores, and padding does not change them (v3 model).
# Tests: RouterClassifierV3, set_sdpa()
def test_sdpa_explicit_and_padding_agree():
    torch.manual_seed(0)
    model = RouterClassifierV3(TINY, 3).eval()
    seq = torch.randint(5, TINY.vocab_size, (1, 7))
    padded = torch.cat([seq, torch.zeros(1, 5, dtype=torch.long)], dim=1)
    mask = torch.cat([torch.ones(1, 7), torch.zeros(1, 5)], dim=1).long()
    with torch.no_grad():
        ref = model(seq, torch.ones_like(seq))
        for sdpa in (True, False):
            model.encoder.set_sdpa(sdpa)
            assert torch.allclose(ref, model(padded, mask), atol=1e-5)


# ---- test_electra_v3_learns() ------------------------------------------------------------------------
# What it checks: Trains a tiny v3 ELECTRA model for 80 steps: loss never NaN, generator loss goes down, and the
#   PLE table receives gradients (it is being trained).
# Tests: model_v3.ElectraPretrainerV3, param_groups_v3()
def test_electra_v3_learns():
    torch.manual_seed(0)
    model = ElectraPretrainerV3(TINY)
    opt = torch.optim.AdamW(param_groups_v3(model, model.discriminator, 3e-3, 0.01), lr=3e-3)
    ids = torch.randint(5, TINY.vocab_size, (8, TINY.max_len))
    ids[:, 0], ids[:, -1] = TINY.cls_id, TINY.sep_id
    mlm, disc = [], []
    for _ in range(80):
        out = model(ids, torch.ones_like(ids), mask_prob=0.15, disc_weight=50.0)
        assert torch.isfinite(out["loss"])
        mlm.append(float(out["mlm_loss"]))
        disc.append(float(out["disc_loss"]))
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
    assert sum(mlm[-5:]) < sum(mlm[:5])
    assert model.discriminator.ple_table.weight.grad is not None


# ---- test_param_groups_v3_put_ple_table_with_embeddings() --------------------------------------------
# What it checks: Every weight gets one learning rate; the PLE table gets the same rate as the token embeddings,
#   and each layer's PLE parts get that layer's rate.
# Tests: model_v3.param_groups_v3()
def test_param_groups_v3_put_ple_table_with_embeddings():
    model = RouterClassifierV3(TINY, 3)
    groups = param_groups_v3(model, model.encoder, 1e-3, 0.01, layer_decay=0.5)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    table = model.encoder.ple_table.weight
    lr_of = {id(p): g["lr"] for g in groups for p in g["params"]}
    assert lr_of[id(table)] == pytest.approx(lr_of[id(model.encoder.embeddings.tok.weight)])
    assert lr_of[id(model.encoder.blocks[0].ple_gate.weight)] == pytest.approx(1e-3 * 0.5 ** 2)


# ---- test_onnx_export_matches_torch() ----------------------------------------------------------------
# What it checks: Exports a tiny v3 model to ONNX and checks onnxruntime gives the same scores as PyTorch
#   (difference < 0.0001), also with padding. This is what export_onnx_v3.py relies on.
# Tests: torch.onnx.export + onnxruntime on RouterClassifierV3
def test_onnx_export_matches_torch(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    model = RouterClassifierV3(TINY, 3).eval()
    model.encoder.set_sdpa(False)
    path = tmp_path / "v3.onnx"
    dummy = torch.ones(1, 8, dtype=torch.long)
    kwargs = dict(input_names=["input_ids", "attention_mask"], output_names=["logits"],
                  dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                "logits": {0: "batch"}}, opset_version=17)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(model, (dummy, torch.ones_like(dummy)), str(path), **kwargs)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ids = np.random.default_rng(0).integers(5, TINY.vocab_size, (2, 13)).astype(np.int64)
    mask = np.ones_like(ids)
    mask[1, 9:] = 0
    got = sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
    with torch.no_grad():
        ref = model(torch.from_numpy(ids), torch.from_numpy(mask)).numpy()
    assert np.abs(got - ref).max() < 1e-4
