"""
Use frontdoor/budget.py -> Count the number of parameters of v1 model (without PLE and ReLU^2)
Bad config values rejected
"""

from frontdoor import budget
from frontdoor.config import PROJECT_ROOT, ModelConfig
from frontdoor.labels import LabelSet


def test_default_config_fits_30m():
    cfg = ModelConfig.from_yaml(PROJECT_ROOT / "configs" / "model.yaml")
    n_labels = len(LabelSet.from_yaml(PROJECT_ROOT / "configs" / "labels.yaml"))
    total = budget.classifier(cfg, n_labels)
    assert total <= 30_000_000
    assert total <= cfg.param_budget


def test_hand_computed_numbers():
    cfg = ModelConfig()  # d=384, 8 layers, ffn 1536, vocab 16384, max_len 128
    d, f = 384, 1536
    per_block = 4 * d * d + 2 * d * f + 9 * d + f
    assert budget.block(d, f) == per_block == 1_774_464
    emb = 16384 * 384 + 128 * 384 + 2 * 384
    assert budget.embeddings(cfg) == emb == 6_341_376
    assert budget.classifier(cfg, 6) == emb + 8 * per_block + 2 * 384 + (384 * 6 + 6) == 20_540_166


def test_config_rejects_bad_values():
    import pytest
    with pytest.raises(ValueError):
        ModelConfig(hidden=384, heads=5)
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=70000)
    with pytest.raises(ValueError):
        ModelConfig.from_dict({"hiden": 384})


def test_yaml_string_numbers_are_coerced():
    cfg = ModelConfig.from_dict({"layer_norm_eps": "1e-6", "layers": "6"})
    assert cfg.layer_norm_eps == 1e-6 and cfg.layers == 6
