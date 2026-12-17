# ==================================================================================================
# Tests frontdoor/budget.py (parameter counter for the v1 model) and the v1 ModelConfig.
# The v3 model's budget is tested in test_model_v3.py.
# Not imported by any project file; pytest finds it because its name starts with test_.
# ==================================================================================================

from frontdoor import budget
from frontdoor.config import PROJECT_ROOT, ModelConfig
from frontdoor.labels import LabelSet


# ---- test_default_config_fits_30m() ------------------------------------------------------------------
# What it checks: Loads the real configs/model.yaml and labels.yaml and checks the v1 classifier is under 30M parameters.
# Tests: budget.classifier()
def test_default_config_fits_30m():
    cfg = ModelConfig.from_yaml(PROJECT_ROOT / "configs" / "model.yaml")
    n_labels = len(LabelSet.from_yaml(PROJECT_ROOT / "configs" / "labels.yaml"))
    total = budget.classifier(cfg, n_labels)
    assert total <= 30_000_000
    assert total <= cfg.param_budget


# ---- test_hand_computed_numbers() --------------------------------------------------------------------
# What it checks: Works out the parameter counts by hand (one block, the embeddings, the whole classifier) and checks
#   budget.py gives exactly the same numbers (1,774,464 per block; 20,540,166 in total at max_len 128).
# Tests: budget.block(), budget.embeddings(), budget.classifier()
def test_hand_computed_numbers():
    cfg = ModelConfig()  # d=384, 8 layers, ffn 1536, vocab 16384, max_len 128
    d, f = 384, 1536
    per_block = 4 * d * d + 2 * d * f + 9 * d + f
    assert budget.block(d, f) == per_block == 1_774_464
    emb = 16384 * 384 + 128 * 384 + 2 * 384
    assert budget.embeddings(cfg) == emb == 6_341_376
    assert budget.classifier(cfg, 6) == emb + 8 * per_block + 2 * 384 + (384 * 6 + 6) == 20_540_166


# ---- test_config_rejects_bad_values() ----------------------------------------------------------------
# What it checks: Checks that impossible settings raise an error: 384 hidden not divisible by 5 heads, a vocab too big
#   for uint16 token files (70,000), and a misspelled setting name ('hiden').
# Tests: ModelConfig in frontdoor/config.py
def test_config_rejects_bad_values():
    import pytest
    with pytest.raises(ValueError):
        ModelConfig(hidden=384, heads=5)
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=70000)
    with pytest.raises(ValueError):
        ModelConfig.from_dict({"hiden": 384})


# ---- test_yaml_string_numbers_are_coerced() ----------------------------------------------------------
# What it checks: YAML sometimes reads numbers as text ('1e-6', '6'); checks they are turned into real numbers.
# Tests: ModelConfig.from_dict()
def test_yaml_string_numbers_are_coerced():
    cfg = ModelConfig.from_dict({"layer_norm_eps": "1e-6", "layers": "6"})
    assert cfg.layer_norm_eps == 1e-6 and cfg.layers == 6
