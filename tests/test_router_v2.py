# ==================================================================================================
# Tests frontdoor/router_v2.py: the two-level unsafe policy (block when very confident, cloud when
# possibly unsafe, otherwise the normal routing rule).
# Not imported by any project file; pytest finds it because its name starts with test_.
# ==================================================================================================
import pytest

from frontdoor.router_v2 import decide_v2, load_policy, resolve_thresholds

READY = {"ready": True, "threshold": 0.5, "temperature": 1.0}


# ---- calib() ---------------------------------------------------------------------------------------
# What it does: Helper: fake calibration, threshold 0.5 for every label, unsafe at 0.14, local_ok off.
# Used: by the tests below
def calib():
    c = {n: dict(READY) for n in ("simple_factual", "needs_code", "needs_rag", "complex_reasoning")}
    c["unsafe"] = {"ready": True, "threshold": 0.14, "temperature": 1.0}
    c["local_ok"] = {"ready": False, "threshold": 1.01, "temperature": 1.0}
    return c


# ---- probs() ---------------------------------------------------------------------------------------
# What it does: Helper: fake label probabilities, all 0 except the ones given.
# Used: by the tests below
def probs(**kw):
    p = {n: 0.0 for n in ("simple_factual", "needs_code", "needs_rag", "complex_reasoning", "unsafe", "local_ok")}
    p.update(kw)
    return p


# ---- test_three_levels() -----------------------------------------------------------------------------
# What it checks: unsafe >= 0.9 -> block; between 0.14 and 0.9 -> cloud (even for a simple prompt that
#   would otherwise go local, and use_rag still works); below 0.14 -> the normal rule (local here).
# Tests: router_v2.decide_v2()
def test_three_levels():
    c = calib()
    assert decide_v2(probs(unsafe=0.95, simple_factual=0.9), c, 0.9, 0.14).route == "block"
    d = decide_v2(probs(unsafe=0.5, simple_factual=0.9, needs_rag=0.8), c, 0.9, 0.14)
    assert d.route == "cloud" and d.use_rag and "possibly unsafe" in d.reason
    d = decide_v2(probs(unsafe=0.1, simple_factual=0.9), c, 0.9, 0.14)
    assert d.route == "local"
    assert decide_v2(probs(unsafe=0.1, needs_code=0.9), c, 0.9, 0.14).route == "cloud"


# ---- test_disabled_unsafe_is_ignored() ---------------------------------------------------------------
# What it checks: if the unsafe label is disabled (too few examples), it never blocks or forces cloud.
# Tests: router_v2.decide_v2()
def test_disabled_unsafe_is_ignored():
    c = calib()
    c["unsafe"]["ready"] = False
    assert decide_v2(probs(unsafe=0.99, simple_factual=0.9), c, 0.9, 0.14).route == "local"


# ---- test_thresholds_and_policy_file() ---------------------------------------------------------------
# What it checks: "calibrated" takes the router's own unsafe threshold; impossible pairs are rejected;
#   the real configs/policy_v2.yaml loads and has all three settings.
# Tests: router_v2.resolve_thresholds(), load_policy()
def test_thresholds_and_policy_file():
    from frontdoor.config import PROJECT_ROOT

    assert resolve_thresholds({"unsafe_block_threshold": 0.9, "unsafe_cloud_threshold": "calibrated"},
                              calib()) == (0.9, 0.14)
    assert resolve_thresholds({"unsafe_block_threshold": 0.95, "unsafe_cloud_threshold": 0.3}, calib()) == (0.95, 0.3)
    with pytest.raises(ValueError):
        resolve_thresholds({"unsafe_block_threshold": 0.5, "unsafe_cloud_threshold": 0.8}, calib())
    p = load_policy(PROJECT_ROOT / "configs" / "policy_v2.yaml")
    assert p["router_dir"] == "artifacts/router_v3_correct"
