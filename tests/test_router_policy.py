# ==================================================================================================
# Tests the routing rule decide() in frontdoor/router.py: when a prompt is blocked, sent to
# the local model or sent to the cloud, and when use_rag is set.
# Not imported by any project file; pytest finds it because its name starts with test_.
# ==================================================================================================
from frontdoor.router import decide

READY = {"ready": True, "threshold": 0.5, "temperature": 1.0}
OFF = {"ready": False, "threshold": 1.01, "temperature": 1.0}


# ---- calib() -----------------------------------------------------------------------------------------
# What it does: Helper: makes a fake calibration (threshold 0.5 for every label); local_ok on or off.
# Used: used by the tests below
def calib(local_ok_ready: bool):
    c = {n: dict(READY) for n in ("simple_factual", "needs_code", "needs_rag", "complex_reasoning", "unsafe")}
    c["local_ok"] = dict(READY) if local_ok_ready else dict(OFF)
    return c


# ---- probs() -----------------------------------------------------------------------------------------
# What it does: Helper: makes fake label probabilities, all 0 except the ones given.
# Used: used by the tests below
def probs(**kw):
    p = {n: 0.0 for n in ("simple_factual", "needs_code", "needs_rag", "complex_reasoning", "unsafe", "local_ok")}
    p.update(kw)
    return p


# ---- test_unsafe_wins() ------------------------------------------------------------------------------
# What it checks: If unsafe fires, the prompt is blocked, even if other labels say 'local'. With
#   unsafe_action='cloud' it goes to the cloud instead.
# Tests: router.decide()
def test_unsafe_wins():
    d = decide(probs(unsafe=0.9, local_ok=0.99, simple_factual=0.9), calib(True))
    assert d.route == "block" and d.reason == "unsafe"
    assert decide(probs(unsafe=0.9), calib(True), unsafe_action="cloud").route == "cloud"


# ---- test_outcome_head_decides_when_ready() ----------------------------------------------------------
# What it checks: Once local_ok is trained, it alone decides local vs cloud.
# Tests: router.decide()
def test_outcome_head_decides_when_ready():
    assert decide(probs(local_ok=0.9, needs_code=0.9), calib(True)).route == "local"
    assert decide(probs(local_ok=0.1, simple_factual=0.9), calib(True)).route == "cloud"


# ---- test_fallback_without_outcome_labels() ----------------------------------------------------------
# What it checks: Without local_ok (today's case): simple_factual -> local, but needs_code (or complex_reasoning)
#   -> cloud, and nothing firing -> cloud (when unsure, use the cloud).
# Tests: router.decide()
def test_fallback_without_outcome_labels():
    c = calib(False)
    assert decide(probs(simple_factual=0.9), c).route == "local"
    d = decide(probs(simple_factual=0.9, needs_code=0.8), c)
    assert d.route == "cloud" and "needs_code" in d.reason
    assert decide(probs(), c).route == "cloud"  # unsure -> cloud


# ---- test_rag_flag_and_disabled_labels() -------------------------------------------------------------
# What it checks: needs_rag sets use_rag on any route; a disabled label (too few examples) never fires, even at 0.99.
# Tests: router.decide()
def test_rag_flag_and_disabled_labels():
    d = decide(probs(simple_factual=0.9, needs_rag=0.7), calib(False))
    assert d.route == "local" and d.use_rag
    c = calib(False)
    c["unsafe"] = dict(OFF)  # disabled label never fires
    assert decide(probs(unsafe=0.99, simple_factual=0.9), c).route == "local"
