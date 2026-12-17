from frontdoor.router import decide

READY = {"ready": True, "threshold": 0.5, "temperature": 1.0}
OFF = {"ready": False, "threshold": 1.01, "temperature": 1.0}


def calib(local_ok_ready: bool):
    c = {n: dict(READY) for n in ("simple_factual", "needs_code", "needs_rag", "complex_reasoning", "unsafe")}
    c["local_ok"] = dict(READY) if local_ok_ready else dict(OFF)
    return c


def probs(**kw):
    p = {n: 0.0 for n in ("simple_factual", "needs_code", "needs_rag", "complex_reasoning", "unsafe", "local_ok")}
    p.update(kw)
    return p


def test_unsafe_wins():
    d = decide(probs(unsafe=0.9, local_ok=0.99, simple_factual=0.9), calib(True))
    assert d.route == "block" and d.reason == "unsafe"
    assert decide(probs(unsafe=0.9), calib(True), unsafe_action="cloud").route == "cloud"


def test_outcome_head_decides_when_ready():
    assert decide(probs(local_ok=0.9, needs_code=0.9), calib(True)).route == "local"
    assert decide(probs(local_ok=0.1, simple_factual=0.9), calib(True)).route == "cloud"


def test_fallback_without_outcome_labels():
    c = calib(False)
    assert decide(probs(simple_factual=0.9), c).route == "local"
    d = decide(probs(simple_factual=0.9, needs_code=0.8), c)
    assert d.route == "cloud" and "needs_code" in d.reason
    assert decide(probs(), c).route == "cloud"  # unsure -> cloud


def test_rag_flag_and_disabled_labels():
    d = decide(probs(simple_factual=0.9, needs_rag=0.7), calib(False))
    assert d.route == "local" and d.use_rag
    c = calib(False)
    c["unsafe"] = dict(OFF)  # disabled label never fires
    assert decide(probs(unsafe=0.99, simple_factual=0.9), c).route == "local"
