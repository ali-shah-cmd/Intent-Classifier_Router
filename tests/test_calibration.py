# ==================================================================================================
# Tests frontdoor/calibration.py: the maths behind calibrate.py (sigmoid, loss, average
# precision, temperature scaling and the threshold rules per label).
# Not imported by any project file; pytest finds it because its name starts with test_.
# ==================================================================================================
import numpy as np
import pytest

from frontdoor.calibration import (NEVER, average_precision, bce_from_logits, choose_threshold, counts_at,
                                   fit_temperature, pr_curve, sigmoid)


# ---- test_sigmoid_is_stable() ------------------------------------------------------------------------
# What it checks: Checks sigmoid() gives sensible values even for huge inputs (-1000 -> 0, 1000 -> 1) without overflow errors.
# Tests: calibration.sigmoid()
def test_sigmoid_is_stable():
    x = np.array([-1000.0, -5.0, 0.0, 5.0, 1000.0])
    s = sigmoid(x)
    assert np.all(np.isfinite(s))
    assert s[2] == 0.5 and s[0] == 0.0 and s[-1] == 1.0
    assert s[1] == pytest.approx(1 / (1 + np.exp(5)))


# ---- test_bce_matches_formula() ----------------------------------------------------------------------
# What it checks: Checks the loss function gives the same result as the textbook binary cross-entropy formula,
#   also for a soft label (0.3).
# Tests: calibration.bce_from_logits()
def test_bce_matches_formula():
    z = np.array([-2.0, 0.5, 3.0])
    y = np.array([0.0, 1.0, 0.3])
    p = 1 / (1 + np.exp(-z))
    expected = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert np.allclose(bce_from_logits(z, y), expected)


# ---- test_average_precision_matches_sklearn() --------------------------------------------------------
# What it checks: On 20 random examples, checks our average precision equals scikit-learn's (the standard library),
#   including tied scores. Skipped if scikit-learn is not installed.
# Tests: calibration.average_precision()
def test_average_precision_matches_sklearn():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = int(rng.integers(5, 300))
        y = (rng.random(n) < rng.uniform(0.05, 0.6)).astype(int)
        if y.sum() == 0:
            y[0] = 1
        scores = np.round(rng.random(n) + y * rng.uniform(0, 1), 2)  # rounding creates ties
        assert average_precision(scores, y) == pytest.approx(metrics.average_precision_score(y, scores))


# ---- test_pr_curve_handles_ties() --------------------------------------------------------------------
# What it checks: Two prompts with the same score (0.9) must be counted together; checks the true/false positive counts.
# Tests: calibration.pr_curve()
def test_pr_curve_handles_ties():
    c = pr_curve(np.array([0.9, 0.9, 0.5, 0.1]), np.array([1, 0, 1, 0]))
    assert list(c.thresholds) == [0.9, 0.5, 0.1]
    assert list(c.tp) == [1, 2, 2] and list(c.fp) == [1, 1, 2]


# ---- test_temperature_recovers_overconfidence() ------------------------------------------------------
# What it checks: Makes a fake model that is 3x too confident and checks temperature fitting finds T close to 3.
#   With no data at all, T must stay 1.0.
# Tests: calibration.fit_temperature()
def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(1)
    true_logits = rng.normal(0, 2, size=20000)
    y = (rng.random(true_logits.size) < sigmoid(true_logits)).astype(float)
    t = fit_temperature(true_logits * 3.0, y)  # model 3x too confident
    assert t == pytest.approx(3.0, rel=0.08)
    assert fit_temperature(np.array([]), np.array([])) == 1.0


# ---- test_threshold_rules() --------------------------------------------------------------------------
# What it checks: Checks the three threshold rules: 'min_recall 0.97' (used for unsafe) really reaches 97% recall,
#   'min_precision' reaches its precision, and 'max_f1' picks the threshold with the best F1.
# Tests: calibration.choose_threshold(), counts_at()
def test_threshold_rules():
    rng = np.random.default_rng(2)
    y = (rng.random(5000) < 0.2).astype(float)
    probs = np.clip(0.35 * y + rng.normal(0.3, 0.15, size=y.size), 0, 1)

    thr, _ = choose_threshold(probs, y, "min_recall", 0.97)
    assert counts_at(probs, y, thr)["recall"] >= 0.97
    assert counts_at(probs, y, thr + 1e-3)["recall"] < 0.97 or thr == probs.max()

    thr, _ = choose_threshold(probs, y, "min_precision", 0.9)
    assert counts_at(probs, y, thr)["precision"] >= 0.9

    thr, _ = choose_threshold(probs, y, "max_f1")
    best = counts_at(probs, y, thr)["f1"]
    for t in np.linspace(0.05, 0.95, 19):
        assert counts_at(probs, y, t)["f1"] <= best + 1e-9


# ---- test_threshold_edge_cases() ---------------------------------------------------------------------
# What it checks: Edge cases: a label with no positives gets NEVER (never fires); an impossible precision target
#   gets NEVER with a note; a reachable target picks the lowest threshold that meets it.
# Tests: calibration.choose_threshold()
def test_threshold_edge_cases():
    assert choose_threshold(np.array([0.1, 0.2]), np.array([0, 0]), "max_f1")[0] == NEVER
    # precision target that cannot be met
    # at 0.9 precision is 0/1, at 0.8 it is 1/2: a 0.99 target is never reached
    thr, note = choose_threshold(np.array([0.9, 0.8]), np.array([0, 1]), "min_precision", 0.99)
    assert thr == NEVER and "never reached" in note
    # a reachable target picks the lowest threshold that meets it
    thr, _ = choose_threshold(np.array([0.9, 0.8, 0.3]), np.array([1, 1, 0]), "min_precision", 0.99)
    assert thr == pytest.approx(0.8)
