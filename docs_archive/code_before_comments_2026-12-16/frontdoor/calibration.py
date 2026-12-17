"""Metrics, temperature scaling and threshold selection (numpy only)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.abs(x))), np.exp(-np.abs(x)) / (1.0 + np.exp(-np.abs(x))))


def bce_from_logits(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Elementwise binary cross-entropy, numerically stable, supports soft targets."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    # -[y log s(z) + (1-y) log(1-s(z))] = softplus(z) - y*z
    return np.logaddexp(0.0, z) - y * z


def fit_temperature(logits: np.ndarray, targets: np.ndarray,
                    grid: np.ndarray | None = None) -> float:
    """Single temperature T minimising BCE of sigmoid(logits / T). Returns 1.0 if no data."""
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if logits.size == 0:
        return 1.0
    if grid is None:
        grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 241))
    losses = np.array([bce_from_logits(logits / t, targets).mean() for t in grid])
    best = int(np.argmin(losses))
    # refine around the best grid point
    lo = grid[max(best - 1, 0)]
    hi = grid[min(best + 1, len(grid) - 1)]
    fine = np.linspace(lo, hi, 101)
    fine_losses = np.array([bce_from_logits(logits / t, targets).mean() for t in fine])
    return float(fine[int(np.argmin(fine_losses))])


@dataclass
class Curve:
    thresholds: np.ndarray  # strictly decreasing
    tp: np.ndarray
    fp: np.ndarray
    n_pos: int

    @property
    def precision(self) -> np.ndarray:
        return self.tp / np.maximum(self.tp + self.fp, 1)

    @property
    def recall(self) -> np.ndarray:
        return self.tp / max(self.n_pos, 1)


def pr_curve(scores: np.ndarray, y: np.ndarray) -> Curve:
    """Counts when predicting positive for score >= threshold, at every distinct score."""
    scores = np.asarray(scores, dtype=np.float64)
    y = (np.asarray(y, dtype=np.float64) >= 0.5).astype(np.int64)
    if scores.shape != y.shape or scores.ndim != 1:
        raise ValueError("scores and y must be 1-D arrays of equal length")
    if scores.size == 0:
        return Curve(np.array([]), np.array([]), np.array([]), 0)
    order = np.argsort(-scores, kind="mergesort")
    s, ys = scores[order], y[order]
    tp_c = np.cumsum(ys)
    fp_c = np.cumsum(1 - ys)
    last = np.r_[np.nonzero(np.diff(s))[0], s.size - 1]  # last index of each distinct value
    return Curve(s[last], tp_c[last], fp_c[last], int(ys.sum()))


def average_precision(scores: np.ndarray, y: np.ndarray) -> float:
    """Same definition as sklearn.metrics.average_precision_score. NaN if no positives."""
    c = pr_curve(scores, y)
    if c.n_pos == 0:
        return float("nan")
    r = c.recall
    p = c.precision
    return float(np.sum(np.diff(np.r_[0.0, r]) * p))


def counts_at(scores: np.ndarray, y: np.ndarray, threshold: float) -> dict[str, float]:
    scores = np.asarray(scores, dtype=np.float64)
    yb = np.asarray(y, dtype=np.float64) >= 0.5
    pred = scores >= threshold
    tp = int(np.sum(pred & yb))
    fp = int(np.sum(pred & ~yb))
    fn = int(np.sum(~pred & yb))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1,
            "positive_rate": float(pred.mean()) if pred.size else 0.0}


NEVER = 1.01  # a threshold no probability can reach: the label never fires


def choose_threshold(probs: np.ndarray, y: np.ndarray, rule: str,
                     target: float | None = None) -> tuple[float, str]:
    """Pick a probability threshold on validation data. Returns (threshold, note)."""
    c = pr_curve(probs, y)
    if c.n_pos == 0:
        return NEVER, "no positive examples in validation data; label disabled"
    p, r = c.precision, c.recall
    if rule == "max_f1":
        f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
        i = int(np.argmax(f1))
        return float(c.thresholds[i]), f"best F1 {f1[i]:.3f}"
    if target is None:
        raise ValueError(f"rule {rule} needs a target")
    if rule == "min_recall":
        ok = np.nonzero(r >= target - 1e-12)[0]
        i = int(ok[0])  # highest threshold (curve is in decreasing threshold order)
        return float(c.thresholds[i]), f"recall {r[i]:.3f} at precision {p[i]:.3f}"
    if rule == "min_precision":
        ok = np.nonzero(p >= target - 1e-12)[0]
        if ok.size == 0:
            return NEVER, f"precision {target} is never reached; label disabled"
        i = int(ok[-1])  # lowest threshold that still meets the precision target
        return float(c.thresholds[i]), f"precision {p[i]:.3f} at recall {r[i]:.3f}"
    raise ValueError(f"unknown rule {rule!r}")
