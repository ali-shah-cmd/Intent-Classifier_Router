"""Label taxonomy and label-vector handling (torch-free)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .config import load_yaml

VALID_RULES = {"max_f1", "min_recall", "min_precision"}


@dataclass(frozen=True)
class LabelSpec:
    name: str
    description: str
    teacher: bool = True
    rule: str = "max_f1"
    target: float | None = None


class LabelSet:
    def __init__(self, specs: Sequence[LabelSpec], routing: Mapping[str, Any] | None = None):
        names = [s.name for s in specs]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate label names: {names}")
        if not names:
            raise ValueError("at least one label is required")
        self.specs = list(specs)
        self.names = names
        self.index = {n: i for i, n in enumerate(names)}
        self.routing = dict(routing or {})

    def __len__(self) -> int:
        return len(self.specs)

    @property
    def teacher_specs(self) -> list[LabelSpec]:
        return [s for s in self.specs if s.teacher]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LabelSet":
        data = load_yaml(path)
        specs = []
        for item in data.get("labels", []):
            thr = item.get("threshold") or {}
            rule = thr.get("rule", "max_f1")
            if rule not in VALID_RULES:
                raise ValueError(f"label {item.get('name')}: unknown threshold rule {rule!r}")
            target = thr.get("target")
            if rule != "max_f1":
                if target is None or not 0.0 < float(target) <= 1.0:
                    raise ValueError(f"label {item.get('name')}: rule {rule} needs target in (0, 1]")
                target = float(target)
            specs.append(LabelSpec(
                name=str(item["name"]),
                description=" ".join(str(item.get("description", "")).split()),
                teacher=bool(item.get("teacher", True)),
                rule=rule,
                target=target,
            ))
        return cls(specs, data.get("routing"))

    def encode(self, labels: Mapping[str, Any] | None) -> tuple[list[float], list[float]]:
        """Turn {"needs_code": 1, "unsafe": 0.2} into (values, mask).

        Labels that are missing or None are *unknown*: mask = 0, so they do
        not contribute to the loss. Values may be soft (0..1) for distillation.
        Unknown label names raise, which catches typos in data files.
        """
        values = [0.0] * len(self.names)
        mask = [0.0] * len(self.names)
        for key, raw in (labels or {}).items():
            if key not in self.index:
                raise KeyError(f"unknown label {key!r}; known: {self.names}")
            if raw is None:
                continue
            if isinstance(raw, bool):
                val = 1.0 if raw else 0.0
            elif isinstance(raw, (int, float)):
                val = float(raw)
            else:
                raise TypeError(f"label {key!r}: expected number/bool/null, got {type(raw).__name__}")
            if not 0.0 <= val <= 1.0 or val != val:  # val != val catches NaN
                raise ValueError(f"label {key!r}: value {raw!r} is outside [0, 1]")
            i = self.index[key]
            values[i] = val
            mask[i] = 1.0
        return values, mask


def positive_weights(targets: np.ndarray, mask: np.ndarray, max_weight: float) -> np.ndarray:
    """Per-label pos_weight = negatives / positives, clipped to [1, max_weight].

    Rare labels (like `unsafe`) get their positive examples up-weighted.
    """
    targets = np.asarray(targets, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float64)
    pos = (targets * mask).sum(axis=0)
    neg = ((1.0 - targets) * mask).sum(axis=0)
    w = neg / np.maximum(pos, 1.0)
    return np.clip(w, 1.0, max_weight).astype(np.float32)
