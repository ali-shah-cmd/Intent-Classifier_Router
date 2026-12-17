"""Config loading. Torch-free so tests and tools can use it anywhere."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str | Path) -> Path:
    """Relative paths in configs and CLI flags are taken from the project root."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    hidden: int = 384
    layers: int = 8
    heads: int = 6
    ffn: int = 1536
    max_len: int = 128
    dropout: float = 0.1
    attn_dropout: float = 0.1
    layer_norm_eps: float = 1e-6
    pad_id: int = 0
    unk_id: int = 1
    cls_id: int = 2
    sep_id: int = 3
    mask_id: int = 4
    gen_layers: int = 3
    gen_heads: int = 6
    gen_ffn: int = 768
    param_budget: int = 30_000_000

    def __post_init__(self) -> None:
        if self.hidden % self.heads != 0:
            raise ValueError(f"hidden ({self.hidden}) must be divisible by heads ({self.heads})")
        if self.hidden % self.gen_heads != 0:
            raise ValueError(f"hidden ({self.hidden}) must be divisible by gen_heads ({self.gen_heads})")
        if not 0 < self.vocab_size <= 65535:
            # token ids are stored as uint16 on disk
            raise ValueError("vocab_size must be in 1..65535")
        if self.max_len < 8:
            raise ValueError("max_len must be at least 8")
        ids = [self.pad_id, self.unk_id, self.cls_id, self.sep_id, self.mask_id]
        if len(set(ids)) != len(ids) or any(not 0 <= i < self.vocab_size for i in ids):
            raise ValueError("special token ids must be distinct and inside the vocabulary")

    @property
    def special_ids(self) -> list[int]:
        return [self.pad_id, self.unk_id, self.cls_id, self.sep_id, self.mask_id]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        types = {f.name: f.type for f in fields(cls)}
        unknown = set(data) - set(types)
        if unknown:
            raise ValueError(f"unknown model config keys: {sorted(unknown)}")
        clean: dict[str, Any] = {}
        for k, v in data.items():
            # YAML reads "1e-6" (no dot) as a string, so coerce to the declared type
            t = types[k]
            if t in ("int", int):
                if isinstance(v, float) and not v.is_integer():
                    raise ValueError(f"{k} must be an integer, got {v}")
                clean[k] = int(float(v)) if isinstance(v, str) else int(v)
            elif t in ("float", float):
                clean[k] = float(v)
            else:
                clean[k] = v
        return cls(**clean)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelConfig":
        return cls.from_dict(load_yaml(path))
