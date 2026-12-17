# ================================================================================================
# WHAT THIS FILE DOES
#   Reads the YAML settings files in configs/ and checks the model settings before anything runs.
#   - PROJECT_ROOT / resolve(): turn short paths such as "configs/model.yaml" into full paths inside
#     the project folder, so every script works no matter which folder you start it from.
#   - load_yaml(): read a .yaml file into a Python dictionary.
#   - ModelConfig: the "spec sheet" of the v1/v2 model (width, layers, heads, vocabulary, context
#     length, special token ids, the 30M budget). It refuses impossible values (e.g. hidden size not
#     divisible by heads) and misspelled setting names, so mistakes fail in the first second instead
#     of hours into training. The defaults in the class are only fallbacks: the YAML values win.
# USED FOR: almost every script (paths and settings); config_v3.py builds on ModelConfig.
# NEEDS: pyyaml only (no PyTorch), so tests and the deployed router can use it.
# ================================================================================================
"""Config loading. Torch-free so tests and tools can use it anywhere."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---- resolve() -----------------------------------------------------------------------------------
# What it does: Turns a path from a config or a command (e.g. 'configs/model_v3.yaml') into a full
#               path inside the project folder, so scripts work from any directory.
# Used by: benchmark.py, build_corpus.py, build_nemotron_labels.py, build_weak_labels.py,
#          calibrate.py, check_budget.py, check_budget_v3.py, evaluate_review.py, evaluate_v3.py,
#          export_onnx.py, export_onnx_v3.py, extract_prompts.py, finetune.py, finetune_v3.py,
#          finetune_v3b.py, fix_labels_v3.py, fix_labels_v4.py, latency_probe.py, make_splits.py,
#          make_splits_v2.py, outcome_label.py, pretrain.py, pretrain_v3.py, route.py,
#          teacher_label.py, teacher_label_v2.py, tokenize_corpus.py, train_tokenizer.py
def resolve(path: str | Path) -> Path:
    """Relative paths in configs and CLI flags are taken from the project root."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


# ---- load_yaml() ---------------------------------------------------------------------------------
# What it does: Reads a .yaml settings file and returns it as a Python dictionary.
# Used by: build_corpus.py, finetune.py, finetune_v3.py, finetune_v3b.py, labels.py, pretrain.py,
#          pretrain_v3.py, tokenize_corpus.py, train_tokenizer.py; inside this file: ModelConfig
def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


# ---- class ModelConfig ---------------------------------------------------------------------------
# What it does: Holds the size settings of the v1/v2 model (hidden size, layers, heads, vocabulary,
#               context length, special token ids, 30M budget) and checks they make sense.
# Used by: budget.py, check_budget.py, config_v3.py, export_onnx.py, finetune.py, latency_probe.py,
#          model.py, pretrain.py, tokenize_corpus.py, train_tokenizer.py; tests: test_budget.py,
#          test_model_torch.py, test_model_v3.py, test_pipeline_smoke.py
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

    # Runs automatically after the settings are filled in; stops with a clear error if a value is
    # impossible (e.g. hidden size not divisible by the number of heads).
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

    # The ids of the five special tokens ([PAD], [UNK], [CLS], [SEP], [MASK]) as a list.
    @property
    def special_ids(self) -> list[int]:
        return [self.pad_id, self.unk_id, self.cls_id, self.sep_id, self.mask_id]

    # Returns all settings as a dictionary (saved inside checkpoints, so a checkpoint knows which
    # model it belongs to).
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    # Builds the settings object from a dictionary: refuses unknown keys and converts values to the
    # right type (e.g. the text '1e-6' to a number).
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

    # Builds the settings object from a .yaml file such as configs/model.yaml.
    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelConfig":
        return cls.from_dict(load_yaml(path))
