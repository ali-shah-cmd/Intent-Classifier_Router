"""Text -> model inputs (torch-free, used by training and by the deployed router).

Long prompts are cut to the first `head_tokens` plus the last remaining
tokens, because the intent is usually stated at the start of a prompt and the
actual question often sits at the end (after pasted code or documents).
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def head_tail_truncate(ids: Sequence[int], max_body: int, head_tokens: int) -> list[int]:
    """Keep at most `max_body` ids: the first `head` and the last `max_body - head`."""
    if max_body <= 0:
        return []
    ids = list(ids)
    if len(ids) <= max_body:
        return ids
    head = max(0, min(head_tokens, max_body))
    tail = max_body - head
    return ids[:head] + (ids[len(ids) - tail:] if tail > 0 else [])


def build_inputs(ids: Sequence[int], max_len: int, head_tokens: int,
                 cls_id: int, sep_id: int) -> list[int]:
    """[CLS] + truncated ids + [SEP]; never longer than max_len."""
    body = head_tail_truncate(ids, max_len - 2, head_tokens)
    return [cls_id] + body + [sep_id]


def pad_batch(seqs: Sequence[Sequence[int]], pad_id: int,
              pad_to: int | None = None) -> tuple[list[list[int]], list[list[int]]]:
    """Right-pad to the longest sequence (or `pad_to`). Returns (ids, attention_mask)."""
    if not seqs:
        return [], []
    width = max(len(s) for s in seqs)
    if pad_to is not None:
        if pad_to < width:
            raise ValueError(f"pad_to={pad_to} is shorter than the longest sequence ({width})")
        width = pad_to
    ids, mask = [], []
    for s in seqs:
        n = len(s)
        ids.append(list(s) + [pad_id] * (width - n))
        mask.append([1] * n + [0] * (width - n))
    return ids, mask


class _Encoding(Protocol):
    ids: list[int]


class _Tokenizer(Protocol):
    def encode(self, sequence: str, add_special_tokens: bool = True) -> _Encoding: ...
    def encode_batch(self, inputs: list[str], add_special_tokens: bool = True) -> list[_Encoding]: ...
    def token_to_id(self, token: str) -> int | None: ...
    def get_vocab_size(self) -> int: ...


class TextEncoder:
    """Wraps a `tokenizers.Tokenizer` and applies head+tail truncation."""

    def __init__(self, tokenizer: _Tokenizer, max_len: int, head_tokens: int,
                 expected_special_ids: Sequence[int] | None = None):
        self.tok = tokenizer
        self.max_len = max_len
        self.head_tokens = head_tokens
        ids = [tokenizer.token_to_id(t) for t in SPECIAL_TOKENS]
        if any(i is None for i in ids):
            raise ValueError(f"tokenizer is missing special tokens {SPECIAL_TOKENS}")
        self.pad_id, self.unk_id, self.cls_id, self.sep_id, self.mask_id = ids
        if expected_special_ids is not None and list(expected_special_ids) != ids:
            raise ValueError(
                f"tokenizer special ids {ids} do not match the model config {list(expected_special_ids)}"
            )

    @classmethod
    def from_file(cls, path: str | Path, max_len: int, head_tokens: int,
                  expected_special_ids: Sequence[int] | None = None) -> "TextEncoder":
        from tokenizers import Tokenizer  # imported lazily so tests run without it
        return cls(Tokenizer.from_file(str(path)), max_len, head_tokens, expected_special_ids)

    def encode(self, text: str) -> list[int]:
        raw = self.tok.encode(text, add_special_tokens=False).ids
        return build_inputs(raw, self.max_len, self.head_tokens, self.cls_id, self.sep_id)

    def encode_many(self, texts: Sequence[str], chunk: int = 1024) -> list[list[int]]:
        out: list[list[int]] = []
        for i in range(0, len(texts), chunk):
            encs = self.tok.encode_batch(list(texts[i:i + chunk]), add_special_tokens=False)
            out.extend(build_inputs(e.ids, self.max_len, self.head_tokens, self.cls_id, self.sep_id)
                       for e in encs)
        return out
