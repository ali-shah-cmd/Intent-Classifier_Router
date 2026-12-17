# ================================================================================================
# WHAT THIS FILE DOES
#   The one place where prompts become numbers, so training, evaluation and the deployed router all
#   prepare prompts the same way.
#   - The tokenizer splits text into word pieces (ids). [CLS] is put at the start, [SEP] at the end.
#   - Prompts longer than the model can read (1,024 tokens in v3) keep their first 768 and last 254
#     tokens: the request is usually at the start and the actual question at the end.
#   - pad_batch(): makes a batch the same length with [PAD] and returns a mask so padding is ignored.
#   - TextEncoder: loads tokenizer.json and REFUSES a tokenizer whose special-token ids differ from
#     the model's (a wrong tokenizer would silently give garbage scores).
# USED FOR: router.py (every routed prompt), fine-tuning, evaluation and export scripts.
# NEEDS: the tokenizers package (loaded only when needed); no PyTorch.
# ================================================================================================
"""Text -> model inputs (torch-free, used by training and by the deployed router).

Long prompts are cut to the first `head_tokens` plus the last remaining
tokens, because the intent is usually stated at the start of a prompt and the
actual question often sits at the end (after pasted code or documents).
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


# ---- head_tail_truncate() ------------------------------------------------------------------------
# What it does: Shortens a too-long prompt by keeping its beginning and its end (the request is
#               usually at the start, the question at the end).
# Used by: inside this file: build_inputs(); tests: test_encoding.py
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


# ---- build_inputs() ------------------------------------------------------------------------------
# What it does: Adds [CLS] at the start and [SEP] at the end, after truncating, so the result never
#               exceeds max_len.
# Used by: inside this file: TextEncoder; tests: test_encoding.py
def build_inputs(ids: Sequence[int], max_len: int, head_tokens: int,
                 cls_id: int, sep_id: int) -> list[int]:
    """[CLS] + truncated ids + [SEP]; never longer than max_len."""
    body = head_tail_truncate(ids, max_len - 2, head_tokens)
    return [cls_id] + body + [sep_id]


# ---- pad_batch() ---------------------------------------------------------------------------------
# What it does: Makes a batch of prompts the same length by adding [PAD] at the end, and returns a
#               mask that marks the real tokens.
# Used by: evaluate_review.py, evaluate_v3.py, finetune.py, finetune_v3.py, finetune_v3b.py; tests:
#          test_encoding.py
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


# ---- class _Encoding -----------------------------------------------------------------------------
# What it does: Type hint only: describes what the tokenizer returns (a list of ids).
# Used by: inside this file: _Tokenizer
class _Encoding(Protocol):
    ids: list[int]


# ---- class _Tokenizer ----------------------------------------------------------------------------
# What it does: Type hint only: the tokenizer methods this file relies on.
# Used by: inside this file: TextEncoder
class _Tokenizer(Protocol):
    # Description only (no code runs): the tokenizer must turn one text into token ids.
    def encode(self, sequence: str, add_special_tokens: bool = True) -> _Encoding: ...
    # Description only: the tokenizer must turn many texts into token ids at once (faster).
    def encode_batch(self, inputs: list[str], add_special_tokens: bool = True) -> list[_Encoding]: ...
    # Description only: the tokenizer must give the id of a token such as "[CLS]" (None if missing).
    def token_to_id(self, token: str) -> int | None: ...
    # Description only: the tokenizer must say how many tokens it knows (16,384 here).
    def get_vocab_size(self) -> int: ...


# ---- class TextEncoder ---------------------------------------------------------------------------
# What it does: Text -> model input ids, using the trained tokenizer plus head+tail truncation. The
#               one place where prompts become numbers.
# Used by: evaluate_review.py, evaluate_v3.py, export_onnx.py, export_onnx_v3.py, finetune.py,
#          finetune_v3.py, finetune_v3b.py, router.py; tests: test_encoding.py,
#          test_pipeline_smoke.py
class TextEncoder:
    """Wraps a `tokenizers.Tokenizer` and applies head+tail truncation."""

    # Stores the tokenizer and length settings, and checks the special token ids match the model
    # config.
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

    # Loads the tokenizer from artifacts/tokenizer/tokenizer.json.
    @classmethod
    def from_file(cls, path: str | Path, max_len: int, head_tokens: int,
                  expected_special_ids: Sequence[int] | None = None) -> "TextEncoder":
        from tokenizers import Tokenizer  # imported lazily so tests run without it
        return cls(Tokenizer.from_file(str(path)), max_len, head_tokens, expected_special_ids)

    # One prompt -> list of token ids ready for the model.
    def encode(self, text: str) -> list[int]:
        raw = self.tok.encode(text, add_special_tokens=False).ids
        return build_inputs(raw, self.max_len, self.head_tokens, self.cls_id, self.sep_id)

    # Many prompts -> token id lists, tokenized in fast batches.
    def encode_many(self, texts: Sequence[str], chunk: int = 1024) -> list[list[int]]:
        out: list[list[int]] = []
        for i in range(0, len(texts), chunk):
            encs = self.tok.encode_batch(list(texts[i:i + chunk]), add_special_tokens=False)
            out.extend(build_inputs(e.ids, self.max_len, self.head_tokens, self.cls_id, self.sep_id)
                       for e in encs)
        return out
