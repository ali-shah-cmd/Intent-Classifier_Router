# ==================================================================================================
# Tests frontdoor/encoding.py: turning text into token ids for the model (cutting long prompts,
# adding [CLS]/[SEP], padding) and checking the tokenizer's special ids.
# Not imported by any project file; pytest finds it because its name starts with test_.
# ==================================================================================================
import pytest

from frontdoor.encoding import SPECIAL_TOKENS, TextEncoder, build_inputs, head_tail_truncate, pad_batch


# ---- test_head_tail_short_input_unchanged() ----------------------------------------------------------
# What it checks: A prompt that is already short enough must not be changed.
# Tests: encoding.head_tail_truncate()
def test_head_tail_short_input_unchanged():
    assert head_tail_truncate([1, 2, 3], 10, 4) == [1, 2, 3]


# ---- test_head_tail_keeps_start_and_end() ------------------------------------------------------------
# What it checks: A long prompt (100 tokens cut to 10) keeps the first 6 and the last 4 tokens.
# Tests: encoding.head_tail_truncate()
def test_head_tail_keeps_start_and_end():
    ids = list(range(100))
    out = head_tail_truncate(ids, 10, 6)
    assert out == [0, 1, 2, 3, 4, 5, 96, 97, 98, 99]


# ---- test_head_tail_head_larger_than_body() ----------------------------------------------------------
# What it checks: If the 'head' setting is bigger than the space available, it just keeps the first tokens.
# Tests: encoding.head_tail_truncate()
def test_head_tail_head_larger_than_body():
    assert head_tail_truncate(list(range(20)), 5, 96) == [0, 1, 2, 3, 4]


# ---- test_head_tail_zero_head() ----------------------------------------------------------------------
# What it checks: With head 0 it keeps only the last tokens.
# Tests: encoding.head_tail_truncate()
def test_head_tail_zero_head():
    assert head_tail_truncate(list(range(20)), 3, 0) == [17, 18, 19]


# ---- test_build_inputs_never_exceeds_max_len() -------------------------------------------------------
# What it checks: For many prompt lengths, the result always starts with [CLS] (id 2), ends with [SEP] (id 3)
#   and is never longer than max_len.
# Tests: encoding.build_inputs()
def test_build_inputs_never_exceeds_max_len():
    for n in (0, 1, 50, 126, 127, 500):
        out = build_inputs(list(range(10, 10 + n)), 128, 96, cls_id=2, sep_id=3)
        assert len(out) == min(n, 126) + 2
        assert out[0] == 2 and out[-1] == 3


# ---- test_pad_batch() --------------------------------------------------------------------------------
# What it checks: Shorter prompts in a batch are padded with 0s and get mask 0 there; asking for a size that is
#   too small raises an error.
# Tests: encoding.pad_batch()
def test_pad_batch():
    ids, mask = pad_batch([[5, 6, 7], [8]], pad_id=0)
    assert ids == [[5, 6, 7], [8, 0, 0]]
    assert mask == [[1, 1, 1], [1, 0, 0]]
    with pytest.raises(ValueError):
        pad_batch([[1, 2, 3]], 0, pad_to=2)


# ---- _Enc --------------------------------------------------------------------------------------------
# What it does: Helper: a tiny stand-in for the tokenizer's result object (just holds .ids).
# Used: used only by FakeTokenizer below
class _Enc:
    def __init__(self, ids):
        self.ids = ids


# ---- FakeTokenizer -----------------------------------------------------------------------------------
# What it does: Helper: a fake tokenizer that splits on spaces, with the 5 special tokens at ids 0-4,
#   so TextEncoder can be tested without the real tokenizer file.
# Used: used by the two TextEncoder tests below
class FakeTokenizer:
    """Whitespace tokenizer with the 5 specials at ids 0..4."""

    def __init__(self):
        self.vocab = {t: i for i, t in enumerate(SPECIAL_TOKENS)}

    def _id(self, w):
        return self.vocab.setdefault(w, len(self.vocab))

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return _Enc([self._id(w) for w in text.split()])

    def encode_batch(self, texts, add_special_tokens=True):
        return [self.encode(t, add_special_tokens) for t in texts]

    def token_to_id(self, tok):
        return self.vocab.get(tok)

    def get_vocab_size(self):
        return len(self.vocab)


# ---- test_text_encoder_with_fake_tokenizer() ---------------------------------------------------------
# What it checks: Checks TextEncoder cuts a long text to max_len with [CLS]/[SEP], and that encoding a batch gives the
#   same result as encoding one by one.
# Tests: encoding.TextEncoder.encode(), encode_many()
def test_text_encoder_with_fake_tokenizer():
    enc = TextEncoder(FakeTokenizer(), max_len=8, head_tokens=4, expected_special_ids=[0, 1, 2, 3, 4])
    out = enc.encode("a b c d e f g h i j")
    assert len(out) == 8 and out[0] == 2 and out[-1] == 3
    batch = enc.encode_many(["a b", "a b c d e f g h i j"], chunk=1)
    assert batch[0] == [2, enc.tok.vocab["a"], enc.tok.vocab["b"], 3]
    assert batch[1] == out


# ---- test_text_encoder_rejects_mismatched_ids() ------------------------------------------------------
# What it checks: If the tokenizer's special ids are in a different order than the model expects, it must refuse.
#   This protects against using the wrong tokenizer with a model.
# Tests: encoding.TextEncoder
def test_text_encoder_rejects_mismatched_ids():
    with pytest.raises(ValueError):
        TextEncoder(FakeTokenizer(), 8, 4, expected_special_ids=[1, 0, 2, 3, 4])
