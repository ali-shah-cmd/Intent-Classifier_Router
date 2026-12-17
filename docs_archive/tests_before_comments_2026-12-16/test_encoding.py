import pytest

from frontdoor.encoding import SPECIAL_TOKENS, TextEncoder, build_inputs, head_tail_truncate, pad_batch


def test_head_tail_short_input_unchanged():
    assert head_tail_truncate([1, 2, 3], 10, 4) == [1, 2, 3]


def test_head_tail_keeps_start_and_end():
    ids = list(range(100))
    out = head_tail_truncate(ids, 10, 6)
    assert out == [0, 1, 2, 3, 4, 5, 96, 97, 98, 99]


def test_head_tail_head_larger_than_body():
    assert head_tail_truncate(list(range(20)), 5, 96) == [0, 1, 2, 3, 4]


def test_head_tail_zero_head():
    assert head_tail_truncate(list(range(20)), 3, 0) == [17, 18, 19]


def test_build_inputs_never_exceeds_max_len():
    for n in (0, 1, 50, 126, 127, 500):
        out = build_inputs(list(range(10, 10 + n)), 128, 96, cls_id=2, sep_id=3)
        assert len(out) == min(n, 126) + 2
        assert out[0] == 2 and out[-1] == 3


def test_pad_batch():
    ids, mask = pad_batch([[5, 6, 7], [8]], pad_id=0)
    assert ids == [[5, 6, 7], [8, 0, 0]]
    assert mask == [[1, 1, 1], [1, 0, 0]]
    with pytest.raises(ValueError):
        pad_batch([[1, 2, 3]], 0, pad_to=2)


class _Enc:
    def __init__(self, ids):
        self.ids = ids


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


def test_text_encoder_with_fake_tokenizer():
    enc = TextEncoder(FakeTokenizer(), max_len=8, head_tokens=4, expected_special_ids=[0, 1, 2, 3, 4])
    out = enc.encode("a b c d e f g h i j")
    assert len(out) == 8 and out[0] == 2 and out[-1] == 3
    batch = enc.encode_many(["a b", "a b c d e f g h i j"], chunk=1)
    assert batch[0] == [2, enc.tok.vocab["a"], enc.tok.vocab["b"], 3]
    assert batch[1] == out


def test_text_encoder_rejects_mismatched_ids():
    with pytest.raises(ValueError):
        TextEncoder(FakeTokenizer(), 8, 4, expected_special_ids=[1, 0, 2, 3, 4])
