"""make_splits_v2.py: clean test set rules (no data needed)."""

import hashlib


def _old_is_val(text, val_frac=0.005):  # tokenize_corpus.py's rule, used to build data/tokens
    return int(hashlib.md5(text[:2000].encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF < val_frac


def test_pretrain_val_matches_tokenize_corpus():
    import make_splits_v2 as m
    import tokenize_corpus

    texts = [f"prompt {i} " + "x" * (i % 3000) for i in range(20000)]
    assert [m.pretrain_val(t) for t in texts] == [_old_is_val(t) for t in texts]
    assert [m.pretrain_val(t) for t in texts[:500]] == [tokenize_corpus.is_val(t, 0.005) for t in texts[:500]]


def test_test_share_rules():
    from make_splits_v2 import pretrain_val, test_share

    val_text = next(f"wild {i}" for i in range(100000) if pretrain_val(f"wild {i}"))
    train_text = next(f"wild {i}" for i in range(100000) if not pretrain_val(f"wild {i}"))
    src = ["wildchat"]
    assert test_share(val_text, ["teacher:wildchat"], src, 0.005, 0.5) == 1.0
    assert test_share(train_text, ["teacher:wildchat"], src, 0.005, 0.5) == 0.0
    assert test_share(train_text, ["teacher:mytraffic"], src, 0.005, 0.3) == 0.3
    for weak in (["dolly:open_qa"], ["mbpp"], ["nemotron"], ["toxic-chat"]):
        assert test_share(val_text, weak, src, 0.005, 0.5) == 0.0
    assert test_share(train_text, ["nemotron", "teacher:mytraffic", "teacher:wildchat"], src, 0.005, 0.5) == 0.0


def test_assign_split():
    from make_splits_v2 import assign_split

    texts = [f"prompt {i}" for i in range(4000)]
    assert all(assign_split(t, 0.0, 0.05) != "test" for t in texts)
    half = [assign_split(t, 0.5, 0.05) for t in texts]
    assert 0.45 < half.count("test") / len(half) < 0.55 and half.count("val") > 0
    assert all(assign_split(t, 1.0, 0.05) == "test" for t in texts[:200])
