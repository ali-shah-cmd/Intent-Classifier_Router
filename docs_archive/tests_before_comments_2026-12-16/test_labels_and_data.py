import numpy as np
import pytest

from frontdoor.config import PROJECT_ROOT
from frontdoor.data import merge_label_dicts, read_jsonl, split_of, text_id, write_jsonl
from frontdoor.labels import LabelSet, positive_weights


@pytest.fixture
def labels():
    return LabelSet.from_yaml(PROJECT_ROOT / "configs" / "labels.yaml")


def test_label_file(labels):
    assert labels.names == ["simple_factual", "needs_code", "needs_rag",
                            "complex_reasoning", "unsafe", "local_ok"]
    assert [s.name for s in labels.teacher_specs] == labels.names[:-1]
    unsafe = labels.specs[labels.index["unsafe"]]
    assert unsafe.rule == "min_recall" and unsafe.target == 0.97
    assert labels.routing["unsafe_action"] == "block"


def test_encode_masks_unknown(labels):
    y, m = labels.encode({"needs_code": 1, "unsafe": 0.25, "needs_rag": None, "simple_factual": False})
    i = labels.index
    assert y[i["needs_code"]] == 1.0 and m[i["needs_code"]] == 1.0
    assert y[i["unsafe"]] == 0.25 and m[i["unsafe"]] == 1.0
    assert m[i["needs_rag"]] == 0.0
    assert y[i["simple_factual"]] == 0.0 and m[i["simple_factual"]] == 1.0
    assert m[i["local_ok"]] == 0.0


def test_encode_rejects_bad_input(labels):
    with pytest.raises(KeyError):
        labels.encode({"needs_kode": 1})
    with pytest.raises(ValueError):
        labels.encode({"unsafe": 1.5})
    with pytest.raises(ValueError):
        labels.encode({"unsafe": float("nan")})
    with pytest.raises(TypeError):
        labels.encode({"unsafe": "yes"})


def test_positive_weights():
    t = np.array([[1, 0], [0, 0], [0, 0], [0, 1]], dtype=np.float32)
    m = np.array([[1, 1], [1, 1], [1, 1], [1, 0]], dtype=np.float32)
    w = positive_weights(t, m, max_weight=10)
    assert w[0] == pytest.approx(3.0)     # 1 positive, 3 negatives
    assert w[1] == pytest.approx(3.0)     # its only positive is masked -> 3 negatives / max(0,1)
    assert positive_weights(t, m, max_weight=2)[0] == 2.0


def test_text_id_and_split_are_stable():
    assert text_id("Hello   World") == text_id("hello world")
    s = split_of("What is 2+2?", 0.05, 0.05)
    assert s == split_of("what is 2+2?", 0.05, 0.05)
    splits = [split_of(f"prompt {i}", 0.1, 0.1) for i in range(5000)]
    frac_val = splits.count("val") / len(splits)
    frac_test = splits.count("test") / len(splits)
    assert 0.08 < frac_val < 0.12 and 0.08 < frac_test < 0.12
    with pytest.raises(ValueError):
        split_of("x", 0.6, 0.5)


def test_merge_label_dicts():
    a = {"needs_code": 1, "unsafe": None}
    b = {"needs_code": 0, "unsafe": 0, "local_ok": 0.8}
    m = merge_label_dicts(a, b)
    assert m == {"needs_code": 0.5, "unsafe": 0, "local_ok": 0.8}


def test_jsonl_roundtrip(tmp_path):
    rows = [{"text": "héllo ✓", "labels": {"unsafe": 0}}, {"text": "b"}]
    p = tmp_path / "x" / "a.jsonl"
    assert write_jsonl(p, rows) == 2
    assert list(read_jsonl(p)) == rows
