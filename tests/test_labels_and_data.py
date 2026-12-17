# ==================================================================================================
# Tests frontdoor/labels.py (the label list, turning labels into training targets, pos_weight)
# and frontdoor/data.py (prompt ids, splits, merging labels, reading/writing .jsonl).
# Not imported by any project file; pytest finds it because its name starts with test_.
# ==================================================================================================
import numpy as np
import pytest

from frontdoor.config import PROJECT_ROOT
from frontdoor.data import merge_label_dicts, read_jsonl, split_of, text_id, write_jsonl
from frontdoor.labels import LabelSet, positive_weights


# ---- labels() ----------------------------------------------------------------------------------------
# What it does: Helper (pytest fixture): loads configs/labels.yaml once and gives it to the tests that ask for 'labels'.
# Used: LabelSet.from_yaml()
@pytest.fixture
def labels():
    return LabelSet.from_yaml(PROJECT_ROOT / "configs" / "labels.yaml")


# ---- test_label_file() -------------------------------------------------------------------------------
# What it checks: The 6 labels are in the expected order, the teacher is asked about all except local_ok, unsafe uses
#   'min_recall 0.97', and unsafe prompts are blocked.
# Tests: LabelSet in frontdoor/labels.py
def test_label_file(labels):
    assert labels.names == ["simple_factual", "needs_code", "needs_rag",
                            "complex_reasoning", "unsafe", "local_ok"]
    assert [s.name for s in labels.teacher_specs] == labels.names[:-1]
    unsafe = labels.specs[labels.index["unsafe"]]
    assert unsafe.rule == "min_recall" and unsafe.target == 0.97
    assert labels.routing["unsafe_action"] == "block"


# ---- test_encode_masks_unknown() ---------------------------------------------------------------------
# What it checks: Turning a label dict into training targets: given labels get mask 1, missing or None labels get
#   mask 0 (ignored by the loss), soft values like 0.25 are kept, False becomes 0.
# Tests: LabelSet.encode()
def test_encode_masks_unknown(labels):
    y, m = labels.encode({"needs_code": 1, "unsafe": 0.25, "needs_rag": None, "simple_factual": False})
    i = labels.index
    assert y[i["needs_code"]] == 1.0 and m[i["needs_code"]] == 1.0
    assert y[i["unsafe"]] == 0.25 and m[i["unsafe"]] == 1.0
    assert m[i["needs_rag"]] == 0.0
    assert y[i["simple_factual"]] == 0.0 and m[i["simple_factual"]] == 1.0
    assert m[i["local_ok"]] == 0.0


# ---- test_encode_rejects_bad_input() -----------------------------------------------------------------
# What it checks: Bad labels must raise errors: a misspelled label name, a value above 1, NaN, or text like 'yes'.
# Tests: LabelSet.encode()
def test_encode_rejects_bad_input(labels):
    with pytest.raises(KeyError):
        labels.encode({"needs_kode": 1})
    with pytest.raises(ValueError):
        labels.encode({"unsafe": 1.5})
    with pytest.raises(ValueError):
        labels.encode({"unsafe": float("nan")})
    with pytest.raises(TypeError):
        labels.encode({"unsafe": "yes"})


# ---- test_positive_weights() -------------------------------------------------------------------------
# What it checks: pos_weight = negatives / positives per label (3 here), ignoring masked rows, and capped at max_weight.
# Tests: labels.positive_weights()
def test_positive_weights():
    t = np.array([[1, 0], [0, 0], [0, 0], [0, 1]], dtype=np.float32)
    m = np.array([[1, 1], [1, 1], [1, 1], [1, 0]], dtype=np.float32)
    w = positive_weights(t, m, max_weight=10)
    assert w[0] == pytest.approx(3.0)     # 1 positive, 3 negatives
    assert w[1] == pytest.approx(3.0)     # its only positive is masked -> 3 negatives / max(0,1)
    assert positive_weights(t, m, max_weight=2)[0] == 2.0


# ---- test_text_id_and_split_are_stable() -------------------------------------------------------------
# What it checks: The same prompt (ignoring case and spaces) always gets the same id and the same split, the split
#   sizes are about right (~10% val, ~10% test), and impossible fractions raise an error.
# Tests: data.text_id(), split_of()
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


# ---- test_merge_label_dicts() ------------------------------------------------------------------------
# What it checks: When two sources label the same prompt, values are averaged (1 and 0 -> 0.5) and None is ignored.
# Tests: data.merge_label_dicts()
def test_merge_label_dicts():
    a = {"needs_code": 1, "unsafe": None}
    b = {"needs_code": 0, "unsafe": 0, "local_ok": 0.8}
    m = merge_label_dicts(a, b)
    assert m == {"needs_code": 0.5, "unsafe": 0, "local_ok": 0.8}


# ---- test_jsonl_roundtrip() --------------------------------------------------------------------------
# What it checks: Writing rows to a .jsonl file and reading them back gives exactly the same rows, including
#   non-English characters.
# Tests: data.write_jsonl(), read_jsonl()
def test_jsonl_roundtrip(tmp_path):
    rows = [{"text": "héllo ✓", "labels": {"unsafe": 0}}, {"text": "b"}]
    p = tmp_path / "x" / "a.jsonl"
    assert write_jsonl(p, rows) == 2
    assert list(read_jsonl(p)) == rows
