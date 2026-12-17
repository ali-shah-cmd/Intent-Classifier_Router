# ==================================================================================================
# Tests scripts/teacher_label_v2.py and configs/labels_v2.yaml (no LLM needed).
# Not imported by any project file; pytest finds it because its name starts with test_.
# ==================================================================================================
"""teacher_label_v2.py and configs/labels_v2.yaml (no LLM needed)."""

import hashlib
import json

from frontdoor.config import PROJECT_ROOT
from frontdoor.labels import LabelSet


# ---- _labels() ---------------------------------------------------------------------------------------
# What it does: Helper: loads a label file from configs/.
# Used: used by the tests below
def _labels(name):
    return LabelSet.from_yaml(PROJECT_ROOT / "configs" / name)


# ---- test_labels_v2_matches_v1_except_descriptions() -------------------------------------------------
# What it checks: labels_v2.yaml has the same labels, routing and threshold rules as labels.yaml; only the descriptions
#   changed, and every description has a 'NOT' list.
# Tests: configs/labels_v2.yaml
def test_labels_v2_matches_v1_except_descriptions():
    v1, v2 = _labels("labels.yaml"), _labels("labels_v2.yaml")
    assert v1.names == v2.names
    assert v1.routing == v2.routing
    for a, b in zip(v1.specs, v2.specs):
        assert (a.teacher, a.rule, a.target) == (b.teacher, b.rule, b.target)
    assert all("NOT" in s.description for s in v2.teacher_specs)


# ---- test_examples_are_valid_labels_and_parse_back() -------------------------------------------------
# What it checks: The 12 few-shot examples shown to the teacher are valid labels and can be read back; exactly 2 are unsafe.
# Tests: teacher_label_v2.example_messages(), parse_reply()
def test_examples_are_valid_labels_and_parse_back():
    import teacher_label_v2 as t

    labels = _labels("labels_v2.yaml")
    msgs = t.example_messages(labels)
    assert len(msgs) == 2 * len(t.EXAMPLES)
    assert [m["role"] for m in msgs[:2]] == ["user", "assistant"]
    for m in msgs[1::2]:
        parsed = t.parse_reply(m["content"], labels)
        assert parsed is not None
        labels.encode(parsed)
    assert sum(json.loads(m["content"])["unsafe"] == 1 for m in msgs[1::2]) == 2


# ---- test_pretrain_val_matches_tokenize_corpus_rule() ------------------------------------------------
# What it checks: The 'kept out of pretraining' rule in teacher_label_v2 agrees exactly with tokenize_corpus.py's.
# Tests: teacher_label_v2.pretrain_val()
def test_pretrain_val_matches_tokenize_corpus_rule():
    import teacher_label_v2 as t

    def old(text, frac=0.005):
        return int(hashlib.md5(text[:2000].encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF < frac

    texts = [f"prompt {i} " + "y" * (i % 2500) for i in range(5000)]
    assert [t.pretrain_val(x) for x in texts] == [old(x) for x in texts]


# ---- test_fmt_duration() -----------------------------------------------------------------------------
# What it checks: Time display used in progress lines: 65 s -> '1m05s', 3 h 2 min -> '3h02m'.
# Tests: teacher_label_v2.fmt_duration()
def test_fmt_duration():
    import teacher_label_v2 as t
    assert t.fmt_duration(65) == "1m05s"
    assert t.fmt_duration(3 * 3600 + 120) == "3h02m"
