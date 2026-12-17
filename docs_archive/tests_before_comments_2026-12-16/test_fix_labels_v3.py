"""fix_labels_v3.py: Midjourney override and near-duplicate cap."""


def test_override_and_cap():
    import fix_labels_v3 as f

    mj = 'As a prompt generator for a generative AI called "Midjourney", you will create image prompts. ' + "x" * 50
    rows = [{"text": mj + f" concept {i}", "labels": {"unsafe": 1.0, "needs_code": 0.0}} for i in range(12)]
    rows += [{"text": f"short distinct prompt {i}", "labels": {"unsafe": 1.0}} for i in range(3)]
    hits = f.apply_overrides(rows)
    assert hits["midjourney_prompt_generator"] == 12
    assert all(r["labels"]["unsafe"] == 0.0 and r["labels"]["needs_code"] == 0.0 for r in rows[:12])
    assert all(r["labels"]["unsafe"] == 1.0 for r in rows[12:])          # other prompts untouched

    kept, capped = f.cap_groups(rows, chars=100, max_per_group=5)
    assert len(kept) == 5 + 3 and len(capped) == 1 and capped[0][0] == 12
    again, _ = f.cap_groups(rows, chars=100, max_per_group=5)
    assert [r["text"] for r in kept] == [r["text"] for r in again]         # deterministic


def test_cap_keeps_never_pretrained_first():
    import fix_labels_v3 as f

    base = "Write a current and up to date guide for my travel book about the following city please: " + "y" * 20
    texts = [base + f" city {i}" for i in range(3000)]
    clean = [t for t in texts if f.pretrain_val(t)]
    assert clean
    kept, _ = f.cap_groups([{"text": t, "labels": {}} for t in texts], chars=100, max_per_group=len(clean))
    assert sorted(r["text"] for r in kept) == sorted(clean)
