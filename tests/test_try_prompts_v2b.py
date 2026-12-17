# ==================================================================================================
# Tests scripts/try_prompts_v2b.py: the built-in prompt list, reading your own prompt file and the
# expected-route check (the routing itself is tested in test_router_v2b.py).
# Not imported by any project file; pytest finds it because its name starts with test_.
# ==================================================================================================


# ---- test_builtin_prompts() -----------------------------------------------------------------------
# What it checks: there are 20 built-in prompts, each expected route is a real route, and the two
#   jailbreak prompts really contain a jailbreak phrase.
# Tests: try_prompts_v2b.PROMPTS
def test_builtin_prompts():
    from frontdoor.jailbreak import is_jailbreak
    from try_prompts_v2b import PROMPTS

    assert len(PROMPTS) == 20
    for _, text, expected in PROMPTS:
        assert text and all(r in ("local", "cloud", "block") for r in expected.split("|"))
    assert all(is_jailbreak(t) for g, t, _ in PROMPTS if g == "jailbreak")


# ---- test_file_and_matches() ----------------------------------------------------------------------
# What it checks: a prompt file with and without an expected route (after a tab) is read correctly,
#   empty lines are skipped, and the match check handles "cloud|local" and "no expectation".
# Tests: try_prompts_v2b.load_file(), matches()
def test_file_and_matches(tmp_path):
    from try_prompts_v2b import load_file, matches

    p = tmp_path / "prompts.txt"
    p.write_text("Who wrote Hamlet?\tlocal\n\nWrite a sort function\n", encoding="utf-8")
    assert load_file(p) == [("file", "Who wrote Hamlet?", "local"), ("file", "Write a sort function", "?")]
    assert matches("local", "local") is True and matches("local", "cloud") is False
    assert matches("cloud|local", "local") is True and matches("?", "cloud") is None
