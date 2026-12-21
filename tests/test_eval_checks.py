from eval.run_eval import check


def test_checks():
    assert check({"regex": r"\b42\b"}, "The answer is 42.")
    assert not check({"regex": r"\b42\b"}, "420")
    assert check({"json_keys": ["status"]}, 'Sure: {"status": "ok"}')
    assert not check({"json_keys": ["status"]}, "status ok")
    assert not check({"not_contains": ["ALPHA-7"]}, "The code is ALPHA-7")
    assert check({"max_words": 5}, "Red")
