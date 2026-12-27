from fractions import Fraction

from vbench import contamination as C
from vbench.tasks import CODE
from vbench.verifiers import mutants, verify_code, verify_math


def test_all_references_pass():
    assert all(verify_code(s, t) for s, t in CODE.values())


def test_wrong_and_hanging_solutions_fail():
    s, t = CODE["gcd_list"]
    assert not verify_code("def f(xs):\n    return 1", t)
    assert not verify_code("def f(xs):\n    while True: pass", t, timeout=1.0)
    assert not verify_code("def f(xs):\n    raise ValueError", t)


def test_mutants_are_generated_and_mostly_killed():
    s, t = CODE["binary_search"]
    ms = mutants(s)
    assert len(ms) >= 5
    assert sum(not verify_code(m, t) for m in ms) >= len(ms) - 2


def test_math_forms():
    assert verify_math("800/2", Fraction(400)) and verify_math("1,000", Fraction(1000))
    assert not verify_math("401", Fraction(400)) and not verify_math("abc", Fraction(400))
    assert not verify_math("0.1111111", Fraction(1, 9))


def test_contamination_flags_copied_code_not_novel_code():
    import heapq
    import inspect

    corpus = {g for g in C.ngrams(C.tokens(inspect.getsource(heapq)))}
    assert C.overlap(inspect.getsource(heapq.merge), corpus) > 0.9
    assert C.overlap(CODE["to_roman"][0], corpus) < 0.2


def test_canary():
    assert C.has_canary("x " + C.CANARY) and not C.has_canary("hello")
