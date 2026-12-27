from fractions import Fraction

import pytest

from vbench.answers import REVIEW, final_answer
from vbench.audit import fixtures
from vbench.tasks import MATH


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        ("20", 20),
        ("\\[\n\\frac{99}{100}\n\\]", Fraction(99, 100)),
        ("-\\frac{1}{2}", Fraction(-1, 2)),
        ("Area = 84\n\nThe final answer is: $\\boxed{84}$", 84),
        ("x = 6", 6),
        ("n^2\n\nSo the sum is:\n\n20^2 = 400", 400),
        ("**Answer:** 1,800 degrees", 1800),
        ("Answer: 24\nConfidence: 0.8", 24),
        ("So, the value of C(10, 4) is 210.", 210),
    ],
)
def test_reads_the_stated_answer(reply, answer):
    assert final_answer(reply)[0] == answer


@pytest.mark.parametrize("reply", ["", "I am not sure.", "1, 2, 5, 6", "The answer is 4. No, the answer is 5."])
def test_does_not_guess(reply):
    assert final_answer(reply) == (None, REVIEW)


def test_numbers_repeated_from_the_question_are_not_answers():
    question = "Number of primes below 50"
    assert final_answer("There are 15 primes below 50.", question)[0] == 15
    assert final_answer("There are 15 primes below 50, or 16.", question)[0] is None


def test_constructed_notes_that_fooled_version_one_are_read_correctly():
    for _, truth in MATH.values():
        for reply, correct in fixtures(truth).values():
            assert (final_answer(reply)[0] == truth) is correct


def test_model_client_retries_server_errors(monkeypatch):
    import io
    import urllib.error

    from vbench import model_eval

    calls = []

    def flaky(request, timeout):
        calls.append(request)
        if len(calls) < 3:
            raise urllib.error.HTTPError("http://x", 500, "loading", {}, None)
        return io.BytesIO(b'{"response": "42"}')

    monkeypatch.setattr(model_eval.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(model_eval.time, "sleep", lambda _: None)
    assert model_eval.ollama("m", "q") == "42"
    assert len(calls) == 3
