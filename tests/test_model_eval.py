from vbench.model_eval import extract_code, extract_number, run, summarise, wilson
from vbench.tasks import CODE, MATH


def fake_perfect(prompt, i):
    for tid, (src, _) in CODE.items():
        pass
    return "unused"


def make_model(code_ok=True):
    # answers by looking up which task the prompt belongs to
    from vbench.tasks import DESC

    def gen(prompt, i):
        for tid, d in DESC.items():
            if d in prompt:
                return "```python\n" + (CODE[tid][0] if code_ok else "def f(*a):\n    return 0") + "\n```"
        for tid, (q, truth) in MATH.items():
            if q in prompt:
                return f"The answer is\n{truth if code_ok else truth + 1}"
        raise AssertionError(prompt)

    return gen


def test_perfect_model_scores_everything():
    s = summarise(run(make_model(True)))
    assert s["code"]["passed"] == 19 and s["math"]["passed"] == 20


def test_bad_model_failure_modes():
    s = summarise(run(make_model(False)))
    assert s["code"]["passed"] == 0 and s["code"]["failure_modes"] == {"wrong_answer": 19}
    assert s["math"]["failure_modes"] == {"wrong_answer": 20}


def test_failure_labels():
    rows = run(lambda p, i: "no code here", tasks={"gcd_list"})
    assert rows[0]["failure_mode"] == "no_code_block"
    rows = run(lambda p, i: "```python\ndef f(:\n```", tasks={"gcd_list"})
    assert rows[0]["failure_mode"] == "syntax_error"
    rows = run(lambda p, i: "```python\ndef f(xs):\n    raise ValueError\n```", tasks={"gcd_list"})
    assert rows[0]["failure_mode"] == "runtime_error"
    rows = run(lambda p, i: "```python\ndef f(xs):\n    while True: pass\n```", tasks={"gcd_list"})
    assert rows[0]["failure_mode"] == "timeout"


def test_extractors_and_ci():
    assert extract_code("x\n```python\ndef f(): pass\n```") == "def f(): pass"
    assert extract_number("so 3/4.") is not None and extract_number("none") is None
    lo, hi = wilson(10, 20)
    assert 0.29 < lo < 0.30 and 0.70 < hi < 0.71
