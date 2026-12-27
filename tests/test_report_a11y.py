from vbench.a11y_check import check, contrast
from vbench.model_eval import run
from vbench.report import build


def rows():
    return run(lambda p, i: "no code", tasks={"gcd_list", "m01"})


def test_report_passes_static_checks():
    assert check(build(rows(), "demo")) == []


def test_checker_catches_problems():
    bad = "<html><head></head><body><h1>a</h1><h3>b</h3><table><tr><th>x</th></tr></table><img src=x></body></html>"
    msgs = " ".join(check(bad))
    for key in ("lang", "title", "heading level skipped", "caption", "alt", "main", "skip"):
        assert key in msgs


def test_contrast_maths():
    assert abs(contrast("#000000", "#ffffff") - 21.0) < 0.01
    assert contrast("#777777", "#ffffff") < 4.6 and contrast("#767676", "#ffffff") > 4.5


def test_html_is_escaped():
    r = run(lambda p, i: "<script>alert(1)</script>", tasks={"m01"})
    assert "<script>alert" not in build(r)
