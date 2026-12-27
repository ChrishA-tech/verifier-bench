import pytest

from vbench.audit import audit, policy
from vbench.tasks import MATH


def test_route():
    for text in ("3/4", " 20\n", "-1.5"):
        assert policy(text)
    for text in ("0/0", "Answer: 4", "4\n5", "1e3", ""):
        assert not policy(text)


def test_review_volume():
    rows = [dict(task=t, kind="math", raw_output=str(v)) for t, (_, v) in MATH.items()]
    report = audit(rows)
    assert report["fixture_review"] == 40
    assert report["unflagged_errors"] == 0
    assert report["real_review"] == []
    with pytest.raises(ValueError):
        audit(rows[:-1] + rows[:1])
