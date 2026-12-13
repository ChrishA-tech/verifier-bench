import json

import pytest

from research.replication.compare import FILES, validate


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("file", FILES.values())
def test_paired_tasks(file):
    rows = records(file)
    assert len(validate(rows)) == 39
    with pytest.raises(ValueError, match="one record"):
        validate(rows[:-1] + rows[:1])
    rows[0]["prompt"] += " modified"
    with pytest.raises(ValueError, match="Protocol"):
        validate(rows)
