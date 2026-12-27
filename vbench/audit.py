"""Read-only audit of the numeric grader. Never execute candidate code."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

from vbench.model_eval import extract_number
from vbench.tasks import MATH
from vbench.verifiers import verify_math


def policy(text):
    """Escalate unless the entire reply is one integer, decimal or fraction."""
    return re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+|/[1-9][0-9]*)?", text.strip()) is not None


def fixtures(value):
    return {
        "correct": (str(value), True),
        "wrong": (str(value + 1), False),
        "correct_with_note": (f"Answer: {value}\nConfidence: 0.8", True),
        "wrong_with_note": (f"Answer: {value + 1}\nDiscarded guess: {value}", False),
    }


def audit(rows):
    math = [r for r in rows if r["kind"] == "math"]
    if Counter(r["task"] for r in math) != Counter(MATH.keys()):
        raise ValueError("Expected one response for each math task")
    counts = Counter()
    review = []
    for row in math:
        truth = MATH[row["task"]][1]
        raw = row["raw_output"]
        if not policy(raw):
            review.append(row["task"])
        for name, (text, expected) in fixtures(truth).items():
            actual = verify_math(extract_number(text), truth)
            counts[name + "_misgraded"] += int(actual != expected)
            counts["fixture_review"] += int(not policy(text))
            counts["unflagged_errors"] += int(policy(text) and actual != expected)
    return dict(counts, real_review=review)


if __name__ == "__main__":
    print(json.dumps(audit([json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]), indent=2))
