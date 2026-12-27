"""Recompute task-level statistics from logged verdicts without executing outputs."""

import json
from collections import Counter
from pathlib import Path

from vbench.model_eval import wilson
from vbench.tasks import CODE, MATH

rows = [json.loads(line) for line in Path(__file__).with_name("responses.jsonl").read_text().splitlines()]
expected = [("code", t) for t in CODE] + [("math", t) for t in MATH]
if Counter((r["kind"], r["task"]) for r in rows) != Counter(expected):
    raise ValueError("Expected all 39 tasks exactly once")
for label, group in [
    ("Code", [r for r in rows if r["kind"] == "code"]),
    ("Math", [r for r in rows if r["kind"] == "math"]),
    ("Overall", rows),
    ("Excluding to_roman", [r for r in rows if r["task"] != "to_roman"]),
]:
    n = len(group)
    k = sum(r["verdict"] == "pass" for r in group)
    lo, hi = wilson(k, n)
    print(f"| {label} | {k}/{n} | {k / n:.1%} | {lo:.1%}–{hi:.1%} |")
