"""Compare paired, single-attempt runs without executing generated code."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from vbench.model_eval import CODE_PROMPT, MATH_PROMPT, wilson
from vbench.tasks import CODE, DESC, MATH

HERE = Path(__file__).parent
FILES = {
    "Qwen 7B": HERE.parent / "qwen/responses.jsonl",
    "Qwen 1.5B": HERE / "qwen15.jsonl",
    "Llama 1B": HERE / "llama1.jsonl",
}
PROMPTS = {t: ("code", CODE_PROMPT.format(desc=DESC[t])) for t in CODE}
PROMPTS.update({t: ("math", MATH_PROMPT.format(q=q)) for t, (q, _) in MATH.items()})


def validate(rows):
    if Counter(r["task"] for r in rows) != Counter(PROMPTS.keys()):
        raise ValueError("Expected one record for each of the 39 tasks")
    for r in rows:
        if r["attempt"] != 0 or (r["kind"], r["prompt"]) != PROMPTS[r["task"]]:
            raise ValueError(f"Protocol mismatch on {r['task']}")
        if r["verdict"] not in ("pass", "fail") or ((r["verdict"] == "pass") != (r["failure_mode"] == "pass")):
            raise ValueError(f"Inconsistent verdict on {r['task']}")
    return {r["task"]: r["failure_mode"] for r in rows}


def compare(runs):
    print("| Model | Set | Passed | Rate | 95% Wilson |")
    print("|---|---|---:|---:|---:|")
    for name, results in runs.items():
        for kind, tasks in [
            ("Code", CODE),
            ("Math", MATH),
            ("All", PROMPTS),
            ("Without to_roman", PROMPTS.keys() - {"to_roman"}),
        ]:
            k = sum(results[t] == "pass" for t in tasks)
            n = len(tasks)
            lo, hi = wilson(k, n)
            print(f"| {name} | {kind} | {k}/{n} | {k / n:.1%} | {lo:.1%}–{hi:.1%} |")
    print("\n## Paired outcomes\n")
    print("| First | Second | First only passed | Second only passed | Both passed | Both failed |")
    print("|---|---|---:|---:|---:|---:|")
    for a, b in combinations(runs, 2):
        c = Counter((runs[a][t] == "pass", runs[b][t] == "pass") for t in PROMPTS)
        print(f"| {a} | {b} | {c[True, False]} | {c[False, True]} | {c[True, True]} | {c[False, False]} |")
    print("\n## Task verdicts\n")
    print("| Task | " + " | ".join(runs) + " |")
    print("|---|" + "---|" * len(runs))
    for t in PROMPTS:
        print(f"| {t} | " + " | ".join(run[t] for run in runs.values()) + " |")


if __name__ == "__main__":
    compare(
        {name: validate([json.loads(line) for line in path.read_text().splitlines()]) for name, path in FILES.items()}
    )
