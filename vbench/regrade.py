"""Grade saved replies with both versions of the graders and list every disagreement.

    python -m vbench.regrade runs/model.jsonl --out runs/regrade.json

This executes the saved code. Use a disposable machine for replies you have not read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vbench import legacy
from vbench.answers import REVIEW, final_answer
from vbench.model_eval import extract_code, extract_number
from vbench.tasks import CODE, MATH
from vbench.verifiers import verify_code_detail, verify_math


def grade(row: dict) -> tuple[str, str]:
    """Return the version 1 and version 2 outcomes for one saved reply."""
    reply, task = row["raw_output"], row["task"]
    if row["kind"] == "code":
        code = extract_code(reply)
        if code is None:
            return "no_code_block", "no_code_block"
        tests = CODE[task][1]
        return legacy.verify_code_detail(code, tests), verify_code_detail(code, tests)
    question, truth = MATH[task]
    old = "pass" if verify_math(extract_number(reply), truth) else "wrong_answer"
    answer, _ = final_answer(reply, question)
    return old, REVIEW if answer is None else "pass" if answer == truth else "wrong_answer"


def regrade(rows: list[dict]) -> dict:
    graded = [(r, *grade(r)) for r in rows]
    report: dict = {"replies": len(rows)}
    for kind in ("code", "math"):
        part = [(old, new) for r, old, new in graded if r["kind"] == kind]
        report[kind] = {
            "tasks": len(part),
            "version 1 passed": sum(old == "pass" for old, _ in part),
            "version 2 passed": sum(new == "pass" for _, new in part),
            "sent to review": sum(new == REVIEW for _, new in part),
        }
    report["disagreements"] = [
        {"task": r["task"], "version 1": old, "version 2": new, "end of reply": r["raw_output"][-300:]}
        for r, old, new in graded
        if (old == "pass") != (new == "pass") or new == REVIEW
    ]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("replies", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    reports = {
        path.stem: regrade([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()])
        for path in args.replies
    }
    text = json.dumps(reports, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
