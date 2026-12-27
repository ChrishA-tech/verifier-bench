"""The version 1 code grader, kept only so its weaknesses can be measured. Do not use it to grade.

It runs the candidate and the tests in one process and reads the verdict from the same output stream the
candidate writes to, so a candidate can print its own verdict or look up the expected answers.
"""

import json
import subprocess
import sys

_RUNNER = """
import sys, json
src, tests = json.loads(sys.stdin.read())
ns = {}
try:
    exec(src, ns)
    f = ns["f"]
    for args, exp in tests:
        if json.loads(json.dumps(f(*json.loads(json.dumps(args))))) != exp:
            print("FAIL"); sys.exit()
    print("PASS")
except SyntaxError:
    print("SYNTAX")
except Exception:
    print("ERROR")
"""


def verify_code_detail(src: str, tests: list, timeout: float = 3.0) -> str:
    """Return one of: pass, wrong_answer, syntax_error, runtime_error, timeout."""
    payload = json.dumps([src, [[list(a), e] for a, e in tests]])
    try:
        p = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER], input=payload, capture_output=True, text=True, timeout=timeout
        )
        return {"PASS": "pass", "FAIL": "wrong_answer", "SYNTAX": "syntax_error"}.get(p.stdout.strip(), "runtime_error")
    except subprocess.TimeoutExpired:
        return "timeout"
