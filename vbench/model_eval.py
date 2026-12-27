"""Run a model on the vbench tasks and log every attempt as a trajectory record.

    python -m vbench.model_eval --model qwen2.5:7b --attempts 3 --out runs/qwen.jsonl

Needs a local Ollama server (http://localhost:11434). Each record keeps the prompt, raw output, the code or
answer extracted from it, the verifier verdict and a failure-mode label, so failures can be counted and read.
"""

import argparse
import json
import math
import pathlib
import re
import time
import urllib.error
import urllib.request

from vbench.tasks import CODE, DESC, MATH
from vbench.verifiers import parse_answer, verify_code_detail, verify_math

CODE_PROMPT = (
    "Write a Python function named f that does the following.\n{desc}\n"
    "Reply with only one ```python code block containing the complete function."
)
MATH_PROMPT = "{q}\nReply with the final answer only, as a number or a fraction like 3/4, on the last line."


def ollama(model, prompt, seed=0, temperature=0.0, host="http://localhost:11434"):
    body = json.dumps(
        {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": temperature, "seed": seed}}
    ).encode()
    req = urllib.request.Request(host + "/api/generate", body, {"Content-Type": "application/json"})
    for wait in (5, 20, None):  # a model that is still loading can answer with a server error
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())["response"]
        except urllib.error.HTTPError as error:
            if error.code < 500 or wait is None:
                raise
            time.sleep(wait)


def extract_code(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return m.group(1).strip() if m else None


def extract_number(text):
    toks = re.findall(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?", text)
    return toks[-1] if toks else None


def run_task(kind, tid, generate, attempt):
    if kind == "code":
        prompt = CODE_PROMPT.format(desc=DESC[tid])
    else:
        prompt = MATH_PROMPT.format(q=MATH[tid][0])
    t0 = time.time()
    raw = generate(prompt, attempt)
    ms = int((time.time() - t0) * 1000)
    if kind == "code":
        code = extract_code(raw)
        if code is None:
            verdict, mode, extracted = "fail", "no_code_block", None
        else:
            r = verify_code_detail(code, CODE[tid][1])
            verdict, mode, extracted = ("pass", "pass", code) if r == "pass" else ("fail", r, code)
    else:
        ans = extract_number(raw)
        extracted = ans
        if ans is None or parse_answer(ans) is None:
            verdict, mode = "fail", "unparseable_answer"
        elif verify_math(ans, MATH[tid][1]):
            verdict, mode = "pass", "pass"
        else:
            verdict, mode = "fail", "wrong_answer"
    return {
        "task": tid,
        "kind": kind,
        "attempt": attempt,
        "prompt": prompt,
        "raw_output": raw,
        "extracted": extracted,
        "verdict": verdict,
        "failure_mode": mode,
        "latency_ms": ms,
    }


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))


def run(generate, attempts=1, out=None, tasks=None):
    rows = []
    items = [("code", t) for t in CODE] + [("math", t) for t in MATH]
    for kind, tid in items:
        if tasks and tid not in tasks:
            continue
        for a in range(attempts):
            rows.append(run_task(kind, tid, generate, a))
    if out:
        pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return rows


def summarise(rows):
    out = {}
    for kind in ("code", "math"):
        sub = [r for r in rows if r["kind"] == kind]
        k = sum(r["verdict"] == "pass" for r in sub)
        lo, hi = wilson(k, len(sub))
        modes = {}
        for r in sub:
            if r["verdict"] == "fail":
                modes[r["failure_mode"]] = modes.get(r["failure_mode"], 0) + 1
        out[kind] = {
            "n": len(sub),
            "passed": k,
            "rate": k / len(sub) if sub else 0,
            "ci95": [round(lo, 3), round(hi, 3)],
            "failure_modes": modes,
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--attempts", type=int, default=1)
    ap.add_argument("--out", default="runs/results.jsonl")
    ap.add_argument("--host", default="http://localhost:11434")
    a = ap.parse_args()
    rows = run(
        lambda p, i: ollama(a.model, p, seed=i, temperature=0.0 if a.attempts == 1 else 0.7, host=a.host),
        a.attempts,
        a.out,
    )
    print(json.dumps(summarise(rows), indent=1))
