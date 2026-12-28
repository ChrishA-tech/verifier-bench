"""Graders for code and math answers, and the mutants used to test them."""

import ast
import json
import os
import signal
import subprocess
import sys
import tempfile
from fractions import Fraction
from functools import lru_cache
from typing import Any

# The candidate runs here with the test inputs only. Expected answers stay in the parent process.
# Results leave on a private copy of stdout; the candidate's own printing goes nowhere.
# Common standard modules are loaded first. Then the operating system is told to refuse every new file, so the
# candidate cannot open the answer key, start a working child program or use the network. A normal user cannot
# raise that limit again, which is why the runner gives up root when it has it.
_RUNNER = """
import json, os, sys
for name in loads_first.split():
    try: __import__(name)
    except ImportError: pass
dumps, loads, write = json.dumps, json.loads, os.write
job = loads(sys.stdin.read())
out = os.dup(1)
null = os.open(os.devnull, os.O_WRONLY)
os.dup2(null, 1); os.dup2(null, 2)
try:
    import resource
    for kind, name in (("CPU", "cpu"), ("FSIZE", "file"), ("AS", "memory"), ("NOFILE", "open")):
        try: resource.setrlimit(getattr(resource, "RLIMIT_" + kind), (job[name], job[name]))
        except (ValueError, OSError): pass  # not every system supports every limit
except ImportError:
    pass
sys.path.clear(); sys.path_importer_cache.clear()  # a missing module is then an ordinary ImportError
if hasattr(os, "geteuid") and os.geteuid() == 0:
    try: os.setgroups([]); os.setgid(65534); os.setuid(65534)
    except OSError: pass
def say(message): write(out, (dumps(message) + "\\n").encode())
space = {"__name__": "candidate"}
try:
    exec(compile(job["source"], "candidate", "exec"), space)
except SyntaxError:
    say({"syntax": True}); os._exit(0)
except BaseException:
    say({"error": True}); os._exit(0)
for text in job["inputs"]:
    try: say({"value": space["f"](*loads(text))})
    except BaseException: say({"error": True})
os._exit(0)
"""
MODULES = (
    "abc array bisect calendar cmath collections collections.abc contextlib copy dataclasses datetime decimal enum "
    "fractions functools heapq io ipaddress itertools math numbers operator queue random re resource statistics "
    "string textwrap time types typing unicodedata"
)
_RUNNER = f"loads_first = {MODULES!r}\n{_RUNNER}"
MEMORY_BYTES = 1 << 30
FILE_BYTES = 1 << 20


def _run(src: str, inputs: list, timeout: float) -> list[dict] | None:
    """Run the candidate in its own process group and return one message per input, or None on timeout."""
    job = json.dumps(
        {
            "source": src,
            "inputs": [json.dumps(list(a)) for a in inputs],
            "cpu": int(timeout) + 1,
            "file": FILE_BYTES,
            "memory": MEMORY_BYTES,
            "open": 0,
        }
    )
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryFile() as results:
        p = subprocess.Popen(  # noqa: S603 (running candidate code is the job; see the README on isolation)
            [sys.executable, "-I", "-c", _RUNNER],
            stdin=subprocess.PIPE,
            stdout=results,
            stderr=subprocess.DEVNULL,
            cwd=folder,
            env={},
            start_new_session=True,
        )
        try:
            p.communicate(job.encode(), timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)  # also stops anything the candidate started
            except (ProcessLookupError, PermissionError):
                pass
            p.wait()
        results.seek(0)
        messages = []
        for line in results.read(FILE_BYTES).splitlines():
            try:
                message = json.loads(line)
            except ValueError:
                message = None
            messages.append(message if isinstance(message, dict) else {"error": True})
        return messages


_PROBE = """
def f(path):
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    except Exception: pass
    try: open(path).close()
    except OSError: return "refused"
    return "opened"
"""


@lru_cache(maxsize=1)
def _check_isolation() -> None:
    """Refuse to grade on a system where a candidate could still open files."""
    if _run(_PROBE, [(__file__,)], 10.0) != [{"value": "refused"}]:
        raise RuntimeError("This system does not stop candidate code from opening files, so its grades mean nothing.")


def same(got: Any, expected: Any) -> bool:
    """Equal value and shape. Unlike ==, True is not 1 and False is not 0; 2.0 is still 2."""
    if isinstance(got, bool) or isinstance(expected, bool):
        return got is expected
    if isinstance(got, list) and isinstance(expected, list):
        return len(got) == len(expected) and all(map(same, got, expected))
    if isinstance(got, dict) and isinstance(expected, dict):
        return got.keys() == expected.keys() and all(same(got[k], expected[k]) for k in expected)
    return bool(got == expected)


def verify_code_detail(src: str, tests: list, timeout: float = 3.0) -> str:
    """Return one of: pass, wrong_answer, syntax_error, runtime_error, timeout."""
    _check_isolation()
    messages = _run(src, [args for args, _ in tests], timeout)
    if messages is None:
        return "timeout"
    if any("syntax" in m for m in messages):
        return "syntax_error"
    if len(messages) != len(tests) or any("value" not in m for m in messages):
        return "runtime_error"
    expected = [json.loads(json.dumps(e)) for _, e in tests]
    return "pass" if same([m["value"] for m in messages], expected) else "wrong_answer"


def verify_code(src: str, tests: list, timeout: float = 3.0) -> bool:
    """True only if the candidate `f` returns the expected value on every hidden test."""
    return verify_code_detail(src, tests, timeout) == "pass"


def parse_answer(text: object) -> Fraction | None:
    t = str(text).strip().replace(",", "")
    try:
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def verify_math(candidate: object, truth: Fraction) -> bool:
    v = parse_answer(candidate)
    return v is not None and v == truth


# ---- single-point mutants of a reference solution ----
_SWAPS: dict[type, Any] = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.And: ast.Or,
    ast.Or: ast.And,
    ast.FloorDiv: ast.Mult,
}


class _Mutate(ast.NodeTransformer):
    """Apply the mutation at the `target`-th mutable site and nothing else."""

    def __init__(self, target: int) -> None:
        self.target, self.i, self.done = target, 0, False

    def _hit(self) -> bool:
        hit = self.i == self.target
        self.i += 1
        return hit

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            if self._hit():
                return ast.copy_location(ast.Constant(node.value + 1), node)
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Not) and self._hit():
            return node.operand
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        for k, op in enumerate(node.ops):
            if type(op) in _SWAPS and self._hit():
                node.ops[k] = _SWAPS[type(op)]()
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if type(node.op) in _SWAPS and self._hit():
            node.op = _SWAPS[type(node.op)]()
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        if type(node.op) in _SWAPS and self._hit():
            node.op = _SWAPS[type(node.op)]()
        return node


def mutants(src: str) -> list[str]:
    base = ast.unparse(ast.parse(src))
    out, k = [], 0
    while True:
        m = _Mutate(k)
        t = m.visit(ast.parse(src))
        if m.i <= k:
            break  # fewer than k+1 sites: done
        text = ast.unparse(ast.fix_missing_locations(t))
        if text != base:
            out.append(text)
        k += 1
    return list(dict.fromkeys(out))
