import ast
import json
import subprocess
import sys
from fractions import Fraction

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


def verify_code_detail(src, tests, timeout=3.0):
    """Return one of: pass, wrong_answer, syntax_error, runtime_error, timeout."""
    payload = json.dumps([src, [[list(a), e] for a, e in tests]])
    try:
        p = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER], input=payload, capture_output=True, text=True, timeout=timeout
        )
        return {"PASS": "pass", "FAIL": "wrong_answer", "SYNTAX": "syntax_error"}.get(p.stdout.strip(), "runtime_error")
    except subprocess.TimeoutExpired:
        return "timeout"


def verify_code(src, tests, timeout=3.0):
    """Run a candidate `f` against hidden tests in a subprocess; anything but a pass counts as failure."""
    return verify_code_detail(src, tests, timeout) == "pass"


def parse_answer(text):
    t = str(text).strip().replace(",", "")
    try:
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def verify_math(candidate, truth):
    v = parse_answer(candidate)
    return v is not None and v == truth


# ---- single-point mutants of a reference solution ----
_SWAPS = {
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

    def __init__(self, target):
        self.target, self.i, self.done = target, 0, False

    def _hit(self):
        hit = self.i == self.target
        self.i += 1
        return hit

    def visit_Constant(self, node):
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            if self._hit():
                return ast.copy_location(ast.Constant(node.value + 1), node)
        return node

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Not) and self._hit():
            return node.operand
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        for k, op in enumerate(node.ops):
            if type(op) in _SWAPS and self._hit():
                node.ops[k] = _SWAPS[type(op)]()
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if type(node.op) in _SWAPS and self._hit():
            node.op = _SWAPS[type(node.op)]()
        return node

    def visit_BoolOp(self, node):
        self.generic_visit(node)
        if type(node.op) in _SWAPS and self._hit():
            node.op = _SWAPS[type(node.op)]()
        return node


def mutants(src):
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
