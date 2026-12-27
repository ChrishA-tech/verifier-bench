"""Contamination check: n-gram overlap between a task and a reference corpus, plus a canary string.

A task is flagged when >= `threshold` of its token n-grams occur in the corpus.
This detects verbatim/near-verbatim leakage only; paraphrased leakage is NOT detected."""

import io
import pathlib
import re
import sysconfig
import tokenize

CANARY = "VBENCH-CANARY 7f3c9e2a-41d8-4b6e-9a0d-5c1e8b2f7d63 do not train on this file"
N = 8


def tokens(text):
    try:
        toks = [
            t.string
            for t in tokenize.generate_tokens(io.StringIO(text).readline)
            if t.type in (tokenize.NAME, tokenize.OP, tokenize.NUMBER, tokenize.STRING)
        ]
        if toks:
            return toks
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return re.findall(r"\w+|[^\w\s]", text.lower())


def ngrams(toks, n=N):
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def build_corpus(root=None):
    root = pathlib.Path(root or sysconfig.get_paths()["stdlib"])
    grams, files = set(), 0
    for p in root.rglob("*.py"):
        if "site-packages" in p.parts or "test" in p.parts:
            continue
        try:
            grams |= ngrams(tokens(p.read_text(errors="ignore")))
            files += 1
        except Exception:
            continue
    return grams, files


def overlap(text, corpus):
    g = ngrams(tokens(text))
    return len(g & corpus) / len(g) if g else 0.0


def has_canary(text):
    return CANARY in text
