"""Find the final answer in a math reply, or say that a person should look.

Version 1 took the last number in the text, so "15 primes below 50" was read as 50. This version looks for
an explicit answer first, ignores numbers repeated from the question, and refuses to guess between several.
"""

from __future__ import annotations

import re
from fractions import Fraction

from vbench.verifiers import parse_answer

REVIEW = "needs_review"
_NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?(?:\s*/\s*\d+)?"
_FRACTION = re.compile(r"([-+]?)\s*\\[dt]?frac\s*\{\s*([-+]?\d+)\s*\}\s*\{\s*(\d+)\s*\}")
_BOXED = re.compile(r"\\boxed\s*\{([^{}]*)\}")
_STATED = re.compile(rf"(?:final\s+answer|answer)\s*(?:is|:|=)\s*[:=]?\s*({_NUMBER})(?!\s*[\d^*x×])", re.I)
_EQUALS = re.compile(rf"[=≈]\s*({_NUMBER})\s*(?:degrees|°|%|square units|units)?\s*$", re.I)
_IS = re.compile(rf"\b(?:is|are|equals)\s+({_NUMBER})\s*(?:degrees|°|%|square units|units)?\s*$", re.I)
_POWER = re.compile(r"[\w)]\s*\^\s*[({]?\s*[-+]?\d+[)}]?")


def _plain(text: str) -> str:
    """Turn the common LaTeX and Markdown wrappers into plain text."""
    text = _FRACTION.sub(lambda m: f" {m[1]}{m[2]}/{m[3]} ", text)
    text = re.sub(r"\\(?:text|mathrm|mathbf)\s*\{([^{}]*)\}", r" \1 ", text)
    text = re.sub(r"\\[()\[\],;!]|\\(?:left|right|quad)\b|\$|\*\*|`", " ", text)
    return text.replace("\u2212", "-")


def _value(text: str) -> Fraction | None:
    text = text.strip().rstrip(".,")
    return parse_answer(re.sub(r"\s", "", text)) if re.fullmatch(_NUMBER, text) else None


def _numbers(text: str) -> list[Fraction]:
    values = [_value(n) for n in re.findall(rf"(?<![\w.^]){_NUMBER}(?![\w^])", _POWER.sub(" ", text))]
    return [v for v in values if v is not None]


def final_answer(reply: str, question: str = "") -> tuple[Fraction | None, str]:
    """Return (answer, how it was found). The answer is None when a person should decide."""
    text = _plain(reply)
    boxed = _BOXED.findall(text)
    if boxed:
        found = _numbers(boxed[-1])
        return (found[0], "boxed") if len(set(found)) == 1 else (None, REVIEW)
    whole = _value(text)
    if whole is not None:
        return whole, "only a number"
    stated = {v for v in map(_value, _STATED.findall(text)) if v is not None}
    if stated:
        return (stated.pop(), "stated answer") if len(stated) == 1 else (None, REVIEW)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    last = re.split(r"(?<=[.!?])\s+(?=[A-Z])", lines[-1])[-1].rstrip(" .") if lines else ""
    for pattern, how in ((_EQUALS, "last equation"), (_IS, "last sentence")):
        ending = pattern.search(last)
        value = _value(ending[1]) if ending else None
        if value is not None:
            return value, how
    found = list(dict.fromkeys(_numbers(last)))
    if len(found) == 1:
        return found[0], "last sentence"
    given = set(_numbers(_plain(question).replace("..", " ")))
    new = [v for v in found if v not in given]
    return (new[0], "last sentence") if len(new) == 1 else (None, REVIEW)
