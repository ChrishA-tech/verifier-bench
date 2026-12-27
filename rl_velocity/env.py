"""Verifiable-task environment.

Four arithmetic task families. Each family has one solver strategy that
produces the exact answer; the other strategies produce a wrong answer.
Reward comes only from the exact verifier, never from a learned reward
model. Held-out instances use unseen numbers from the same families, so
held-out reward measures whether the policy learned the family-to-strategy
mapping rather than memorising instances. This is a small CPU bandit-style
RL environment, not frontier post-training.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FAMILIES = ("add", "multiply", "square", "mod")
N_ACTIONS = 4
FEATURE_DIM = 5  # one-hot family (4) + normalised difficulty (1)


@dataclass(frozen=True)
class Task:
    family: int
    a: int
    b: int
    answer: int

    def features(self) -> np.ndarray:
        x = np.zeros(FEATURE_DIM, dtype=np.float64)
        x[self.family] = 1.0
        x[4] = min(1.0, (abs(self.a) + abs(self.b)) / 200.0)
        return x


def _answer(family: int, a: int, b: int) -> int:
    if family == 0:
        return a + b
    if family == 1:
        return a * b
    if family == 2:
        return a * a + b
    return (a * b) % 97


def make_tasks(n: int, seed: int) -> list[Task]:
    """Deterministic task instances. Different seed = unseen numbers."""
    rng = np.random.default_rng(seed)
    tasks = []
    for _ in range(n):
        family = int(rng.integers(0, 4))
        a = int(rng.integers(2, 60))
        b = int(rng.integers(2, 60))
        tasks.append(Task(family, a, b, _answer(family, a, b)))
    return tasks


def strategy_answer(task: Task, action: int) -> int:
    """Action = chosen solver strategy. Only the matching strategy is exact."""
    if action == task.family:
        return task.answer
    # Wrong strategies apply a different family's rule, so the verifier
    # rejects them on the numbers, not on a hidden label.
    return _answer(action, task.a, task.b)


def verify(task: Task, action: int) -> float:
    """Exact verifier reward: 1.0 only when the produced answer is exact."""
    return 1.0 if strategy_answer(task, action) == task.answer else 0.0
