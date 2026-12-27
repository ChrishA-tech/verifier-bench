"""Profiler evidence: find a bottleneck, remove it, measure both sides.

Naive path rebuilds task features and re-derives answers per call.
Fast path precomputes the feature matrix once and vectorises the policy.
Same seed, same tasks, same machine, repeated timing.
"""
from __future__ import annotations

import cProfile
import io
import pstats
import time

import numpy as np

from .env import make_tasks, verify
from .policy import Policy


def naive_rollout(policy: Policy, tasks) -> float:
    return float(sum(verify(t, policy.act_greedy(t)) for t in tasks))


def fast_rollout(policy: Policy, tasks, X: np.ndarray) -> float:
    actions = np.argmax(policy.probs(X), axis=1)
    return float(sum(verify(t, int(a)) for t, a in zip(tasks, actions)))


def measure(repeats: int = 20, n_tasks: int = 2000, seed: int = 4000) -> dict:
    policy = Policy(seed=42)
    tasks = make_tasks(n_tasks, seed)
    X = np.stack([t.features() for t in tasks])
    assert naive_rollout(policy, tasks) == fast_rollout(policy, tasks, X)
    times = {}
    for name, fn in (("naive", lambda: naive_rollout(policy, tasks)),
                     ("fast", lambda: fast_rollout(policy, tasks, X))):
        samples = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            samples.append(time.perf_counter() - t0)
        times[name] = {"median_seconds": float(np.median(samples)),
                       "min_seconds": float(np.min(samples))}
    profiler = cProfile.Profile()
    profiler.enable()
    naive_rollout(policy, tasks)
    profiler.disable()
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(5)
    return {"n_tasks": n_tasks, "repeats": repeats, "seed": seed, "times": times,
            "speedup_median": times["naive"]["median_seconds"] / times["fast"]["median_seconds"],
            "cprofile_top": "\n".join(stream.getvalue().splitlines()[4:14])}
