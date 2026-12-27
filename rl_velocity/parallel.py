"""Parallel rollout collection on one machine. Not distributed training."""
from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np

from .env import make_tasks, verify
from .policy import Policy


class RolloutWorkerError(RuntimeError):
    """A rollout worker failed. Raised loudly; trajectories never drop silently."""


def _worker(args):
    worker_id, n_tasks, seed, W, b, fail = args
    if fail:
        raise RuntimeError(f"injected failure in worker {worker_id}")
    policy = Policy()
    policy.W, policy.b = np.array(W), np.array(b)
    tasks = make_tasks(n_tasks, seed)
    rewards = [verify(t, policy.act_greedy(t)) for t in tasks]
    return worker_id, len(tasks), float(np.sum(rewards))


def collect_parallel(policy: Policy, total_tasks: int, workers: int,
                     seed: int = 3000, inject_failure: bool = False) -> dict:
    """Split rollout collection across CPU workers and time it.

    Every worker must report its full shard. A worker exception becomes a
    named RolloutWorkerError with the shard identified, so a partial batch
    can never be mistaken for a complete one.
    """
    per = total_tasks // workers
    shards = [(i, per, seed + i, policy.W.tolist(), policy.b.tolist(),
               inject_failure and i == workers - 1) for i in range(workers)]
    t0 = time.perf_counter()
    try:
        if workers == 1:
            results = [_worker(shards[0])]
        else:
            with mp.Pool(workers) as pool:
                results = pool.map(_worker, shards)
    except Exception as exc:  # noqa: BLE001 - re-raised as named error
        raise RolloutWorkerError(f"rollout collection failed: {exc}") from exc
    elapsed = time.perf_counter() - t0
    collected = sum(r[1] for r in results)
    if collected != per * workers:
        raise RolloutWorkerError(f"expected {per * workers} trajectories, got {collected}")
    return {"workers": workers, "trajectories": collected,
            "total_reward": float(sum(r[2] for r in results)),
            "seconds": elapsed, "trajectories_per_second": collected / max(elapsed, 1e-9)}


def scaling_table(policy: Policy, total_tasks: int = 4000) -> list[dict]:
    rows = [collect_parallel(policy, total_tasks, w) for w in (1, 2, 4)]
    base = rows[0]["seconds"]
    for row in rows:
        row["speedup_vs_1_worker"] = base / row["seconds"]
    return rows
