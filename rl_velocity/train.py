"""Training loop with checkpoint, kill-resume and deterministic replay."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .env import make_tasks
from .policy import Policy, collect_rollouts, ppo_update


@dataclass(frozen=True)
class Config:
    seed: int = 42
    train_seed: int = 1000
    heldout_seed: int = 2000
    n_train_tasks: int = 256
    n_heldout_tasks: int = 256
    iterations: int = 60
    lr: float = 0.5
    clip: float = 0.2
    epochs: int = 4

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]


def save_checkpoint(policy: Policy, iteration: int, rng_state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, W=policy.W, b=policy.b, ref_W=policy.ref_W, ref_b=policy.ref_b,
             iteration=np.array(iteration))
    path.with_suffix(".rng.json").write_text(json.dumps(rng_state))


def load_checkpoint(path: Path) -> tuple[Policy, int, dict]:
    data = np.load(path)
    policy = Policy()
    policy.W, policy.b = data["W"], data["b"]
    policy.ref_W, policy.ref_b = data["ref_W"], data["ref_b"]
    rng_state = json.loads(path.with_suffix(".rng.json").read_text())
    return policy, int(data["iteration"]), rng_state


def train(config: Config, checkpoint_at: int | None = None,
          checkpoint_path: Path | None = None,
          resume_from: Path | None = None) -> dict:
    """Train, optionally checkpointing mid-run or resuming from a checkpoint.

    Resume restores policy weights and the exact RNG state, so a resumed run
    reproduces the uninterrupted run bit for bit on the same machine. The
    test suite proves that equality instead of describing it.
    """
    train_tasks = make_tasks(config.n_train_tasks, config.train_seed)
    heldout_tasks = make_tasks(config.n_heldout_tasks, config.heldout_seed)
    if resume_from is not None:
        policy, start_iter, rng_state = load_checkpoint(resume_from)
        rng = np.random.default_rng()
        rng.bit_generator.state = rng_state
    else:
        policy, start_iter = Policy(seed=config.seed), 0
        rng = np.random.default_rng(config.seed)
    history = []
    phase_seconds = {"rollout": 0.0, "update": 0.0, "evaluate": 0.0}
    for iteration in range(start_iter, config.iterations):
        t0 = time.perf_counter()
        X, actions, rewards, logp = collect_rollouts(policy, train_tasks, rng)
        t1 = time.perf_counter()
        metrics = ppo_update(policy, X, actions, rewards, logp,
                             lr=config.lr, clip=config.clip, epochs=config.epochs)
        t2 = time.perf_counter()
        metrics["iteration"] = iteration
        metrics["heldout_greedy_reward"] = policy.evaluate_greedy(heldout_tasks)
        t3 = time.perf_counter()
        phase_seconds["rollout"] += t1 - t0
        phase_seconds["update"] += t2 - t1
        phase_seconds["evaluate"] += t3 - t2
        history.append(metrics)
        if checkpoint_at is not None and iteration + 1 == checkpoint_at and checkpoint_path:
            save_checkpoint(policy, iteration + 1, rng.bit_generator.state, checkpoint_path)
    total = sum(phase_seconds.values())
    return {
        "config": asdict(config),
        "config_hash": config.hash(),
        "history": history,
        "final_heldout_greedy_reward": policy.evaluate_greedy(heldout_tasks),
        "final_train_greedy_reward": policy.evaluate_greedy(train_tasks),
        "phase_seconds": phase_seconds,
        "steps_per_second": (config.iterations - start_iter) * config.n_train_tasks / max(total, 1e-9),
        "policy_W": policy.W.tolist(),
        "policy_b": policy.b.tolist(),
    }


def random_baseline(n_tasks: int = 256, seed: int = 2000) -> float:
    """Expected reward of a uniform random policy, computed exactly."""
    from .env import N_ACTIONS, verify
    tasks = make_tasks(n_tasks, seed)
    return float(np.mean([[verify(t, a) for a in range(N_ACTIONS)] for t in tasks]))
