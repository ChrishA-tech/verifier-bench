"""Linear softmax policy with PPO-clipped updates, NumPy CPU.

Manual gradients keep every number inspectable. A PyTorch mirror of one
training step lives in torch_step.py and is only claimed when it runs.
"""
from __future__ import annotations

import numpy as np

from .env import FEATURE_DIM, N_ACTIONS, Task, verify


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class Policy:
    def __init__(self, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 0.01, size=(FEATURE_DIM, N_ACTIONS))
        self.b = np.zeros(N_ACTIONS)
        self.ref_W = self.W.copy()  # frozen reference for KL
        self.ref_b = self.b.copy()

    def probs(self, X: np.ndarray) -> np.ndarray:
        return softmax(X @ self.W + self.b)

    def ref_probs(self, X: np.ndarray) -> np.ndarray:
        return softmax(X @ self.ref_W + self.ref_b)

    def act_greedy(self, task: Task) -> int:
        return int(np.argmax(self.probs(task.features()[None])[0]))

    def evaluate_greedy(self, tasks: list[Task]) -> float:
        return float(np.mean([verify(t, self.act_greedy(t)) for t in tasks]))


def collect_rollouts(policy: Policy, tasks: list[Task], rng: np.random.Generator):
    """Sample one action per task. Returns arrays plus mean reward."""
    X = np.stack([t.features() for t in tasks])
    probs = policy.probs(X)
    actions = np.array([rng.choice(N_ACTIONS, p=p) for p in probs])
    rewards = np.array([verify(t, int(a)) for t, a in zip(tasks, actions)])
    logp = np.log(np.maximum(probs[np.arange(len(tasks)), actions], 1e-12))
    return X, actions, rewards, logp


def ppo_update(policy: Policy, X, actions, rewards, old_logp,
               lr: float = 0.5, clip: float = 0.2, epochs: int = 4,
               kl_coef: float = 0.01, entropy_coef: float = 0.001) -> dict:
    """PPO clipped surrogate with baseline, KL-to-reference and entropy.

    Advantage is reward minus the batch mean baseline. Gradients are exact
    for the linear softmax policy and checked by finite differences in tests.
    """
    advantages = rewards - rewards.mean()
    n = len(actions)
    metrics = {}
    for _ in range(epochs):
        probs = policy.probs(X)
        p_act = probs[np.arange(n), actions]
        logp = np.log(np.maximum(p_act, 1e-12))
        ratio = np.exp(logp - old_logp)
        clipped = np.clip(ratio, 1 - clip, 1 + clip)
        # Gradient flows only where the unclipped term is the active minimum.
        active = (ratio * advantages) <= (clipped * advantages)
        coeff = np.where(active, ratio * advantages, 0.0) / n  # d obj / d logp
        # d logp_i / d logits = onehot(action) - probs
        dlogits = -probs * coeff[:, None]
        dlogits[np.arange(n), actions] += coeff
        # Entropy bonus gradient: dH/dlogits = -p * (log p + H)
        log_probs = np.log(np.maximum(probs, 1e-12))
        entropy = -(probs * log_probs).sum(axis=1)
        dlogits += entropy_coef * (-probs * (log_probs + entropy[:, None])) / n
        # KL(policy || reference) penalty gradient
        ref = policy.ref_probs(X)
        kl = (probs * (log_probs - np.log(np.maximum(ref, 1e-12)))).sum(axis=1)
        dkl = probs * (log_probs - np.log(np.maximum(ref, 1e-12)) - kl[:, None])
        dlogits -= kl_coef * dkl / n
        grad_W = X.T @ dlogits
        grad_b = dlogits.sum(axis=0)
        policy.W += lr * grad_W
        policy.b += lr * grad_b
        metrics = {
            "mean_reward": float(rewards.mean()),
            "kl_to_reference": float(kl.mean()),
            "entropy": float(entropy.mean()),
            "grad_norm": float(np.linalg.norm(np.concatenate([grad_W.ravel(), grad_b]))),
            "clip_fraction": float(np.mean(~active)),
        }
    return metrics
