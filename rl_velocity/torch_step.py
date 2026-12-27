"""PyTorch mirror of one policy training step, CPU only.

Claimed only when torch is installed and this module actually runs.
No CUDA, GPU or distributed claim is made anywhere in this project.
"""
from __future__ import annotations

import time

import numpy as np


def torch_step_timing(X: np.ndarray, actions: np.ndarray, rewards: np.ndarray,
                      repeats: int = 50) -> dict:
    import torch  # local import: absence is reported, never hidden

    torch.manual_seed(42)
    W = torch.zeros(X.shape[1], 4, requires_grad=True)
    b = torch.zeros(4, requires_grad=True)
    opt = torch.optim.SGD([W, b], lr=0.5)
    Xt = torch.tensor(X, dtype=torch.float32)
    at = torch.tensor(actions, dtype=torch.int64)
    adv = torch.tensor(rewards - rewards.mean(), dtype=torch.float32)
    samples = []
    loss_value = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        opt.zero_grad()
        logp = torch.log_softmax(Xt @ W + b, dim=1)
        loss = -(logp[torch.arange(len(at)), at] * adv).mean()
        loss.backward()
        opt.step()
        samples.append(time.perf_counter() - t0)
        loss_value = float(loss.detach())
    return {"framework": f"pytorch {torch.__version__}", "device": "cpu",
            "median_step_seconds": float(np.median(samples)),
            "final_loss": loss_value, "repeats": repeats}
