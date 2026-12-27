"""JAX mirror of one policy training step, CPU only.

Uses jax.grad, jax.jit and jax.vmap on the same linear softmax policy
objective as the NumPy and PyTorch steps. Claimed only when jax is
installed and this module actually runs. No GPU, TPU, pmap or
distributed claim: one CPU device, stated in every result.
"""
from __future__ import annotations

import time

import numpy as np


def _loss(params, X, actions, adv):
    import jax.numpy as jnp

    W, b = params
    logp = jax_log_softmax(X @ W + b)
    chosen = logp[jnp.arange(len(actions)), actions]
    return -(chosen * adv).mean()


def jax_log_softmax(z):
    import jax.numpy as jnp

    return z - jnp.log(jnp.sum(jnp.exp(z - jnp.max(z, axis=1, keepdims=True)),
                                axis=1, keepdims=True)) - jnp.max(z, axis=1, keepdims=True)


def jax_step_timing(X: np.ndarray, actions: np.ndarray, rewards: np.ndarray,
                    repeats: int = 50, lr: float = 0.5) -> dict:
    import jax
    import jax.numpy as jnp

    if X.ndim != 2 or len(X) != len(actions) or len(X) != len(rewards):
        raise ValueError("X, actions and rewards must align row for row")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    Xj = jnp.asarray(X, dtype=jnp.float32)
    aj = jnp.asarray(actions, dtype=jnp.int32)
    adv = jnp.asarray(rewards - rewards.mean(), dtype=jnp.float32)
    params = (jnp.zeros((X.shape[1], 4), dtype=jnp.float32),
              jnp.zeros((4,), dtype=jnp.float32))

    grad_fn = jax.jit(jax.grad(_loss))
    # Gradient check against central finite differences on one weight.
    analytic = float(grad_fn(params, Xj, aj, adv)[0][0, 0])
    eps = 1e-3
    plus = (params[0].at[0, 0].add(eps), params[1])
    minus = (params[0].at[0, 0].add(-eps), params[1])
    numeric = float((_loss(plus, Xj, aj, adv) - _loss(minus, Xj, aj, adv)) / (2 * eps))

    # vmap: loss for 8 perturbed parameter copies in one mapped call.
    keys = jax.random.split(jax.random.PRNGKey(42), 8)
    noise = jax.vmap(lambda k: jax.random.normal(k, params[0].shape) * 0.01)(keys)
    vmapped_losses = jax.vmap(lambda W: _loss((W, params[1]), Xj, aj, adv))(
        params[0][None] + noise)

    samples, loss_value = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        grads = grad_fn(params, Xj, aj, adv)
        params = (params[0] - lr * grads[0], params[1] - lr * grads[1])
        loss_value = float(_loss(params, Xj, aj, adv))
        samples.append(time.perf_counter() - t0)
    return {
        "framework": f"jax {jax.__version__}",
        "device": str(jax.devices()[0]),
        "median_step_seconds": float(np.median(samples)),
        "final_loss": loss_value,
        "repeats": repeats,
        "grad_check_analytic": analytic,
        "grad_check_numeric": numeric,
        "grad_check_abs_error": abs(analytic - numeric),
        "vmap_copies": int(vmapped_losses.shape[0]),
        "vmap_losses_finite": bool(np.all(np.isfinite(np.asarray(vmapped_losses)))),
    }
