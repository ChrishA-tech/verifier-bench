# verifier-bench RL velocity extension

A small, honest RL training-velocity lab built on the verifier idea from
verifier-bench: reward comes only from an exact verifier, held-out tasks
stay held out, and every timing states its hardware and seed.

Scale label, plainly: CPU only, linear softmax policy, 4 arithmetic task
families, 256 train and 256 held-out verifiable tasks, one machine.
This is RL on verifiable tasks at small scale. It is not frontier
post-training, not distributed training, and it makes no CUDA, GPU,
vLLM claim. Parallel rollout collection runs on one machine and
is called that.

## What it proves

- A real policy-optimisation loop: PPO-clipped surrogate updates with a
  batch-mean baseline, KL-to-reference penalty, entropy bonus, gradient
  norm and clip fraction logged every iteration.
- Held-out learning beside baselines: random policy 0.2607 exact-verifier
  reward, untrained greedy policy 0.2891, trained greedy policy 1.0000 on
  256 held-out tasks with unseen numbers. The mapping is easy to learn and
  greedy held-out reward reaches 1.0 early; sampled mean reward rising
  from 0.2813 to 0.9766 over 60 iterations is the training curve.
- Training-run reliability by test, not description: checkpoint save,
  kill and resume reproduces the uninterrupted run exactly, deterministic
  replay reproduces final weights, and worker failure injection raises a
  named RolloutWorkerError instead of silently dropping trajectories.
- Velocity engineering with a profiler: phase timings split rollout,
  update and evaluate; cProfile found per-call feature rebuilding as the
  bottleneck, and precomputing the feature matrix cut median rollout time
  from 0.0284 s to 0.00093 s on 2,000 tasks, a 30.6x median speedup over
  20 repeats on x86_64 Linux, Python 3.12.3, seed 4000.
- Parallel rollout scaling on one machine, 4,000 trajectories: 1 worker
  46,911 trajectories per second, 2 workers 60,592 (1.29x), 4 workers
  69,316 (1.48x) in the latest recorded run. Timings at this scale are noisy; an earlier run showed
  parallel overhead winning, which is exactly why the table is measured
  per run and stored in rl_velocity_results/results.json.
- A PyTorch CPU mirror of one training step ran in an earlier recorded
  run: PyTorch 2.16.0+cpu, median step 0.00024 s over 50 repeats. CPU only.
  The latest run environment had no torch, and results.json says so.
- A JAX CPU mirror of the same step ran: JAX 0.12.2 on cpu:0, jit-compiled
  gradient step median 0.00106 s over 50 repeats, analytic gradient checked
  against central finite differences with absolute error 4.3e-07, and vmap
  evaluated 8 perturbed parameter copies in one mapped call. One CPU
  device, no pmap, no GPU or TPU claim.
- A run registry records config hash, seed, data version, hardware and
  result path for every run in rl_velocity_results/registry.jsonl.

## Run it

```
pip install 'numpy>=1.26,<3' 'jax[cpu]>=0.4,<1'
python3 -m unittest tests.test_rl_velocity
python3 run_rl_velocity.py
```

13 tests pass with JAX installed (11 plus 2 JAX tests; JAX tests skip loudly where JAX is absent). The experiment writes rl_velocity_results/results.json and appends
rl_velocity_results/registry.jsonl. Torch is optional: without it the PyTorch step is
reported as not run, never hidden.

## Claims table

| Claim | Evidence | Limit |
|---|---|---|
| Held-out reward 1.0000 vs random 0.2607 | rl_velocity_results/results.json | Easy 4-family mapping, CPU, small scale |
| Resume equals uninterrupted | tests/test_rl_velocity.py | Same machine, same seed |
| Worker failure is loud | tests/test_rl_velocity.py | Injected failure, one machine |
| 30.6x profiler speedup | rl_velocity_results/results.json profile_bottleneck | Median of 20 repeats, stated hardware |
| 1.48x at 4 workers, latest run | rl_velocity_results/results.json parallel_scaling | Noisy at this scale, one machine |
| PyTorch step 0.00024 s, earlier run | glance 25 Dec 2026 | CPU only, tiny linear policy |
| JAX step 0.00106 s, grad error 4.3e-07 | rl_velocity_results/results.json jax_step | CPU only, one device, no pmap |

## Not claimed

No distributed training, no GPU or CUDA result, no
frontier-scale RL, no RLHF. Those gaps need hardware, scale and time
that this extension does not pretend to have.
