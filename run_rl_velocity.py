"""One command reproduces the full RL velocity evidence pack.

python3 run_rl_velocity.py
Writes rl_velocity_results/results.json and appends rl_velocity_results/registry.jsonl.
Every number in the README comes from that file. CPU only, small scale.
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np

from rl_velocity.env import make_tasks
from rl_velocity.parallel import scaling_table
from rl_velocity.policy import Policy, collect_rollouts
from rl_velocity.profile_bottleneck import measure
from rl_velocity.registry import append_run
from rl_velocity.train import Config, random_baseline, train

ROOT = Path(__file__).parent


def main() -> None:
    config = Config()
    untrained = Policy(seed=config.seed)
    heldout = make_tasks(config.n_heldout_tasks, config.heldout_seed)
    result = train(config)
    trained = Policy()
    trained.W = np.array(result["policy_W"])
    trained.b = np.array(result["policy_b"])
    pack = {
        "scale_label": "CPU only, linear softmax policy, 4 task families, "
                       "256 train and 256 held-out verifiable tasks",
        "hardware": f"{platform.machine()} {platform.system()} python {platform.python_version()}",
        "config": result["config"],
        "config_hash": result["config_hash"],
        "random_baseline_heldout": random_baseline(),
        "untrained_greedy_heldout": untrained.evaluate_greedy(heldout),
        "trained_greedy_heldout": result["final_heldout_greedy_reward"],
        "trained_greedy_train": result["final_train_greedy_reward"],
        "first_iteration": result["history"][0],
        "last_iteration": result["history"][-1],
        "phase_seconds": result["phase_seconds"],
        "steps_per_second": result["steps_per_second"],
        "parallel_scaling": scaling_table(trained, total_tasks=4000),
        "profile_bottleneck": measure(),
    }
    try:
        from rl_velocity.torch_step import torch_step_timing
        rng = np.random.default_rng(42)
        X, actions, rewards, _ = collect_rollouts(trained, make_tasks(256, 1000), rng)
        pack["pytorch_step"] = torch_step_timing(X, actions, rewards)
    except ImportError:
        pack["pytorch_step"] = {"status": "not run - torch not installed in this environment"}
    try:
        from rl_velocity.jax_step import jax_step_timing
        rng = np.random.default_rng(42)
        X, actions, rewards, _ = collect_rollouts(trained, make_tasks(256, 1000), rng)
        pack["jax_step"] = jax_step_timing(X, actions, rewards)
    except ImportError:
        pack["jax_step"] = {"status": "not run - jax not installed in this environment"}
    out = ROOT / "rl_velocity_results" / "results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(pack, indent=2))
    append_run(ROOT / "rl_velocity_results" / "registry.jsonl", config.hash(), config.seed,
               "rl_velocity_results/results.json",
               {"trained_greedy_heldout": pack["trained_greedy_heldout"],
                "random_baseline_heldout": pack["random_baseline_heldout"]})
    print(json.dumps({k: pack[k] for k in
                      ("random_baseline_heldout", "untrained_greedy_heldout",
                       "trained_greedy_heldout", "steps_per_second")}, indent=2))
    print("scaling:", [(r["workers"], round(r["speedup_vs_1_worker"], 2))
                        for r in pack["parallel_scaling"]])
    print("profile speedup median:", round(pack["profile_bottleneck"]["speedup_median"], 2))
    print("pytorch:", pack["pytorch_step"])
    print("jax:", pack["jax_step"])


if __name__ == "__main__":
    main()
