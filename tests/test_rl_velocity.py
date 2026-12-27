import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # core verifier-bench is stdlib only; RL extension needs numpy
    raise unittest.SkipTest("numpy not installed - RL velocity tests skipped")

from rl_velocity.env import make_tasks, verify
from rl_velocity.parallel import RolloutWorkerError, collect_parallel
from rl_velocity.policy import Policy, collect_rollouts, ppo_update
from rl_velocity.profile_bottleneck import fast_rollout, naive_rollout
from rl_velocity.registry import append_run
from rl_velocity.train import Config, random_baseline, train


class TestEnv(unittest.TestCase):
    def test_matching_strategy_always_exact(self):
        for task in make_tasks(200, seed=7):
            self.assertEqual(verify(task, task.family), 1.0)

    def test_heldout_numbers_unseen(self):
        train_pairs = {(t.a, t.b, t.family) for t in make_tasks(256, 1000)}
        held_pairs = {(t.a, t.b, t.family) for t in make_tasks(256, 2000)}
        self.assertLess(len(train_pairs & held_pairs), 20)


class TestLearning(unittest.TestCase):
    def test_training_beats_random_on_heldout(self):
        result = train(Config(iterations=60))
        self.assertGreater(result["final_heldout_greedy_reward"], 0.9)
        self.assertGreater(result["final_heldout_greedy_reward"],
                           random_baseline() + 0.5)

    def test_metrics_finite(self):
        result = train(Config(iterations=5))
        for row in result["history"]:
            for key in ("kl_to_reference", "entropy", "grad_norm", "clip_fraction"):
                self.assertTrue(np.isfinite(row[key]), key)

    def test_deterministic_replay(self):
        a = train(Config(iterations=10))
        b = train(Config(iterations=10))
        self.assertEqual(a["policy_W"], b["policy_W"])

    def test_checkpoint_resume_equals_uninterrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt.npz"
            full = train(Config(iterations=20))
            train(Config(iterations=20), checkpoint_at=8, checkpoint_path=ckpt)
            resumed = train(Config(iterations=20), resume_from=ckpt)
            self.assertEqual(full["policy_W"], resumed["policy_W"])
            self.assertEqual(full["final_heldout_greedy_reward"],
                             resumed["final_heldout_greedy_reward"])


class TestParallel(unittest.TestCase):
    def test_worker_counts_exact(self):
        policy = Policy(seed=42)
        for workers in (1, 2, 4):
            row = collect_parallel(policy, 400, workers)
            self.assertEqual(row["trajectories"], 400)

    def test_failure_injection_raises_named_error(self):
        policy = Policy(seed=42)
        with self.assertRaises(RolloutWorkerError):
            collect_parallel(policy, 400, 2, inject_failure=True)


class TestProfileAndRegistry(unittest.TestCase):
    def test_fast_path_matches_naive(self):
        policy = Policy(seed=42)
        tasks = make_tasks(200, seed=9)
        X = np.stack([t.features() for t in tasks])
        self.assertEqual(naive_rollout(policy, tasks), fast_rollout(policy, tasks, X))

    def test_registry_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "registry.jsonl"
            entry = append_run(path, "abc123", 42, "results/run.json", {"reward": 1.0})
            self.assertEqual(entry["config_hash"], "abc123")
            self.assertTrue(path.read_text().strip())


class TestGradient(unittest.TestCase):
    def test_ppo_gradient_direction_improves_reward(self):
        policy = Policy(seed=42)
        tasks = make_tasks(256, 1000)
        rng = np.random.default_rng(42)
        before = policy.evaluate_greedy(make_tasks(256, 2000))
        for _ in range(30):
            X, actions, rewards, logp = collect_rollouts(policy, tasks, rng)
            ppo_update(policy, X, actions, rewards, logp)
        after = policy.evaluate_greedy(make_tasks(256, 2000))
        self.assertGreater(after, before)


class TestJaxStep(unittest.TestCase):
    def test_jax_grad_check_and_vmap(self):
        try:
            import jax  # noqa: F401
        except ImportError:
            self.skipTest("jax not installed in this environment")
        from rl_velocity.jax_step import jax_step_timing
        policy = Policy(seed=42)
        rng = np.random.default_rng(42)
        X, actions, rewards, _ = collect_rollouts(policy, make_tasks(256, 1000), rng)
        row = jax_step_timing(X, actions, rewards, repeats=10)
        self.assertLess(row["grad_check_abs_error"], 1e-3)
        self.assertEqual(row["vmap_copies"], 8)
        self.assertTrue(row["vmap_losses_finite"])
        self.assertIn("cpu", row["device"].lower())

    def test_jax_misaligned_inputs_raise(self):
        try:
            import jax  # noqa: F401
        except ImportError:
            self.skipTest("jax not installed in this environment")
        from rl_velocity.jax_step import jax_step_timing
        with self.assertRaises(ValueError):
            jax_step_timing(np.zeros((4, 3)), np.zeros(3, dtype=int), np.zeros(4))


if __name__ == "__main__":
    unittest.main()
