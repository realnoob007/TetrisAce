import tempfile
import unittest
from pathlib import Path


class LearningTests(unittest.TestCase):
    def test_spin_openings_and_bonus_fade(self):
        import io
        import json
        from contextlib import redirect_stdout

        from tetris_ai.train import main

        with tempfile.TemporaryDirectory() as directory:
            logs = io.StringIO()
            with redirect_stdout(logs):
                main(
                    [
                        "--updates",
                        "3",
                        "--envs",
                        "1",
                        "--horizon",
                        "2",
                        "--epochs",
                        "1",
                        "--device",
                        "cpu",
                        "--max-ticks",
                        "2",
                        "--curriculum-updates",
                        "2",
                        "--spin-practice-fraction",
                        "1",
                        "--spin-bonus",
                        "1",
                        "--shaping-updates",
                        "2",
                        "--output",
                        str(Path(directory) / "spin.pt"),
                    ]
                )
            rows = list(map(json.loads, logs.getvalue().splitlines()))
            self.assertEqual(rows[0]["tspin_practice_steps"], 2)
            self.assertEqual([r["spin_bonus"] for r in rows], [1.0, 0.5, 0.0])
            self.assertTrue(all(0 <= r["spin_clears"] <= r["lines"] for r in rows))

    def test_curriculum_produces_discoverable_clears_under_untrained_keys(self):
        from tetris_ai.arena import Arena, read_hud
        from tetris_ai.learning import RandomOpponent

        clears = 0
        for seed in range(64):
            arena = Arena(seed, 20, scenario="practice")
            player = RandomOpponent(700 + seed)
            self.assertEqual(read_hud(arena.observe(0))[0], 0)
            for _ in range(20):
                action = player.act(arena.observe(0))
                arena.step(action, action)
            clears += read_hud(arena.observe(0))[0]
        self.assertGreaterEqual(clears, 2)

    def test_practice_episodes_phase_out_and_survive_resume(self):
        import io
        import json
        from contextlib import redirect_stdout

        import torch

        from tetris_ai.train import main

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "practice.pt")
            args = [
                "--envs",
                "2",
                "--horizon",
                "2",
                "--epochs",
                "1",
                "--updates",
                "1",
                "--device",
                "cpu",
                "--max-ticks",
                "3",
                "--curriculum-updates",
                "1",
                "--output",
                path,
            ]
            logs = io.StringIO()
            with redirect_stdout(logs):
                main(args)
                main(["--resume", path, "--updates", "3"])
            first, mixed, normal, last = map(json.loads, logs.getvalue().splitlines())
            self.assertEqual(first["practice_steps"], 4)
            self.assertEqual(mixed["practice_steps"], 2)
            self.assertEqual(normal["practice_steps"] + last["practice_steps"], 0)
            self.assertEqual(torch.load(path, weights_only=True)["update"], 4)

    def test_spawned_arena_worker_keeps_gpu_runtime_unloaded(self):
        import subprocess
        import sys

        script = (
            "import runpy, sys; runpy.run_module('tetris_ai.train', run_name='__mp_main__'); "
            "print('torch' in sys.modules)"
        )
        loaded = subprocess.check_output([sys.executable, "-c", script], text=True).strip()
        self.assertEqual(loaded, "False")

    def test_action_chords_and_action_conditioned_memory(self):
        import numpy as np
        import torch

        from tetris_ai.learning import ACTION_MASKS, Policy

        self.assertTrue({0, 1, 2, 4, 8, 16, 32, 64, 9, 34}.issubset(ACTION_MASKS))
        self.assertEqual(len(ACTION_MASKS), len(set(ACTION_MASKS)))
        torch.manual_seed(42)
        policy = Policy()
        frame = np.zeros((64, 96, 3), dtype=np.uint8)
        mask, (hidden, previous) = policy.act(frame)
        self.assertEqual(mask, ACTION_MASKS[previous.item()])
        self.assertEqual(hidden.shape, (1, 128))
        same_frames = torch.as_tensor(np.stack([frame, frame]))
        _, _, after = policy(same_frames, hidden.expand(2, -1), torch.tensor([1, 2]))
        self.assertFalse(torch.equal(after[0], after[1]))

    def test_terminal_breaks_advantage_recursion(self):
        import torch

        from tetris_ai.ppo import advantages

        reward = torch.tensor([[0.0], [-1.0], [3.0]])
        done = torch.tensor([[False], [True], [False]])
        value = torch.zeros_like(reward)
        result = advantages(reward, done, value, torch.tensor([2.0]), 1.0, 1.0)
        self.assertEqual(result.flatten().tolist(), [-1.0, -1.0, 5.0])

    def test_checkpoint_resume_matches_uninterrupted_training(self):
        import torch

        from tetris_ai.learning import Policy, load_policy
        from tetris_ai.train import main

        with tempfile.TemporaryDirectory() as directory:
            direct = Path(directory) / "direct.pt"
            resumed = Path(directory) / "resumed.pt"
            opts = [
                "--envs",
                "2",
                "--horizon",
                "3",
                "--epochs",
                "1",
                "--seq-len",
                "2",
                "--device",
                "cpu",
                "--max-ticks",
                "4",
                "--snapshot-every",
                "1",
                "--seed",
                "73",
            ]
            main([*opts, "--updates", "2", "--output", str(direct)])
            main([*opts, "--updates", "1", "--output", str(resumed)])
            first = torch.load(resumed, weights_only=True)
            main([*opts, "--updates", "1", "--resume", str(resumed), "--output", str(resumed)])
            last = torch.load(resumed, weights_only=True)
            expected = torch.load(direct, weights_only=True)
            self.assertEqual(last["update"], 2)
            self.assertTrue(
                any(not torch.equal(first["policy"][k], v) for k, v in last["policy"].items())
            )
            for key, tensor in expected["policy"].items():
                torch.testing.assert_close(tensor, last["policy"][key], rtol=0, atol=0)
            torch.testing.assert_close(
                expected["critic_optimizer"], last["critic_optimizer"], rtol=0, atol=0
            )
            self.assertIsInstance(load_policy(resumed, "cpu"), Policy)

    def test_legacy_adam_moments_split_before_planner(self):
        import torch

        from tetris_ai.learning import Policy
        from tetris_ai.ppo import restore_optimizers

        policy = Policy()
        planner = torch.nn.Linear(2, 1)
        old = torch.optim.Adam([*policy.parameters(), *planner.parameters()])
        for index, parameter in enumerate(old.param_groups[0]["params"]):
            parameter.grad = torch.full_like(parameter, index + 1.0)
        old.step()
        actor = [p for name, p in policy.named_parameters() if not name.startswith("critic.")]
        optimizer = torch.optim.Adam([*actor, *planner.parameters()])
        critic = torch.optim.Adam(policy.critic.parameters())
        restore_optimizers({"optimizer": old.state_dict()}, policy, optimizer, critic, 0.0002)
        for opt in (optimizer, critic):
            self.assertEqual(opt.param_groups[0]["lr"], 0.0002)
            for param in opt.param_groups[0]["params"]:
                torch.testing.assert_close(opt.state[param], old.state[param], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "missing critic_optimizer"):
            restore_optimizers({"optimizer": optimizer.state_dict()}, policy, optimizer, critic)

    def test_custom_capture_shape_and_checkpoint_metadata(self):
        import numpy as np
        import torch

        from tetris_ai.learning import ACTION_MASKS, Policy, load_policy

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom.pt"
            metadata = {"width": 192, "height": 128}
            torch.save(
                dict(
                    format=1,
                    action_masks=ACTION_MASKS,
                    policy=Policy().state_dict(),
                    observation=metadata,
                ),
                path,
            )
            model = load_policy(path, "cpu")
            self.assertEqual(model.observation, metadata)
            mask, _ = model.act(np.zeros((128, 192, 3), dtype=np.uint8))
            self.assertIn(mask, ACTION_MASKS)

    def test_old_checkpoint_preserves_logits_and_can_initialize_expanded_policy(self):
        import torch

        from tetris_ai.learning import ACTION_MASKS, Policy, load_policy
        from tetris_ai.train import main

        masks = tuple(
            move | rotation | drop
            for drop in (0, 4, 32)
            for rotation in (0, 8, 16)
            for move in (0, 1, 2)
        ) + (64, 65, 66)
        self.assertIn(128 | 32 | 1, ACTION_MASKS)
        self.assertEqual(ACTION_MASKS[: len(masks)], masks)
        with tempfile.TemporaryDirectory() as directory:
            legacy = Path(directory) / "old.pt"
            upgraded = Path(directory) / "expanded.pt"
            old = Policy(masks)
            torch.save(dict(format=1, action_masks=masks, policy=old.state_dict()), legacy)
            frame = torch.zeros(1, 64, 96, 3, dtype=torch.uint8)
            original = old(frame)[0]
            loaded = load_policy(legacy, "cpu")
            torch.testing.assert_close(loaded(frame)[0], original)
            main(
                [
                    "--updates",
                    "1",
                    "--envs",
                    "1",
                    "--horizon",
                    "1",
                    "--epochs",
                    "1",
                    "--device",
                    "cpu",
                    "--init-policy",
                    str(legacy),
                    "--output",
                    str(upgraded),
                    "--learning-rate",
                    "1e-30",
                ]
            )
            current = load_policy(upgraded, "cpu")
            self.assertEqual(len(current.action_masks), len(ACTION_MASKS))
            torch.testing.assert_close(current(frame)[0][:, : len(masks)], original)

    def test_planning_stage_starts_from_trained_policy(self):
        import io
        import json
        from contextlib import redirect_stdout

        import torch

        from tetris_ai.train import main

        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory) / "baseline.pt"
            planned = Path(directory) / "planned.pt"
            args = [
                "--envs",
                "1",
                "--horizon",
                "2",
                "--epochs",
                "1",
                "--updates",
                "1",
                "--device",
                "cpu",
                "--max-ticks",
                "2",
            ]
            main([*args, "--output", str(baseline)])
            logs = io.StringIO()
            with redirect_stdout(logs):
                main(
                    [
                        *args,
                        "--planner",
                        "--planner-warmup",
                        "0",
                        "--seed",
                        "234",
                        "--init-policy",
                        str(baseline),
                        "--output",
                        str(planned),
                        "--learning-rate",
                        "1e-30",
                    ]
                )
            stats = json.loads(logs.getvalue().strip())
            self.assertEqual(stats["outcomes"], 1)
            self.assertGreaterEqual(stats["lines"], 0)
            self.assertGreater(stats["distillation_loss"], 0)
            base = torch.load(baseline, weights_only=True)
            stage = torch.load(planned, weights_only=True)
            self.assertIsNotNone(stage["planner"])
            self.assertEqual(stage["update"], 1)
            for key, tensor in base["policy"].items():
                torch.testing.assert_close(tensor, stage["policy"][key], rtol=0, atol=1e-28)
