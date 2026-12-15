import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts.experiments.brake_probe.collect_brake_replay import closest_approach
from scripts.experiments.brake_probe.eval_brake_probe import PairedPolicy, passes
from training.experimental.brake_probe import BrakeProbe, engaged, metrics, observations, replay_index, sample_times


def make_probe():
    return BrakeProbe(
        np.zeros(1), np.ones((1, 1)), np.zeros(51), np.ones(51), np.zeros(51), 1, 0, True, -0.12
    )


class BrakeProbeTests(unittest.TestCase):
    def test_alignment_and_causal_features(self):
        actor, teacher, speed = np.zeros(28), np.zeros(28), np.full(28, 20)
        teacher[17:20] = -0.5
        self.assertEqual([i for i, label in sample_times(actor, teacher, speed) if label], [12])
        state = np.arange(28.0)[:, None]
        result = observations(state, state, state, [12])
        state[13:] = -9999
        for a, b in zip(result, observations(state, state, state, [12])):
            np.testing.assert_equal(a, b)
        np.testing.assert_equal(result[0], [[12, 5]])
        with self.assertRaises(ValueError):
            observations(state, state, state, [4])

    def test_approach_geometry(self):
        obj = SimpleNamespace(position=np.array([10.0, 0]), heading_theta=0.0, speed_km_h=0.0)
        ego = SimpleNamespace(
            position=np.zeros(2),
            heading_theta=0.0,
            speed_km_h=36.0,
            lidar=SimpleNamespace(get_surrounding_objects=lambda v: [obj]),
        )
        self.assertAlmostEqual(closest_approach(ego)[1], 1.0, places=3)
        obj.position[0] = -10
        np.testing.assert_equal(closest_approach(ego), [50, 4])

    def test_hold_and_release(self):
        alarms = np.zeros(18, dtype=bool)
        alarms[[2, 6, 13]] = True
        speed = np.full(18, 10.0)
        speed[15] = 2
        np.testing.assert_equal(np.where(engaged(alarms, speed))[0], [6, 7, 8, 9, 10, 11, 13, 14])

    def test_checkpoint_validation(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "probe.npz"
            probe = make_probe()
            probe.save(path, "c23", [1, 2])
            loaded, source, seeds = BrakeProbe.load(path)
            self.assertEqual((source, seeds, loaded.correction), ("c23", [1, 2], -0.12))
            with self.assertRaises(FileExistsError):
                probe.save(path, "c23", [1, 2])
            probe.correction = 3.0
            path = Path(d) / "bad.npz"
            probe.save(path, "c23", [1, 2])
            with self.assertRaises(ValueError):
                BrakeProbe.load(path)

    def test_manifest_refuses_partial_and_duplicate_maps(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "manifest.json").write_text(
                json.dumps(
                    dict(
                        schema=1,
                        seeds=[11],
                        checkpoint_sha256="c23",
                        horizon=1400,
                        max_steps=650,
                        accident_prob=0.0,
                        densities=[0.1, 0.2],
                    )
                )
            )
            with self.assertRaises(FileNotFoundError):
                replay_index([root])
            for a in [10, 20]:
                (root / f"episode_{a}_11.npz").touch()
            with self.assertRaises(ValueError):
                replay_index([root, root])

    def test_metrics_separate_trial_from_strict(self):
        probe = make_probe()
        probe.coef[0] = 1
        probe.intercept = 0
        x = np.zeros((30, 46))
        x[:, 0] = [1] * 4 + [-0.5] * 6 + [-1] * 20
        dense = np.arange(30) < 10
        data = dict(
            x=x,
            hz=np.zeros((30, 1)),
            cpa=np.zeros((30, 4)),
            pos=dense,
            dense=dense,
            speed=np.ones(30),
            steer=np.zeros(30),
        )
        result = metrics(probe, data)
        self.assertEqual((result["detected"], result["ordered"], result["false_alarms"]), (4, 10, 0))
        self.assertTrue(result["trial_pass"])
        self.assertFalse(result["strict_pass"])

    def test_live_feedback_and_reset(self):
        class Base:
            def reset(self):
                self.executed = []
                self._latent = dict(h=torch.zeros(1), z=torch.empty(0))

            def __call__(self, obs):
                return np.array([0.2, -0.95], dtype=np.float32)

            def record_executed_action(self, action):
                self.executed.append(action.copy())

        ego = SimpleNamespace(
            speed_km_h=12.0,
            heading_theta=0.0,
            lidar=SimpleNamespace(get_surrounding_objects=lambda v: []),
        )
        p = PairedPolicy(Base(), make_probe(), SimpleNamespace(_env=SimpleNamespace(agent=ego)))
        p.reset()
        for _ in range(6):
            action = p(dict(state=np.zeros(23)))
        np.testing.assert_allclose(action, [0.2, -1])
        np.testing.assert_equal(p.base.executed[-1], action)
        p.reset()
        np.testing.assert_allclose(p(dict(state=np.zeros(23))), [0.2, -0.95])

    def test_immediate_release_in_live_policy(self):
        from unittest.mock import Mock

        ego = SimpleNamespace(speed_km_h=12., heading_theta=0.,
                              lidar=SimpleNamespace(get_surrounding_objects=lambda _: []))
        env = SimpleNamespace(_env=SimpleNamespace(agent=ego))
        for hold, delay, expected in [
            (0, 0, [0.38, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]),
            (5, 0, [0.38] * 6 + [0.5]),
            (0, 5, [0.5] * 5 + [0.38, 0.5]),
        ]:
            base = Mock(return_value=np.array([0.1, 0.5], dtype=np.float32))
            base._latent = {"h": torch.zeros(1), "z": torch.empty(0)}
            probe = make_probe()
            probe.score = Mock(side_effect=[np.array([2.])] + [np.array([-2.])] * 6)
            policy = PairedPolicy(base, probe, env, hold, delay)
            policy.reset()
            actions = [policy({"state": np.zeros(23)}) for _ in range(12)]
            np.testing.assert_allclose([a[1] for a in actions[5:]], expected)
            for call, action in zip(base.record_executed_action.call_args_list, actions):
                np.testing.assert_equal(call.args[0], action)
            policy.reset()
            self.assertFalse(any(policy.pending_alarms))

    def test_paired_gate(self):
        base = dict(finish=3, crash=1, out=0, route=0.75)
        self.assertFalse(passes(base, dict(base, route=0.72), 0.1))
        self.assertFalse(passes(base, dict(base, finish=4, crash=2), 0.2))
        self.assertTrue(passes(base, dict(base, route=0.80), 0.2))
