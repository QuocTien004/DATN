import unittest

import numpy as np
import torch

from models.actor_critic import Actor
from scripts.experiments.brake_probe.refit_c23_throttle import apply_delta, evaluate_delta, fit_delta


class ThrottleRetentionTests(unittest.TestCase):
    def test_separable_teacher_targets_and_balanced_sampling(self):
        easy = dict(x=[[0., 1.], [0., -1.]], easy=[0., 0.], hard=[1., 1.])
        hard = dict(x=[[1., 0.], [-1., 0.]], easy=[0., 0.], hard=[1., -1.])
        d = fit_delta(easy, hard)
        self.assertLess(evaluate_delta(easy, d, "easy")["candidate_logit_rmse"], 1e-9)
        self.assertLess(evaluate_delta(hard, d, "hard")["candidate_logit_rmse"], 0.01)
        larger = {k: np.repeat(v, 5, axis=0) for k, v in easy.items()}
        np.testing.assert_allclose(d, fit_delta(larger, hard))

    def test_changes_only_throttle_row_even_after_reload(self):
        config = dict(control_state_dim=23, control_state_mean=[0.]*23, control_state_std=[1.]*23)
        actor = Actor(config, 8, 4, 2)
        restored = Actor(config, 8, 4, 2)
        head = actor.net[-1]
        before = {k: v.clone() for k, v in actor.state_dict().items()}
        d = np.full(head.in_features + 1, .1)
        apply_delta(actor, d)
        restored.load_state_dict(actor.state_dict(), strict=True)
        for name, value in restored.state_dict().items():
            expected = before[name]
            if name in {f"net.{len(actor.net)-1}.weight", f"net.{len(actor.net)-1}.bias"}:
                expected[1] += .1
            torch.testing.assert_close(value, expected)

    def test_rejects_bad_cache(self):
        cache = dict(x=[[1.]], easy=[1.], hard=[float("nan")])
        with self.assertRaises(ValueError):
            fit_delta(cache, cache)
