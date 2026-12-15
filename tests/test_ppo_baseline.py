from __future__ import annotations

import unittest
import numpy as np
import torch

from models.baselines.ppo_agent import PPOAgent, PPOPolicyAdapter
from training.baselines.ppo_trainer import PPORolloutBuffer


class TestPPOBaseline(unittest.TestCase):
    def test_agent_shapes_and_adapter(self) -> None:
        wm_cfg = {"encoder": {"cnn_channels": [32, 64, 128, 256], "mlp_hidden": [256, 256], "embed_dim": 512}}
        ppo_cfg = {"actor_hidden": [256, 256], "critic_hidden": [256, 256], "init_log_std": -0.5}
        agent = PPOAgent(wm_cfg, ppo_cfg, state_dim=23, image_shape=(64, 64, 3), action_dim=2)

        img = torch.rand(4, 3, 64, 64)
        state = torch.randn(4, 23)
        exec_act, raw_act, logp, ent, val = agent.get_action_and_value(img, state)

        self.assertEqual(tuple(exec_act.shape), (4, 2))
        self.assertEqual(tuple(raw_act.shape), (4, 2))
        self.assertEqual(tuple(logp.shape), (4,))
        self.assertEqual(tuple(ent.shape), (4,))
        self.assertEqual(tuple(val.shape), (4,))
        self.assertTrue(torch.all(exec_act >= -1.0) and torch.all(exec_act <= 1.0))

        # Exact log_prob reproducibility check (ratio == 1.0 at epoch 0)
        _, _, logp2, _, _ = agent.get_action_and_value(img, state, raw_action=raw_act)
        self.assertTrue(torch.allclose(logp, logp2, atol=1e-6))

        adapter = PPOPolicyAdapter(agent, device=torch.device("cpu"), deterministic=True)
        obs = {
            "image": np.zeros((64, 64, 3), dtype=np.uint8),
            "state": np.zeros((23,), dtype=np.float32),
        }
        act_np = adapter(obs)
        self.assertEqual(act_np.shape, (2,))
        self.assertEqual(act_np.dtype, np.float32)

    def test_gae_terminated_vs_truncated(self) -> None:
        buf = PPORolloutBuffer(rollout_steps=3, image_shape=(64, 64, 3), state_dim=23, action_dim=2)
        dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)
        dummy_state = np.zeros((23,), dtype=np.float32)
        dummy_act = np.zeros((2,), dtype=np.float32)

        # Step 0: normal step (r=1, V=2, done=False)
        buf.add(dummy_img, dummy_state, dummy_act, 0.0, reward=1.0, done=False, value=2.0, terminal_value=0.0)
        # Step 1: timeout truncation (r=1, V=3, done=True, terminal_value=10.0)
        buf.add(dummy_img, dummy_state, dummy_act, 0.0, reward=1.0, done=True, value=3.0, terminal_value=10.0)
        # Step 2: true crash termination (r=-5, V=1, done=True, terminal_value=0.0)
        buf.add(dummy_img, dummy_state, dummy_act, 0.0, reward=-5.0, done=True, value=1.0, terminal_value=0.0)

        gamma = 0.99
        lam = 0.95
        buf.compute_gae(last_value=99.0, gamma=gamma, gae_lambda=lam)

        # Step 2: true terminal -> delta = -5 + 0 - 1 = -6 (ignores last_value=99)
        self.assertAlmostEqual(float(buf.advantages[2]), -6.0, places=5)
        # Step 1: truncated -> delta = 1 + 0.99 * 10 - 3 = 7.9 (does NOT leak step 2's -6.0!)
        self.assertAlmostEqual(float(buf.advantages[1]), 7.9, places=5)
        # Step 0: non-terminal -> delta0 = 1 + 0.99 * 3 - 2 = 1.97; adv0 = 1.97 + 0.99*0.95*7.9
        expected_adv0 = 1.97 + gamma * lam * 7.9
        self.assertAlmostEqual(float(buf.advantages[0]), expected_adv0, places=4)


if __name__ == "__main__":
    unittest.main()
