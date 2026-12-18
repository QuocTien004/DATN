"""CPU-only regression checks with tiny synthetic inputs, not driving results."""
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from evaluation.safety_shield import AdaptiveTrafficAvoidanceShield
from models.world_model import build_world_model
from utils.demonstrations import file_sha256, write_collection_manifest
from utils.replay_buffer import ReplayBuffer, Transition

train = importlib.import_module("scripts.c23_pipeline.03_train_actor_critic_c23")
evaluate = importlib.import_module("scripts.c23_pipeline.04_evaluate_c23")


class C23PipelineTests(unittest.TestCase):
    def test_actor_posterior_schedule(self):
        for mode, expected in (("alternating", [True, False, True]),
                               ("deterministic", [True] * 3), ("stochastic", [False] * 3)):
            self.assertEqual([train.actor_posterior_is_deterministic(mode, i)
                              for i in range(1, 4)], expected)
        with self.assertRaises(ValueError):
            train.actor_posterior_is_deterministic("invalid", 1)

    def test_shield_options_change_action_only_when_requested(self):
        action = np.array([0., .8], dtype=np.float32)

        def run(x, y, **kwargs):
            lead = SimpleNamespace(position=np.array([x, y]), speed_km_h=36., heading_theta=0.)
            ego = SimpleNamespace(position=np.zeros(2), speed_km_h=36., heading_theta=0.,
                                  lane_index=("0S0_0_", "1S0_0_", 0),
                                  lidar=SimpleNamespace(get_surrounding_objects=lambda _: [lead]))
            return AdaptiveTrafficAvoidanceShield(**kwargs).modulate_action(action, ego)

        self.assertFalse(run(14., 2.3)[1]["threat_detected"])
        self.assertTrue(run(14., 2.3, corridor_width=2.4)[1]["threat_detected"])
        self.assertEqual(run(14., 0.)[0][1], action[1])
        self.assertLess(run(14., 0., desired_time_gap=1.2)[0][1], 0.)
        for kw in ({"corridor_width": 0}, {"desired_time_gap": float("nan")}):
            with self.assertRaises(ValueError):
                AdaptiveTrafficAvoidanceShield(**kw)

    def test_training_and_eval_record_effective_configuration(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            shape = (16, 16, 3)
            wm_cfg = {
                "encoder": {"cnn_channels": [4], "mlp_hidden": [4], "embed_dim": 4},
                "rssm": {"deter_dim": 4, "stoch_dim": 2, "stoch_classes": 2, "hidden_dim": 4},
                "predictors": {"reward_hidden": [4], "continue_hidden": [4]},
            }
            model = build_world_model(wm_cfg, shape, 23, 2, torch.device("cpu"), include_decoder=False)
            wm = root / "wm.pt"
            env_cfg = {"state_dim": 23, "image_height": 16, "image_width": 16, "horizon": 1000}
            torch.save({"models": {k: v.state_dict() for k, v in model.items()}, "wm_cfg": wm_cfg,
                        "env_cfg": env_cfg, "transition_contract": 2, "image_shape": shape,
                        "state_dim": 23, "action_dim": 2}, wm)
            buffer = ReplayBuffer(10, shape, 23, 2, sequence_length=4)
            img, state = np.zeros(shape, np.uint8), np.zeros(23, np.float32)
            for i in range(8):
                buffer.add(Transition(img, state, np.zeros(2, np.float32), 1., i % 4 == 3,
                                      img, state), is_first=i % 4 == 0)
            replay = root / "fixture.npz"
            buffer.save(replay)
            write_collection_manifest(replay, {"policy": "pure_expert", "expert_deterministic": True,
                                               "action_transform": "clip[-1,1]", "fixture": True})
            ckpt, cfg = root / "model.pt", root / "test.yaml"
            cfg.write_text(json.dumps({
                "buffer": {"sequence_length": 4, "term_ratio": 0.75},
                "stage3_training": {"critic_warmup_updates": 1, "actor_updates": 2,
                                    "critic_guided": False, "posterior_mode": "stochastic",
                                    "batch_size": 2, "burn_in": 1},
                "actor_critic": {"actor_hidden": [8], "critic_hidden": [8]},
            }), encoding="utf-8")
            cmd = ["train", "--config", str(cfg), "--wm-checkpoint", str(wm),
                   "--expert-buffer", str(replay), "--out-checkpoint", str(ckpt),
                   "--log-dir", str(root), "--device", "cpu"]
            with patch.object(sys, "argv", cmd), patch.object(
                train.ReplayBuffer, "load", return_value=buffer
            ), patch.object(buffer, "sample", wraps=buffer.sample) as sample, patch.object(
                train, "train_imitation_step", wraps=train.train_imitation_step
            ) as update:
                train.main()
            self.assertEqual([x.kwargs["term_ratio"] for x in sample.call_args_list], [.75] * 3)
            self.assertEqual([x.kwargs["critic_guided"] for x in update.call_args_list], [False] * 2)
            self.assertEqual([x.kwargs["deterministic_posterior"] for x in update.call_args_list], [False] * 2)
            saved = train.load_checkpoint(ckpt, map_location="cpu")
            self.assertEqual(saved["checkpoint_kind"], "bc_actor_c23")
            self.assertEqual(saved["imitation"]["run_config"],
                             json.loads((root / "run_config.json").read_text(encoding="utf-8")))
            output = root / "episode.json"
            cmd = ["evaluate", "--checkpoint", str(ckpt), "--device", "cpu", "--episodes", "1",
                   "--start-seed", "10123", "--horizon", "1400", "--safety-shield",
                   "--time-gap", "0.7", "--corridor-width", "2.1", "--output", str(output)]
            obs = {"image": img, "state": state}
            env = SimpleNamespace(reset=lambda seed: (obs, {}), close=lambda: None,
                                  step=lambda _: (obs, 0., True, False, {"arrive_dest": True}),
                                  vehicle=None)
            def create_env(config):
                env.env_cfg = config
                return env

            with patch.object(sys, "argv", cmd), patch.object(evaluate, "make_env", create_env):
                evaluate.main()
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["horizon"], 1400)
            self.assertEqual(result["episodes"][0]["seed"], 10123)
            run = result["run_config"]
            self.assertEqual(run["checkpoint_sha256"], file_sha256(ckpt))
            self.assertEqual(run["shield"]["desired_time_gap"], .7)
            self.assertEqual(run["shield"]["corridor_width"], 2.1)
            self.assertEqual(run["source_sha256"]["models/actor_critic.py"],
                             file_sha256(evaluate._ROOT / "models/actor_critic.py"))
