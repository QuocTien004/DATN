"""c23 Studio regression tests. No simulator or CUDA needed."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from demo_ui.recording import EpisodeWriter, export_episode, import_episode, sha256
from demo_ui.studio.server import Studio, catalog
from demo_ui.studio.simulation import config
from demo_ui.studio.trace import inputs, picture
from evaluation.safety_shield import AdaptiveTrafficAvoidanceShield

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "demo_samples/tab2"


def sample():
    with Image.open(SAMPLES / "c23_step0.png") as f:
        im = np.array(f)
    vec = json.loads((SAMPLES / "c23_step0_sensors.json").read_text())
    return im, vec


class ConfigTests(unittest.TestCase):
    def test_selected_bundle_precedes_legacy_and_legacy_remains_available(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            legacy = root / "old_warmup_c23.pt"
            legacy.touch()
            (root / "c23_other.pt").touch()
            self.assertEqual(catalog(root, root)["models"][0], legacy.name)
            selected = root / "c23_best_val.pt"
            selected.touch()
            self.assertEqual(
                catalog(root, root)["models"],
                [selected.name, legacy.name, "c23_other.pt"],
            )

    def test_rng_and_control(self):
        with patch("demo_ui.studio.simulation.secrets.randbelow", return_value=733):
            self.assertEqual(config(dict(random=True))["seed"], 734)
        for a in (0, 1):
            c = config(dict(accident=a, density=0.2, seed=52991))
            self.assertEqual((c["seed"], c["accident"], c["density"]), (52991, a, 0.2))

    def test_invalid(self):
        for cfg in [
            dict(seed=-1),
            dict(density=1.2),
            dict(horizon=0),
            dict(accident=float("nan")),
            dict(repeat=2.5),
            dict(random="yes"),
            dict(shield=1),
        ]:
            with self.assertRaises(ValueError):
                config(cfg)

    def test_rgb_and_c23(self):
        im, v = sample()
        out = inputs(picture(im), v)
        np.testing.assert_array_equal(im, out["image"])
        self.assertEqual(out["state"].dtype, np.float32)
        for bad in (
            v[:19],
            [True] + v[1:],
            v[:-1] + [-0.1],
            v[:-1] + [np.inf],
            v[:-1] + [1.1],
        ):
            with self.assertRaises(ValueError):
                inputs(picture(im), bad)
        with self.assertRaises(ValueError):
            inputs(picture(im[:32]), v)
        with self.assertRaises(ValueError):
            inputs(picture(im[:, :, 0]), v)

    def test_why_does_not_change_controls(self):
        car = SimpleNamespace(
            position=np.array([0.0, 0.0]),
            speed_km_h=25.0,
            lidar=None,
            heading_theta=0.0,
            lane_index=("X", "J"),
        )
        act = np.array([0.41, 0.89], dtype=np.float32)
        plain, d = AdaptiveTrafficAvoidanceShield().modulate_action(act, car)
        trace = {}
        logged, d2 = AdaptiveTrafficAvoidanceShield().modulate_action(
            act, car, trace=trace
        )
        np.testing.assert_array_equal(plain, logged)
        self.assertEqual(d, d2)
        self.assertEqual([e["reason"] for e in trace["events"]], ["turn", "junction"])


class PortableTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.api = Studio(self.root, self.root, True)
        self.addCleanup(self.api.call, "quit")

    def test_old_reader_and_pause(self):
        im, v = sample()
        w = EpisodeWriter(self.root, dict(map_seed=10))
        for i in range(2):
            w.append(dict(state=v, action_executed=[0.0, 0.0]), im)
        w.close()
        self.api.call("replay", dict(name=w.folder.name))
        self.api.call("step")
        a = self.api.view()
        self.api.call("pause")
        self.assertEqual(a["snap"], self.api.view()["snap"])
        self.assertIsNone(self.api.proc)
        self.api.call("reset")
        self.assertEqual(self.api.view()["index"], 0)
        self.assertIsNone(self.api.view()["init"]["first_change"])

    def test_first_intervention_compares_command_not_threat(self):
        im, v = sample()
        w = EpisodeWriter(self.root, dict(map_seed=10))
        for change in (False, True, True):
            w.append(
                dict(
                    state=v,
                    shield={"threat_detected": 1},
                    changed=change,
                    action_executed=[0.0, -1.0 if change else 0.0],
                ),
                im,
            )
        w.close()
        self.api.call("replay", dict(name=w.folder.name))
        index = self.api.view()["init"]["first_change"]
        self.assertEqual(index, 1)
        self.api.call("seek", dict(index=index))
        self.assertTrue(self.api.view()["snap"]["changed"])

    def test_protected_sidecar_roundtrip(self):
        im, v = sample()
        w = EpisodeWriter(self.root, {})
        side = w.folder / "frames/0.json"
        side.write_text(
            json.dumps(
                dict(scene=picture(im), next_image=picture(im), trace=dict(state=v))
            )
        )
        w.append(
            dict(
                trace_file="frames/0.json",
                trace_sha256=sha256(side),
                state=v,
                action_executed=[0.0, 0.0],
            ),
            im,
        )
        w.close()
        r = import_episode(export_episode(w.folder), self.root)
        self.api.call("replay", dict(name=r.folder.name))
        self.assertEqual(self.api.view()["snap"]["trace"]["state"], v)
        side.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "trung gian"):
            self.api.call("replay", dict(name=w.folder.name))

    def test_replay_only_cannot_load_or_enter_live(self):
        with self.assertRaises(ValueError):
            self.api.call("load", dict(checkpoint="x.pt"))
        self.assertIsNone(self.api.proc)
        self.assertEqual(self.api.view()["mode"], "idle")

    def test_real_checkpoint_sample_when_present(self):
        path = ROOT / "checkpoints/critic_warmup/continuous_seed0_refit_warmup_c23.pt"
        if not path.exists():
            self.skipTest("No local c23 checkpoint")
        import copy

        import torch

        from demo_ui.studio.simulation import Simulation

        sim = Simulation(path.parent, self.root)
        sim.load(dict(checkpoint=path.name))
        im, v = sample()
        obs = inputs(picture(im), v)
        policy = sim.engine.policy
        reference = copy.copy(policy)
        reference.reset()
        original = reference(obs)
        act, trace = sim.capture.call(policy, obs)
        np.testing.assert_array_equal(original, act)
        state = policy._latent
        previous = policy._previous_action
        test = sim.experiment(dict(image=picture(im), state=v, history="initial"))
        self.assertEqual(test, trace)
        self.assertIs(previous, policy._previous_action)
        self.assertIs(state, policy._latent)
        self.assertTrue(torch.equal(state["z"], reference._latent["z"]))
        self.assertTrue(torch.equal(state["h"], reference._latent["h"]))
        self.assertFalse(state["z"].requires_grad)
        sim.capture.close()
