#!/usr/bin/env python
"""
Phase A entrypoint: collect bootstrap transitions into the replay buffer.

Examples
--------
# Print observation shapes only (1 reset):
python scripts/c23_pipeline/01_collect_data.py --config configs/train.yaml --dry-run

# Collect random-policy data:
python scripts/c23_pipeline/01_collect_data.py --config configs/train.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "models").is_dir() and (p / "envs").is_dir())
# Nested MetaDrive package must precede repo root (folder also named metadrive/).
for _p in (str(_ROOT), str(_ROOT / "metadrive")):
    if _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "metadrive"))

from envs.metadrive_wrapper import make_env
from training.collect import collect_steps, random_action
from utils.config import load_experiment_configs
from utils.logger import Logger
from utils.replay_buffer import ReplayBuffer
from utils.seed import set_seed
from utils.demonstrations import write_collection_manifest, bounded_expert_action


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bootstrap data collection for World Model")
    p.add_argument("--config", type=str, default="configs/train.yaml")
    p.add_argument("--env-config", type=str, default=None)
    p.add_argument("--wm-config", type=str, default=None)
    p.add_argument("--steps", type=int, default=None, help="Override bootstrap.num_steps")
    p.add_argument("--policy", type=str, default=None, choices=["mixed_expert", "random", "pure_expert"], help="pure_expert is deterministic, has no noise/fallback, and is suitable for imitation")
    p.add_argument("--dry-run", action="store_true", help="Reset once and print obs shapes")
    p.add_argument("--out", type=str, default=None, help="Output .npz path for buffer")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configs = load_experiment_configs(args.config, args.env_config, args.wm_config)
    train_cfg = configs["train"]
    env_cfg = configs["env"]
    out = Path(args.out or str(Path(train_cfg.get("paths", {}).get("buffer_dir", "data/replay_buffer")) / "bootstrap.npz"))
    if not args.dry_run and out.exists():
        raise FileExistsError(f"Replay already exists: {out}. Choose a new --out to preserve prior data.")

    seed = int(train_cfg.get("seed", 0))
    set_seed(seed)

    logger = Logger(
        experiment_name=f"{train_cfg.get('experiment_name', 'wm')}_bootstrap",
        log_dir=train_cfg.get("paths", {}).get("log_dir", "logs"),
        wandb_cfg={"enabled": False},
    )

    env = make_env(env_cfg)
    try:
        obs, info = env.reset(seed=seed)
        image = obs["image"]
        state = obs["state"]
        action_dim = int(env.action_space.shape[0])

        print("=== Observation check ===")
        print(f"image.shape = {image.shape}, dtype = {image.dtype}")
        print(f"state.shape = {state.shape}, dtype = {state.dtype}")
        print(f"action_dim  = {action_dim}")
        print(f"info keys   = {list(info.keys())[:20]}...")

        if args.dry_run:
            logger.finish()
            return

        buf_cfg = train_cfg.get("buffer", {})
        boot_cfg = train_cfg.get("bootstrap", {})
        num_steps = int(args.steps if args.steps is not None else boot_cfg.get("num_steps", 20000))

        # Bound replay capacity by the requested collection size to limit memory use.
        cfg_cap = int(buf_cfg.get("capacity", 100_000))
        capacity = min(cfg_cap, num_steps + 100)
        print(f"ReplayBuffer capacity={capacity} (requested steps={num_steps})")

        buffer = ReplayBuffer(
            capacity=capacity,
            image_shape=tuple(image.shape),
            state_dim=int(state.shape[0]),
            action_dim=action_dim,
            sequence_length=int(buf_cfg.get("sequence_length", 64)),
        )

        policy_name = args.policy or boot_cfg.get("policy", "mixed_expert")
        if policy_name == "pure_expert":
            from metadrive.examples import expert

            def policy_fn(obs):
                return bounded_expert_action(expert(env._env.agent, deterministic=True), action_dim)
        elif policy_name == "mixed_expert":
            from metadrive.examples import expert
            import numpy as np

            def policy_fn(obs):
                # 80% expert with slight noise, 20% random exploration
                if np.random.rand() < 0.80:
                    try:
                        act = expert(env._env.agent, deterministic=False)
                        act = np.asarray(act, dtype=np.float32)
                        act[0] += np.random.randn() * 0.10  # slight steering noise
                        return np.clip(act, -1.0, 1.0)
                    except Exception:
                        return random_action(env.action_space)
                else:
                    return random_action(env.action_space)
        elif policy_name == "random":
            policy_fn = lambda o: random_action(env.action_space)
        else:
            raise ValueError(f"Unknown bootstrap policy: {policy_name}")

        stats = collect_steps(
            env,
            buffer,
            num_steps=num_steps,
            policy_fn=policy_fn,
        )
        logger.log(stats)

        saved = buffer.save(out)
        write_collection_manifest(saved, {
            "policy": policy_name, "expert_deterministic": policy_name == "pure_expert",
            "action_transform": "clip[-1,1]",
            "env_cfg": env_cfg, "seed": seed, "steps": num_steps,
            "buffer": buffer.summary(),
        })
        print(f"Saved buffer ({len(buffer)} transitions) -> {saved}")
        print(f"Buffer summary: {buffer.summary()}")
    finally:
        env.close()
        logger.finish()


if __name__ == "__main__":
    main()
