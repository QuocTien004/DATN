"""Collect c23 trajectories and aligned expert labels for an offline braking probe."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "models").is_dir() and (p / "envs").is_dir())))
from envs.metadrive_wrapper import make_env
from evaluation.evaluate import LatentActorPolicy
from evaluation.safety_shield import AdaptiveTrafficAvoidanceShield
from models.actor_critic import ActorCritic
from models.world_model import build_world_model, load_world_model_state
from utils.demonstrations import bounded_expert_action
from utils.seed import set_seed


def closest_approach(vehicle):
    """Predicted separation (m) and time (s) under current relative velocity."""
    heading = vehicle.heading_theta
    forward = np.array([np.cos(heading), np.sin(heading)])
    left = np.array([-forward[1], forward[0]])
    best_distance, best_time = 50.0, 4.0
    for obj in vehicle.lidar.get_surrounding_objects(vehicle):
        if not hasattr(obj, "heading_theta") or not hasattr(obj, "speed_km_h"):
            continue
        offset = np.asarray(obj.position) - vehicle.position
        x, y = offset @ forward, offset @ left
        if not (-6 < x < 45 and abs(y) < 28):
            continue
        angle = obj.heading_theta - heading
        relative = (
            np.array(
                [obj.speed_km_h * np.cos(angle) - vehicle.speed_km_h, obj.speed_km_h * np.sin(angle)]
            )
            / 3.6
        )
        position = np.array([x, y])
        time = float(np.clip(-(position @ relative) / (relative @ relative + 0.01), 0.0, 4.0))
        distance = float(np.linalg.norm(position + time * relative))
        if time > 0.05 and distance < best_distance:
            best_distance, best_time = distance, time
    return np.array([best_distance, best_time])


def load_policy(ck, device):
    if ck["state_dim"] != 23 or ck["action_dim"] != 2:
        raise ValueError("Expected a c23 checkpoint with two actions")
    wm = build_world_model(ck["wm_cfg"], tuple(ck["image_shape"]), 23, 2, device, include_decoder=False)
    load_world_model_state(wm, ck)
    ac = ActorCritic(ck["actor_critic_cfg"], wm["rssm"].deter_dim, wm["rssm"].stoch_size, 2).to(device)
    ac.load_state_dict(ck["actor_critic"], strict=True)
    if ac.actor.control_state_source != "observed" or ac.actor.control_state_dim != 23:
        raise ValueError("Expected the observed 23D Actor")
    return LatentActorPolicy(wm["encoder"], wm["rssm"], ac, device=device)


def collect_episode(env, policy, obs, max_steps):
    from metadrive.examples import expert

    shield = AdaptiveTrafficAvoidanceShield()
    policy.reset()
    data = {k: [] for k in ("state", "hz", "approach", "speed", "action", "expert")}
    for _ in range(max_steps):
        rgb = obs["image"]
        if rgb.shape != (64, 64, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected real 64x64 uint8 RGB from MetaDrive")
        action = policy(obs)
        vehicle = env._env.agent
        teacher, _ = shield.modulate_action(
            bounded_expert_action(expert(vehicle, deterministic=True), 2), vehicle
        )
        latent = torch.cat([policy._latent["h"].flatten(), policy._latent["z"].flatten()])
        data["hz"].append(latent.cpu().numpy().astype(np.float16))
        data["state"].append(obs["state"].copy())
        data["approach"].append(closest_approach(vehicle))
        data["speed"].append(float(vehicle.speed_km_h))
        data["expert"].append(teacher.copy())
        data["action"].append(action.copy())
        obs, _, terminal, truncated, _ = env.step(action)
        if terminal or truncated:
            break
    return {key: np.asarray(values) for key, values in data.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start-seed", type=int, required=True)
    p.add_argument("--maps", type=int, required=True)
    p.add_argument("--max-steps", type=int, default=650)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = p.parse_args()
    if args.maps < 1 or not 13 <= args.max_steps <= 1400 or args.start_seed < 0:
        p.error("Use positive map count, nonnegative seed and 13..1400 steps")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    policy = load_policy(ck, torch.device(args.device))
    seeds = list(range(args.start_seed, args.start_seed + args.maps))
    manifest = dict(
        schema=1,
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        seeds=seeds,
        densities=[0.1, 0.2],
        max_steps=args.max_steps,
        horizon=1400,
        accident_prob=0.0,
        device=args.device,
    )
    args.out.mkdir(exist_ok=True, parents=True)
    index = args.out / "manifest.json"
    if index.exists():
        if json.loads(index.read_text()) != manifest:
            p.error("Output already belongs to a different collection")
    else:
        if any(args.out.iterdir()):
            p.error("Choose an empty output directory")
        tmp = index.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2))
        tmp.replace(index)
    for density in manifest["densities"]:
        set_seed(seeds[0])
        env = make_env(
            dict(
                ck["env_cfg"],
                start_seed=seeds[0],
                num_scenarios=len(seeds),
                horizon=1400,
                traffic_density=density,
                accident_prob=0.0,
            )
        )
        try:
            for seed in seeds:
                set_seed(seed)
                obs, _ = env.reset(seed=seed)
                dest = args.out / f"episode_{round(density * 100)}_{seed}.npz"
                if dest.is_file():
                    continue
                data = collect_episode(env, policy, obs, args.max_steps)
                if not all(np.isfinite(v).all() for v in data.values()):
                    raise ValueError("Non-finite observation or label")
                tmp = dest.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **data)
                tmp.replace(dest)
                print(dest.name, len(data["state"]), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
