#!/usr/bin/env python
"""Collect clean expert trajectories on 4 groups of hard driving scenarios and merge 60/40 curriculum buffer.

Hard scenario groups covered (Seeds 200..450):
1. Static accident scenes & construction cones blocking lanes (accident_prob = 0.35)
2. Roundabouts (O), Merging Ramps (R/r), T-intersections (T), Sharp curves (C)
3. Unprotected 4-way intersections (X) with dense cross-traffic (traffic_density = 0.22)
4. Slow/stalled vehicle overtaking & lateral bypass via upgraded Safety Shield

Only 100% successful episodes (arrive_dest == True, 0 crash, 0 out_of_road) are accepted.
Merges 15,000 base transitions (60%) from expert_23d_25k.npz + 10,000 hard transitions (40%)
into data/replay_buffer/expert_23d_curriculum.npz (25,000 steps).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "models").is_dir() and (p / "envs").is_dir())
for _p in (str(ROOT), str(ROOT / "metadrive")):
    if _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "metadrive"))

import numpy as np

from envs.metadrive_wrapper import make_env
from evaluation.safety_shield import AdaptiveTrafficAvoidanceShield
from utils.demonstrations import bounded_expert_action, write_collection_manifest
from utils.replay_buffer import ReplayBuffer, Transition
from utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-buffer", default="data/replay_buffer/expert_23d_25k.npz")
    parser.add_argument("--out", default="data/replay_buffer/expert_23d_curriculum.npz")
    parser.add_argument("--base-steps", type=int, default=15000)
    parser.add_argument("--hard-steps", type=int, default=10000)
    parser.add_argument("--start-seed", type=int, default=200)
    parser.add_argument("--traffic-density", type=float, default=0.22)
    parser.add_argument("--accident-prob", type=float, default=0.35)
    args = parser.parse_args()

    set_seed(0)
    base_buf = ReplayBuffer.load(args.base_buffer)
    base_manifest_path = Path(args.base_buffer).with_suffix(".manifest.json")
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    orig_env_cfg = copy.deepcopy(base_manifest["env_cfg"])

    total_cap = args.base_steps + args.hard_steps
    curriculum_buf = ReplayBuffer(
        capacity=total_cap,
        image_shape=base_buf.image_shape,
        state_dim=base_buf.state_dim,
        action_dim=base_buf.action_dim,
        sequence_length=base_buf.sequence_length,
    )

    # 1. Copy 60% (15,000 steps) from clean base expert buffer preserving episode boundaries
    n_base = min(args.base_steps, len(base_buf))
    for i in range(n_base):
        nxt_img = base_buf._term_image.get(i, base_buf.images[min(i + 1, len(base_buf) - 1)])
        nxt_st = base_buf._term_state.get(i, base_buf.states[min(i + 1, len(base_buf) - 1)])
        tr = Transition(
            image=base_buf.images[i],
            state=base_buf.states[i],
            action=base_buf.actions[i],
            reward=float(base_buf.rewards[i]),
            done=bool(base_buf.dones[i]),
            next_image=nxt_img,
            next_state=nxt_st,
            terminated=bool(base_buf.terminated[i]),
        )
        curriculum_buf.add(tr, is_first=bool(base_buf.episode_start[i]))
    print(f"[Curriculum] Loaded {len(curriculum_buf)} base transitions (60%) from {args.base_buffer}", flush=True)

    # 2. Collect 40% (10,000 steps) clean hard-scenario trajectories
    hard_env_cfg = copy.deepcopy(orig_env_cfg)
    hard_env_cfg.update(
        start_seed=args.start_seed,
        num_scenarios=300,
        horizon=1200,
        traffic_density=args.traffic_density,
        accident_prob=args.accident_prob,
        use_render=False,
    )

    from metadrive.examples import expert

    env = make_env(hard_env_cfg)
    shield = AdaptiveTrafficAvoidanceShield()
    collected_hard = 0
    accepted_eps = 0
    rejected_eps = 0
    seed_cursor = args.start_seed
    t0 = time.time()

    try:
        while collected_hard < args.hard_steps:
            seed = args.start_seed + ((seed_cursor - args.start_seed) % 300)
            seed_cursor += 1
            obs, info = env.reset(seed=seed)
            shield.reset()

            ep_transitions: list[tuple[Transition, bool]] = []
            ep_success = False
            for step in range(1200):
                vehicle = env._env.agent
                raw_act = bounded_expert_action(expert(vehicle, deterministic=True), 2)
                act, _ = shield.modulate_action(raw_act, vehicle)
                next_obs, reward, terminated, truncated, info = env.step(act)
                done = bool(terminated or truncated)
                tr = Transition(
                    image=obs["image"],
                    state=obs["state"],
                    action=act,
                    reward=float(reward),
                    done=done,
                    next_image=next_obs["image"],
                    next_state=next_obs["state"],
                    terminated=bool(terminated),
                )
                ep_transitions.append((tr, step == 0))
                obs = next_obs
                if done:
                    ep_success = bool(info.get("arrive_dest", False)) and not bool(info.get("crash", False) or info.get("out_of_road", False))
                    break

            if ep_success and len(ep_transitions) >= 40:
                accepted_eps += 1
                for tr, is_first in ep_transitions:
                    if collected_hard >= args.hard_steps:
                        break
                    if collected_hard + 1 == args.hard_steps:
                        tr.done = True
                    curriculum_buf.add(tr, is_first=is_first)
                    collected_hard += 1
                if accepted_eps % 2 == 0 or collected_hard >= args.hard_steps:
                    print(
                        f"[Curriculum] Hard steps: {collected_hard}/{args.hard_steps} | "
                        f"Accepted clean eps: {accepted_eps} | Rejected failed eps: {rejected_eps} | "
                        f"Elapsed: {time.time()-t0:.1f}s",
                        flush=True,
                    )
            else:
                rejected_eps += 1
    finally:
        env.close()

    out_path = Path(args.out)
    saved = curriculum_buf.save(out_path)
    write_collection_manifest(saved, {
        "policy": "pure_expert",
        "expert_deterministic": True,
        "action_transform": "clip[-1,1]",
        "env_cfg": orig_env_cfg,
        "curriculum_details": {
            "base_steps": n_base,
            "hard_steps": collected_hard,
            "hard_traffic_density": args.traffic_density,
            "hard_accident_prob": args.accident_prob,
            "hard_start_seed": args.start_seed,
            "accepted_clean_episodes": accepted_eps,
            "rejected_failed_episodes": rejected_eps,
        },
        "seed": 0,
        "steps": len(curriculum_buf),
        "buffer": curriculum_buf.summary(),
    })
    print(f"[Curriculum] Saved {len(curriculum_buf)} transitions -> {saved}", flush=True)


if __name__ == "__main__":
    main()
