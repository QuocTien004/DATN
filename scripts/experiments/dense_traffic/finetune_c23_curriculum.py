#!/usr/bin/env python
"""Stage 3: Warm-start Fine-Tune Critic & Critic-Guided Actor from c23.pt on frozen 23D World Model.

1. Freezes the 23D World Model (Encoder + RSSM + Heads) 100% to preserve 0.0% Out-of-Road representation.
2. Warm-starts Actor & Critic weights from checkpoints/critic_warmup/continuous_seed0_refit_warmup_c23.pt.
3. Stage 3A (500 updates, lr=1e-4): Fine-tunes Critic V_psi(h_t, z_t, c_t) on discounted symlog returns from the 60/40 curriculum buffer.
4. Stage 3B (1,200 updates, lr=1e-4): Fine-tunes Actor pi_phi(a_t | h_t, z_t, c_t) with Critic advantage weighting + L2 weight anchor toward c23.pt.
5. Saves self-contained checkpoint to checkpoints/critic_warmup/continuous_seed0_refit_warmup_c23_hard.pt.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "models").is_dir() and (p / "envs").is_dir())
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from models.actor_critic import ActorCritic
from models.experimental.continuous_state import with_continuous_control
from models.world_model import build_world_model, load_world_model_state
from training.batches import replay_batch_to_torch
from training.imitation import _compute_chunk_discounted_symlog_returns
from training.baselines.train_agent import posterior_start_states
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.replay_buffer import ReplayBuffer
from utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", default="checkpoints/critic_warmup/continuous_seed0_refit_warmup_c23.pt")
    parser.add_argument("--curriculum-buffer", default="data/replay_buffer/expert_23d_curriculum.npz")
    parser.add_argument("--out-checkpoint", default="checkpoints/critic_warmup/continuous_seed0_refit_warmup_c23_hard.pt")
    parser.add_argument("--log-path", default="logs/c23_hard_finetune_metrics.jsonl")
    parser.add_argument("--critic-updates", type=int, default=500)
    parser.add_argument("--actor-updates", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--burn-in", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--l2-anchor", type=float, default=1e-3)
    parser.add_argument("--critic-temp", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=0.997)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"[FineTune] Device: {device} | Loading base checkpoint: {args.base_checkpoint}", flush=True)

    ckpt = load_checkpoint(args.base_checkpoint, map_location="cpu")
    replay = ReplayBuffer.load(args.curriculum_buffer)
    replay.sequence_length = 32

    # 1. Build & Freeze 23D World Model
    wm = build_world_model(
        ckpt["wm_cfg"],
        tuple(ckpt.get("image_shape", (64, 64, 3))),
        int(ckpt.get("state_dim", 23)),
        int(ckpt.get("action_dim", 2)),
        device,
        include_decoder=False,
    )
    load_world_model_state(wm, ckpt)
    for mod in wm.values():
        mod.eval().requires_grad_(False)

    # 2. Warm-start ActorCritic from c23.pt
    ac_cfg = copy.deepcopy(ckpt["actor_critic_cfg"])
    if ckpt.get("control_input") in {"continuous", "predicted"}:
        ac_cfg["control_state_source"] = ckpt["control_input"]
    ac = ActorCritic(ac_cfg, wm["rssm"].deter_dim, wm["rssm"].stoch_size, 2).to(device)
    ac.load_state_dict(ckpt["actor_critic"], strict=True)

    # Store frozen copy of original c23 Actor for steering-consistency distillation & L2 weight anchoring
    orig_actor = copy.deepcopy(ac.actor).to(device)
    orig_actor.eval().requires_grad_(False)
    orig_actor_params = {
        name: param.detach().clone()
        for name, param in ac.actor.named_parameters()
    }

    continuous_control = ac.actor.control_state_source == "continuous"

    def get_latent_states(batch: dict[str, torch.Tensor], deterministic: bool) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            states = posterior_start_states(
                batch,
                wm,
                deterministic=deterministic,
                include_control=ac.actor.control_state_dim > 0 and not continuous_control,
            )
            if continuous_control:
                states = with_continuous_control(states, wm["rssm"])
            elif "control" not in states and "state" in batch:
                B, T = batch["state"].shape[:2]
                states["control"] = batch["state"].reshape(B * T, -1)
        return states

    log_file = Path(args.log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with log_file.open("w", encoding="utf-8") as log:
        # ======================================================================
        # STAGE 3A: Fine-Tune Critic on Curriculum Trajectories (500 updates)
        # ======================================================================
        print(f"[Stage 3A] Fine-tuning Critic for {args.critic_updates} updates (lr={args.lr})...", flush=True)
        critic_opt = torch.optim.Adam(ac.critic.parameters(), lr=args.lr)
        ac.critic.train()
        ac.actor.eval()

        for upd in range(1, args.critic_updates + 1):
            batch = replay_batch_to_torch(replay.sample(args.batch_size), device)
            B, T = batch["action"].shape[:2]
            states = get_latent_states(batch, deterministic=(upd % 2 == 0))

            v_pred = ac.critic(
                states["h"],
                states["z"],
                control_state=states.get("control") if ac.critic.control_state_dim > 0 else None,
            ).reshape(B, T)

            with torch.no_grad():
                g_sym = _compute_chunk_discounted_symlog_returns(
                    batch["reward"],
                    batch.get("terminal", batch.get("done")),
                    v_pred.detach(),
                    gamma=args.gamma,
                )

            c_loss = F.mse_loss(v_pred[:, args.burn_in:], g_sym[:, args.burn_in:])
            critic_opt.zero_grad(set_to_none=True)
            c_loss.backward()
            c_gnorm = float(torch.nn.utils.clip_grad_norm_(ac.critic.parameters(), 10.0))
            critic_opt.step()

            if upd % 50 == 0 or upd == args.critic_updates:
                row = {
                    "phase": "critic_finetune",
                    "step": upd,
                    "critic_loss": float(c_loss.detach()),
                    "value_mean": float(v_pred.mean().detach()),
                    "target_symlog_mean": float(g_sym.mean().detach()),
                    "critic_grad_norm": c_gnorm,
                }
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)

        # Synchronize slow target critic with fine-tuned critic
        if getattr(ac, "slow_critic", None) is not None:
            ac.slow_critic.load_state_dict(ac.critic.state_dict())

        # ======================================================================
        # STAGE 3B: Critic-Guided Actor Fine-Tune + L2 Anchor (1,200 updates)
        # ======================================================================
        print(f"[Stage 3B] Fine-tuning Critic-Guided Actor for {args.actor_updates} updates (lr={args.lr}, l2_anchor={args.l2_anchor})...", flush=True)
        actor_opt = torch.optim.Adam(ac.actor.parameters(), lr=args.lr)
        ac.critic.eval()
        ac.actor.train()

        for upd in range(1, args.actor_updates + 1):
            batch = replay_batch_to_torch(replay.sample(args.batch_size), device)
            B, T = batch["action"].shape[:2]
            target = batch["action"]
            states = get_latent_states(batch, deterministic=(upd % 2 == 0))

            pred = ac.act(states, deterministic=True).mean.reshape_as(target)
            with torch.no_grad():
                orig_pred = orig_actor(
                    states["h"],
                    states["z"],
                    deterministic=True,
                    control_state=states.get("control"),
                ).mean.reshape_as(target)
                # Preserve c23.pt's exact 0.0% Out-of-Road lateral steering while adapting longitudinal throttle/braking
                blended_target = target.clone()
                blended_target[..., 0] = orig_pred[..., 0]
                blended_target[..., 1] = 0.70 * orig_pred[..., 1] + 0.30 * target[..., 1]

            error = F.mse_loss(pred[:, args.burn_in:], blended_target[:, args.burn_in:], reduction="none")

            with torch.no_grad():
                v_pred = ac.critic(
                    states["h"],
                    states["z"],
                    control_state=states.get("control") if ac.critic.control_state_dim > 0 else None,
                ).reshape(B, T)
                g_sym = _compute_chunk_discounted_symlog_returns(
                    batch["reward"],
                    batch.get("terminal", batch.get("done")),
                    v_pred,
                    gamma=args.gamma,
                )
                adv = (g_sym[:, args.burn_in:] - v_pred[:, args.burn_in:]).clamp(-4.0, 4.0)
                raw_w = torch.exp(adv / max(args.critic_temp, 1e-3)).clamp(0.5, 2.5)
                weights = (raw_w / raw_w.mean().clamp(min=1e-6)).unsqueeze(-1)

            bc_weighted_loss = (weights * error).mean()

            # L2 weight anchor toward c23.pt to prevent catastrophic forgetting on sparse traffic
            l2_reg = torch.tensor(0.0, device=device)
            for name, param in ac.actor.named_parameters():
                l2_reg = l2_reg + F.mse_loss(param, orig_actor_params[name])

            total_loss = bc_weighted_loss + args.l2_anchor * l2_reg

            actor_opt.zero_grad(set_to_none=True)
            total_loss.backward()
            a_gnorm = float(torch.nn.utils.clip_grad_norm_(ac.actor.parameters(), 10.0))
            actor_opt.step()

            if upd % 50 == 0 or upd == args.actor_updates:
                row = {
                    "phase": "actor_finetune",
                    "update": upd,
                    "actor_loss": float(total_loss.detach()),
                    "bc_mse": float(error.mean().detach()),
                    "steering_mse": float(error[..., 0].mean().detach()),
                    "throttle_mse": float(error[..., 1].mean().detach()),
                    "l2_anchor_mse": float(l2_reg.detach()),
                    "critic_weight_mean": float(raw_w.mean().detach()),
                    "actor_grad_norm": a_gnorm,
                }
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)

    ac.eval()
    out_payload = copy.deepcopy(ckpt)
    out_payload["actor_critic"] = ac.state_dict()
    out_payload["actor_critic_cfg"] = ac_cfg
    out_payload["finetune_curriculum"] = {
        "base_checkpoint": args.base_checkpoint,
        "curriculum_buffer": args.curriculum_buffer,
        "critic_updates": args.critic_updates,
        "actor_updates": args.actor_updates,
        "lr": args.lr,
        "l2_anchor": args.l2_anchor,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    save_checkpoint(Path(args.out_checkpoint), out_payload)
    print(f"[FineTune] Saved fine-tuned checkpoint -> {args.out_checkpoint} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
