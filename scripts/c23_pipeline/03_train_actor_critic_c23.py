#!/usr/bin/env python
"""Stage 03 of the Main c23 Pipeline: Offline Critic Warm-up & Critic-Guided Actor + 23D Control Bridge.

End-to-End Training Recipe for the Proposed c23 System:
  1. Loads the pretrained 23D World Model (Encoder + DreamerV3 RSSM + Heads) and freezes 100% of its weights.
  2. Attaches the Z-score normalized 23D Control State Bridge (c_tilde_t in R^23, with C4 radar clamping [-2.5, 2.5])
     directly to [h_t (512) || z_t (1024)] -> 1559-D input for both Actor and Critic.
  3. Phase 3A (Critic Warm-up): Fits V_psi(h_t, z_t, c_tilde_t) to discounted symlog returns symlog(G_t)
     on terminal-balanced replay chunks so Critic cleanly separates safe driving from crash/out-of-road states.
  4. Phase 3B (Critic-Guided Actor): Trains Actor pi_phi(a_t | h_t, z_t, c_tilde_t) on pure-expert trajectories
     weighted by normalized Critic advantage w_t = exp((symlog(G_t) - V_psi(s_t)) / beta).
  5. Exports a self-contained checkpoint (containing frozen WM + Actor-Critic + normalization stats) ready for
     04_evaluate_c23.py, 05_demo_3d_metadrive.py, and Gradio Demo UI.

Example
-------
python scripts/c23_pipeline/03_train_actor_critic_c23.py \
    --config configs/c23_offline_ac.yaml \
    --wm-checkpoint checkpoints/wm_23d/world_model/latest.pt \
    --expert-buffer data/replay_buffer/expert_23d.npz \
    --out-checkpoint checkpoints/critic_warmup/c23_reproduced.pt \
    --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "models").is_dir() and (p / "envs").is_dir())
for _p in (str(_ROOT), str(_ROOT / "metadrive")):
    if _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "metadrive"))

import numpy as np
import torch
import torch.nn.functional as F

from models.actor_critic import ActorCritic
from models.world_model import build_world_model, load_world_model_state, validate_world_model_metadata
from training.batches import replay_batch_to_torch
from training.imitation import _compute_chunk_discounted_symlog_returns, train_imitation_step
from training.posterior import posterior_start_states
from utils.checkpoint import load_checkpoint
from utils.config import load_config
from utils.demonstrations import file_sha256, require_expert_manifest
from utils.online_state import require_current_contract
from utils.replay_buffer import ReplayBuffer
from utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 03: Offline Critic Warm-up & Critic-Guided Actor (c23)")
    p.add_argument("--config", type=str, default="configs/c23_offline_ac.yaml")
    p.add_argument("--wm-checkpoint", type=str, default=None, help="Override paths.wm_checkpoint")
    p.add_argument("--expert-buffer", type=str, default=None, help="Override paths.expert_buffer")
    p.add_argument("--out-checkpoint", type=str, default=None, help="Override paths.out_checkpoint")
    p.add_argument("--log-dir", type=str, default=None, help="Override paths.log_dir")
    p.add_argument("--critic-updates", type=int, default=None, help="Phase 3A Critic warm-up updates (default: 1000)")
    p.add_argument("--actor-updates", type=int, default=None, help="Phase 3B Critic-guided Actor updates (default: 2000)")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--burn-in", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--critic-temp", type=float, default=None)
    p.add_argument("--device", choices=["cpu", "cuda"], default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output checkpoint")
    return p.parse_args()


def actor_posterior_is_deterministic(mode: str, update: int) -> bool:
    """Use 1-based updates. Phase 3A always uses deterministic posteriors."""
    if mode == "alternating":
        return update % 2 == 1
    if mode in ("deterministic", "stochastic"):
        return mode == "deterministic"
    raise ValueError("posterior_mode must be alternating, deterministic or stochastic")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths_cfg = cfg.get("paths", {})
    s3_cfg = cfg.get("stage3_training", {})
    term_ratio = float(cfg.get("buffer", {}).get("term_ratio", 0.25))
    if not 0 <= term_ratio <= 1:
        raise ValueError("buffer.term_ratio must be in [0, 1]")
    posterior_mode = s3_cfg.get("posterior_mode", "alternating")
    actor_posterior_is_deterministic(posterior_mode, 1)
    critic_guided = s3_cfg.get("critic_guided", True)
    if not isinstance(critic_guided, bool):
        raise ValueError("stage3_training.critic_guided must be a boolean")
    actor_phase = "critic_guided_actor" if critic_guided else "bc_actor"

    wm_ckpt_path = Path(args.wm_checkpoint or paths_cfg.get("wm_checkpoint", "checkpoints/wm_23d/world_model/latest.pt"))
    buffer_path = Path(args.expert_buffer or paths_cfg.get("expert_buffer", "data/replay_buffer/expert_23d.npz"))
    out_ckpt_path = Path(args.out_checkpoint or paths_cfg.get("out_checkpoint", "checkpoints/critic_warmup/c23_retrained.pt"))
    log_dir = Path(args.log_dir or paths_cfg.get("log_dir", "logs/c23_offline_ac"))

    if out_ckpt_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output checkpoint already exists: {out_ckpt_path}. "
            "Choose a new --out-checkpoint to protect baseline artifacts, or pass --overwrite."
        )

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 0))
    set_seed(seed)

    req_device = args.device or cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if req_device == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA unavailable -> falling back to CPU")
        req_device = "cpu"
    device = torch.device(req_device)

    provenance = require_expert_manifest(str(buffer_path))
    wm_ckpt = load_checkpoint(wm_ckpt_path, map_location="cpu")
    require_current_contract(wm_ckpt)

    replay = ReplayBuffer.load(str(buffer_path))
    replay.sequence_length = int(cfg.get("buffer", {}).get("sequence_length", 32))
    if int(replay.state_dim) != 23:
        raise ValueError(f"c23 pipeline requires 23-D observation buffer, got state_dim={replay.state_dim}")
    if not np.isfinite(replay.actions).all() or (np.abs(replay.actions) > 1.0).any():
        raise ValueError("Expert replay must contain bounded actions in [-1, 1]")

    validate_world_model_metadata(
        wm_ckpt,
        image_shape=replay.image_shape,
        state_dim=replay.state_dim,
        action_dim=replay.action_dim,
    )

    # 1. Build & Freeze 23D World Model
    wm = build_world_model(
        wm_ckpt["wm_cfg"],
        replay.image_shape,
        replay.state_dim,
        replay.action_dim,
        device,
        include_decoder=False,
    )
    load_world_model_state(wm, wm_ckpt)
    for mod in wm.values():
        mod.eval().requires_grad_(False)

    # 2. Compute Z-score normalization stats for the 23D Control State Bridge (c23)
    vectors = np.asarray(replay.states[: len(replay)], dtype=np.float32)
    ac_cfg = dict(cfg.get("actor_critic", {}))
    ac_cfg.update(
        control_state_dim=23,
        critic_control_state_dim=23,
        control_state_source="observed",
        control_state_mean=vectors.mean(axis=0).tolist(),
        control_state_std=np.maximum(vectors.std(axis=0, ddof=1), 1e-4).tolist(),
    )
    ac = ActorCritic(ac_cfg, wm["rssm"].deter_dim, wm["rssm"].stoch_size, replay.action_dim).to(device)

    critic_updates = int(args.critic_updates if args.critic_updates is not None else s3_cfg.get("critic_warmup_updates", 1000))
    actor_updates = int(args.actor_updates if args.actor_updates is not None else s3_cfg.get("actor_updates", 2000))
    batch_size = int(args.batch_size if args.batch_size is not None else s3_cfg.get("batch_size", 8))
    burn_in = int(args.burn_in if args.burn_in is not None else s3_cfg.get("burn_in", 5))
    critic_lr = float(args.lr if args.lr is not None else s3_cfg.get("critic_lr", 3e-4))
    actor_lr = float(args.lr if args.lr is not None else s3_cfg.get("actor_lr", 3e-4))
    critic_temp = float(args.critic_temp if args.critic_temp is not None else s3_cfg.get("critic_temp", 2.0))
    gamma = float(ac_cfg.get("gamma", 0.997))
    grad_clip = float(ac_cfg.get("grad_clip", 10.0))

    if not 0 <= burn_in < replay.sequence_length:
        raise ValueError("burn_in must be in [0, sequence_length)")
    resolved = {
        "seed": seed, "device": str(device), "batch_size": batch_size,
        "sequence_length": replay.sequence_length, "term_ratio": term_ratio,
        "burn_in": burn_in, "grad_clip": grad_clip, "gamma": gamma,
        "critic_warmup_updates": critic_updates, "critic_lr": critic_lr,
        "actor_updates": actor_updates, "actor_lr": actor_lr,
        "posterior_mode": posterior_mode, "critic_guided": critic_guided,
        "critic_temp": critic_temp, "wm_sha256": file_sha256(wm_ckpt_path),
        "replay_sha256": provenance["replay_sha256"],
        "script_sha256": file_sha256(__file__),
    }
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "run_config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    metrics_path = log_dir / "metrics.jsonl"
    t0 = time.time()

    with metrics_path.open("w", encoding="utf-8") as log_file:
        # ======================================================================
        # PHASE 3A: Critic Value Warm-up on Discounted Symlog Returns
        # ======================================================================
        print(f"[Phase 3A] Critic Warm-up ({critic_updates} updates, lr={critic_lr})...", flush=True)
        critic_opt = torch.optim.Adam(ac.critic.parameters(), lr=critic_lr)
        ac.critic.train()
        ac.actor.eval()

        for step in range(1, critic_updates + 1):
            batch = replay_batch_to_torch(replay.sample(batch_size, term_ratio=term_ratio), device)
            states = posterior_start_states(batch, wm, deterministic=True, include_control=True)
            with torch.no_grad():
                slow_v = ac.slow_value(states).reshape(batch_size, replay.sequence_length)
                target_sym = _compute_chunk_discounted_symlog_returns(
                    batch["reward"],
                    batch.get("terminal", batch.get("done")),
                    slow_v,
                    gamma=gamma,
                )
            pred_sym = ac.value(states).reshape(batch_size, replay.sequence_length)
            c_loss = F.mse_loss(pred_sym[:, burn_in:], target_sym[:, burn_in:])

            critic_opt.zero_grad(set_to_none=True)
            c_loss.backward()
            c_gn = float(torch.nn.utils.clip_grad_norm_(ac.critic.parameters(), grad_clip))
            critic_opt.step()
            ac.update_slow_critic()

            row = {"phase": "critic_warmup", "update": step, "critic_loss": float(c_loss.detach()), "critic_grad_norm": c_gn}
            log_file.write(json.dumps(row) + "\n")
            if step % 200 == 0 or step == critic_updates:
                print(f"  [Critic {step:4d}/{critic_updates}] mse_loss={row['critic_loss']:.4f}", flush=True)

        ac.slow_critic.load_state_dict(ac.critic.state_dict())
        ac.critic.eval()

        # ======================================================================
        # PHASE 3B: Critic-Guided Actor Training with 23D Control Bridge (c23)
        # ======================================================================
        print(f"[Phase 3B] {actor_phase} ({actor_updates} updates, lr={actor_lr}, temp={critic_temp})...", flush=True)
        actor_opt = torch.optim.Adam(ac.actor.parameters(), lr=actor_lr)
        ac.actor.train()

        for step in range(1, actor_updates + 1):
            batch = replay_batch_to_torch(replay.sample(batch_size, term_ratio=term_ratio), device)
            det_post = actor_posterior_is_deterministic(posterior_mode, step)
            m = train_imitation_step(
                batch,
                wm,
                ac,
                actor_opt,
                deterministic_posterior=det_post,
                burn_in=burn_in,
                grad_clip=grad_clip,
                critic_guided=critic_guided,
                critic_temp=critic_temp,
                gamma=gamma,
            )
            row = {"phase": actor_phase, "update": step, "deterministic_posterior": det_post, **m}
            log_file.write(json.dumps(row) + "\n")
            if step % 200 == 0 or step == actor_updates:
                print(
                    f"  [Actor  {step:4d}/{actor_updates}] actor_loss={m['actor_loss']:.4f} "
                    f"bc_mse={m['bc_mse']:.4f} steer_mse={m['steering_mse']:.4f} throt_mse={m['throttle_mse']:.4f}",
                    flush=True,
                )

    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "models": wm_ckpt["models"],
        "wm_cfg": wm_ckpt["wm_cfg"],
        "env_cfg": wm_ckpt.get("env_cfg", provenance.get("env_cfg", {})),
        "image_shape": tuple(replay.image_shape),
        "state_dim": 23,
        "action_dim": int(replay.action_dim),
        "transition_contract": 2,
        "checkpoint_kind": actor_phase + "_c23",
        "bc_updates": actor_updates,
        "control_input": "observed",
        "actor_critic": ac.state_dict(),
        "actor_critic_cfg": ac_cfg,
        "bc_optimizer": actor_opt.state_dict(),
        "imitation": {
            "method": "critic_guided_offline_actor_c23" if critic_guided else "offline_bc_c23",
            "run_config": resolved,
            "expert_manifest": provenance,
            "wm_sha256": resolved["wm_sha256"],
            "critic_warmup_updates": critic_updates,
            "actor_updates": actor_updates,
            "burn_in": burn_in,
            "critic_temp": critic_temp,
            "train_seconds": time.time() - t0,
        },
    }
    torch.save(payload, out_ckpt_path)
    print(f"\n[Done] Saved self-contained c23 checkpoint to: {out_ckpt_path}")


if __name__ == "__main__":
    main()
