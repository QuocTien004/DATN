#!/usr/bin/env python
"""Train and evaluate the Model-Free Multimodal PPO Baseline on MetaDrive."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "models").is_dir() and (p / "envs").is_dir())
for _p in (str(_ROOT), str(_ROOT / "metadrive")):
    if _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "metadrive"))

import torch

from models.baselines.ppo_agent import PPOAgent
from training.baselines.ppo_trainer import PPOTrainer
from utils.config import load_config
from utils.logger import Logger
from utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Model-Free PPO Baseline (Apples-to-Apples with c23)")
    p.add_argument("--config", type=str, default="configs/baselines/ppo.yaml")
    p.add_argument("--env-config", type=str, default="configs/env_metadrive.yaml")
    p.add_argument("--wm-config", type=str, default="configs/world_model.yaml")
    p.add_argument("--device", type=str, default=None, help="cuda | cpu")
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--rollout-steps", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--eval-episodes", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--log-dir", type=str, default=None)
    p.add_argument("--ckpt-dir", type=str, default=None)
    p.add_argument("--pure-out", type=str, default=None)
    p.add_argument("--shield-out", type=str, default=None)
    p.add_argument("--resume", type=str, default=None, help="Path to PPO checkpoint to resume")
    p.add_argument("--eval-only", type=str, default=None, help="Skip training and evaluate given PPO checkpoint")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    env_cfg = load_config(args.env_config)
    wm_cfg = load_config(args.wm_config)

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 0))
    set_seed(seed)

    req_device = args.device or cfg.get("device", "cuda")
    if req_device == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA unavailable, falling back to CPU", flush=True)
        req_device = "cpu"
    device = torch.device(req_device)

    ppo_cfg = dict(cfg.get("ppo", {}))
    eval_cfg = dict(cfg.get("eval", {}))
    paths_cfg = dict(cfg.get("paths", {}))

    if args.total_steps is not None:
        ppo_cfg["total_env_steps"] = int(args.total_steps)
    if args.rollout_steps is not None:
        ppo_cfg["rollout_steps"] = int(args.rollout_steps)
    if args.eval_every is not None:
        eval_cfg["eval_every_steps"] = int(args.eval_every)
    if args.eval_episodes is not None:
        eval_cfg["num_episodes"] = int(args.eval_episodes)
    if args.log_dir is not None:
        paths_cfg["log_dir"] = args.log_dir
    if args.ckpt_dir is not None:
        paths_cfg["checkpoint_dir"] = args.ckpt_dir
    if args.pure_out is not None:
        paths_cfg["eval_pure_output"] = args.pure_out
    if args.shield_out is not None:
        paths_cfg["eval_shield_output"] = args.shield_out

    state_dim = int(env_cfg.get("state_dim", 23))
    img_h = int(env_cfg.get("image_height", 64))
    img_w = int(env_cfg.get("image_width", 64))
    image_shape = (img_h, img_w, 3)

    agent = PPOAgent(
        wm_cfg=wm_cfg,
        ppo_cfg=ppo_cfg,
        state_dim=state_dim,
        image_shape=image_shape,
        action_dim=2,
    )

    log_dir = Path(paths_cfg.get("log_dir", "logs/ppo_baseline"))
    logger = Logger(
        experiment_name=str(cfg.get("experiment_name", "ppo_baseline_c23")),
        log_dir=log_dir,
        wandb_cfg={"enabled": False},
    )

    trainer = PPOTrainer(
        agent=agent,
        train_env_cfg=env_cfg,
        eval_env_cfg=env_cfg,
        ppo_cfg=ppo_cfg,
        eval_cfg=eval_cfg,
        paths_cfg=paths_cfg,
        logger=logger,
        device=device,
        full_cfg_snapshot={"ppo": ppo_cfg, "eval": eval_cfg, "env": env_cfg, "wm": wm_cfg},
    )

    try:
        if args.eval_only:
            trainer.load_checkpoint(args.eval_only)
            pure_out = paths_cfg.get("eval_pure_output", "evaluation/results/baseline_ppo_pure.json")
            shield_out = paths_cfg.get("eval_shield_output", "evaluation/results/baseline_ppo_shield.json")
            set_seed(seed)
            m_pure = trainer.evaluate_holdout(use_shield=False, output_path=pure_out, reopen_train_env=False)
            set_seed(seed)
            m_shield = trainer.evaluate_holdout(use_shield=True, output_path=shield_out, reopen_train_env=False)
            print("[Eval Pure]", json.dumps(m_pure, indent=2), flush=True)
            print("[Eval Shield]", json.dumps(m_shield, indent=2), flush=True)
            return

        if args.resume:
            trainer.load_checkpoint(args.resume)
            print(f"[Resume] Loaded {args.resume} at env_steps={trainer.env_steps}", flush=True)

        total_steps = int(ppo_cfg["total_env_steps"])
        eval_every = int(eval_cfg.get("eval_every_steps", 20480))
        ckpt_every = int(eval_cfg.get("checkpoint_every_steps", 20480))
        next_eval_step = ((trainer.env_steps // eval_every) + 1) * eval_every
        next_ckpt_step = ((trainer.env_steps // ckpt_every) + 1) * ckpt_every

        print(
            f"[PPO] Starting training on {device} | target={total_steps} steps | "
            f"rollout={trainer.rollout_steps} | state_dim={state_dim} | image={image_shape}",
            flush=True,
        )

        # Initial zero-shot evaluation at step 0 (if starting fresh) so learning curve starts at 0
        if trainer.env_steps == 0:
            eval0_out = log_dir / "eval_step_000000.json"
            eval0 = trainer.evaluate_holdout(use_shield=False, output_path=eval0_out)
            trainer.best_score = (float(eval0["success_rate"]), float(eval0["mean_route_completion"]))
            trainer.save_checkpoint("best_ppo.pt")
            trainer.save_checkpoint("latest_ppo.pt")
            logger.log(
                {"env_steps": 0, **{f"eval/{k}": round(float(v), 4) for k, v in eval0.items()}},
                step=0,
            )

        while trainer.env_steps < total_steps:
            progress = trainer.env_steps / max(total_steps, 1)
            collect_metrics = trainer.collect_rollout()
            ppo_metrics = trainer.update(progress_fraction=progress)

            merged = {
                "env_steps": trainer.env_steps,
                "update": trainer.update_idx,
                **collect_metrics,
                **ppo_metrics,
            }

            if trainer.env_steps >= next_eval_step or trainer.env_steps >= total_steps:
                eval_file = log_dir / f"eval_step_{trainer.env_steps:06d}.json"
                eval_metrics = trainer.evaluate_holdout(use_shield=False, output_path=eval_file)
                for k, v in eval_metrics.items():
                    merged[f"eval/{k}"] = round(float(v), 4)

                score = (float(eval_metrics["success_rate"]), float(eval_metrics["mean_route_completion"]))
                if score >= trainer.best_score:
                    trainer.best_score = score
                    best_p = trainer.save_checkpoint("best_ppo.pt")
                    print(
                        f"[Best PPO] step={trainer.env_steps} success={score[0]*100:.1f}% "
                        f"route={score[1]*100:.1f}% -> {best_p}",
                        flush=True,
                    )
                next_eval_step += eval_every

            if trainer.env_steps >= next_ckpt_step or trainer.env_steps >= total_steps:
                trainer.save_checkpoint("latest_ppo.pt")
                trainer.save_checkpoint(f"ppo_step_{trainer.env_steps:06d}.pt")
                next_ckpt_step += ckpt_every

            logger.log(merged, step=trainer.env_steps)

        # Final definitive evaluation of best_ppo.pt on 20 unseen maps (Pure & + Safety Shield)
        best_ckpt = Path(paths_cfg.get("checkpoint_dir", "checkpoints/ppo_baseline")) / "best_ppo.pt"
        if best_ckpt.exists():
            trainer.load_checkpoint(best_ckpt)
            print(f"[Final Eval] Loaded best checkpoint {best_ckpt} (score={trainer.best_score})", flush=True)

        pure_out = paths_cfg.get("eval_pure_output", "evaluation/results/baseline_ppo_pure.json")
        shield_out = paths_cfg.get("eval_shield_output", "evaluation/results/baseline_ppo_shield.json")
        set_seed(seed)
        final_pure = trainer.evaluate_holdout(use_shield=False, output_path=pure_out, reopen_train_env=False)
        set_seed(seed)
        final_shield = trainer.evaluate_holdout(use_shield=True, output_path=shield_out, reopen_train_env=False)

        logger.log(
            {
                "env_steps": total_steps,
                "final_pure/success_rate": round(float(final_pure["success_rate"]), 4),
                "final_pure/mean_route_completion": round(float(final_pure["mean_route_completion"]), 4),
                "final_pure/out_of_road_rate": round(float(final_pure["out_of_road_rate"]), 4),
                "final_pure/crash_vehicle_rate": round(float(final_pure["crash_vehicle_rate"]), 4),
                "final_shield/success_rate": round(float(final_shield["success_rate"]), 4),
                "final_shield/mean_route_completion": round(float(final_shield["mean_route_completion"]), 4),
                "final_shield/out_of_road_rate": round(float(final_shield["out_of_road_rate"]), 4),
                "final_shield/crash_vehicle_rate": round(float(final_shield["crash_vehicle_rate"]), 4),
            },
            step=total_steps,
        )
        print(f"[Done] Saved {pure_out} and {shield_out}", flush=True)
    finally:
        trainer.close()
        logger.finish()


if __name__ == "__main__":
    main()
