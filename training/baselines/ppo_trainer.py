"""On-Policy PPO Trainer (CleanRL-style) for MetaDriveImageEnv."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import time

import numpy as np
import torch
import torch.nn as nn

from envs.metadrive_wrapper import MetaDriveImageEnv, make_env
from evaluation.evaluate import evaluate_policy
from evaluation.safety_shield import AdaptiveTrafficAvoidanceShield
from models.baselines.ppo_agent import PPOAgent, PPOPolicyAdapter
from utils.logger import Logger


class PPORolloutBuffer:
    """Stores one on-policy rollout horizon with uint8 CPU images to save GPU VRAM."""

    def __init__(
        self,
        rollout_steps: int,
        image_shape: tuple[int, int, int],
        state_dim: int,
        action_dim: int,
    ) -> None:
        self.rollout_steps = int(rollout_steps)
        self.images = np.zeros((self.rollout_steps, *image_shape), dtype=np.uint8)
        self.states = np.zeros((self.rollout_steps, state_dim), dtype=np.float32)
        self.raw_actions = np.zeros((self.rollout_steps, action_dim), dtype=np.float32)
        self.log_probs = np.zeros((self.rollout_steps,), dtype=np.float32)
        self.rewards = np.zeros((self.rollout_steps,), dtype=np.float32)
        self.dones = np.zeros((self.rollout_steps,), dtype=np.bool_)
        self.values = np.zeros((self.rollout_steps,), dtype=np.float32)
        self.terminal_values = np.zeros((self.rollout_steps,), dtype=np.float32)
        self.advantages = np.zeros((self.rollout_steps,), dtype=np.float32)
        self.returns = np.zeros((self.rollout_steps,), dtype=np.float32)
        self.ptr = 0

    def reset(self) -> None:
        self.ptr = 0

    def add(
        self,
        image: np.ndarray,
        state: np.ndarray,
        raw_action: np.ndarray,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
        terminal_value: float = 0.0,
    ) -> None:
        idx = self.ptr
        if idx >= self.rollout_steps:
            raise IndexError("PPORolloutBuffer is full")
        self.images[idx] = image
        self.states[idx] = state
        self.raw_actions[idx] = raw_action
        self.log_probs[idx] = log_prob
        self.rewards[idx] = reward
        self.dones[idx] = done
        self.values[idx] = value
        self.terminal_values[idx] = terminal_value
        self.ptr += 1

    def compute_gae(self, last_value: float, gamma: float, gae_lambda: float) -> None:
        """Exact GAE handling both true termination (0) and timeout truncation (V(s_T))."""
        gae = 0.0
        n = self.ptr
        for t in reversed(range(n)):
            if self.dones[t]:
                next_val = float(self.terminal_values[t])
                next_non_terminal = 0.0
            else:
                next_val = float(last_value) if t == n - 1 else float(self.values[t + 1])
                next_non_terminal = 1.0
            delta = float(self.rewards[t]) + gamma * next_val - float(self.values[t])
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            self.advantages[t] = gae
        self.returns[:n] = self.advantages[:n] + self.values[:n]


class PPOTrainer:
    """Manages rollout collection, PPO clipped updates, hold-out evaluation, and checkpoints."""

    def __init__(
        self,
        agent: PPOAgent,
        train_env_cfg: dict[str, Any],
        eval_env_cfg: dict[str, Any],
        ppo_cfg: dict[str, Any],
        eval_cfg: dict[str, Any],
        paths_cfg: dict[str, Any],
        logger: Logger,
        device: torch.device,
        full_cfg_snapshot: dict[str, Any] | None = None,
    ) -> None:
        self.agent = agent.to(device)
        self.train_env_cfg = dict(train_env_cfg)
        self.eval_env_cfg = dict(eval_env_cfg)
        self.ppo_cfg = dict(ppo_cfg)
        self.eval_cfg = dict(eval_cfg)
        self.paths_cfg = dict(paths_cfg)
        self.logger = logger
        self.device = device
        self.full_cfg_snapshot = full_cfg_snapshot or {}

        self.rollout_steps = int(self.ppo_cfg.get("rollout_steps", 2048))
        self.ppo_epochs = int(self.ppo_cfg.get("ppo_epochs", 10))
        self.minibatch_size = int(self.ppo_cfg.get("minibatch_size", 256))
        self.gamma = float(self.ppo_cfg.get("gamma", 0.99))
        self.gae_lambda = float(self.ppo_cfg.get("gae_lambda", 0.95))
        self.clip_coef = float(self.ppo_cfg.get("clip_coef", 0.2))
        self.clip_vloss = bool(self.ppo_cfg.get("clip_vloss", True))
        self.ent_coef = float(self.ppo_cfg.get("ent_coef", 0.01))
        self.vf_coef = float(self.ppo_cfg.get("vf_coef", 0.5))
        self.max_grad_norm = float(self.ppo_cfg.get("max_grad_norm", 0.5))
        self.initial_lr = float(self.ppo_cfg.get("lr", 3e-4))
        self.min_lr = float(self.ppo_cfg.get("min_lr", 3e-5))
        self.anneal_lr = bool(self.ppo_cfg.get("anneal_lr", True))
        self.target_kl = self.ppo_cfg.get("target_kl", 0.03)

        self.optimizer = torch.optim.Adam(self.agent.parameters(), lr=self.initial_lr, eps=1e-5)

        self.buffer = PPORolloutBuffer(
            rollout_steps=self.rollout_steps,
            image_shape=self.agent.image_shape,
            state_dim=self.agent.state_dim,
            action_dim=self.agent.action_dim,
        )

        self.train_env: MetaDriveImageEnv | None = make_env(self.train_env_cfg)
        self._obs: dict[str, np.ndarray] | None = None
        self._ep_return = 0.0
        self._ep_length = 0
        self._ep_crashed = False
        self._ep_out_of_road = False

        self.env_steps = 0
        self.update_idx = 0
        self.total_episodes = 0
        self.best_score: tuple[float, float] = (-1.0, -1.0)  # (success_rate, mean_route_completion)

    def _obs_to_tensors(self, obs: dict[str, np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        img_np = np.asarray(obs["image"], dtype=np.uint8)
        state_np = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
        img_t = torch.as_tensor(img_np, device=self.device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
        state_t = torch.as_tensor(state_np, device=self.device, dtype=torch.float32).unsqueeze(0)
        return img_t, state_t

    def collect_rollout(self, num_steps: int | None = None) -> dict[str, float]:
        steps = int(num_steps or self.rollout_steps)
        assert self.train_env is not None
        self.agent.eval()
        self.buffer.reset()

        if self._obs is None:
            self._obs, _ = self.train_env.reset()
            self._ep_return = 0.0
            self._ep_length = 0
            self._ep_crashed = False
            self._ep_out_of_road = False

        ep_returns: list[float] = []
        ep_lengths: list[int] = []
        ep_routes: list[float] = []
        ep_successes = 0
        ep_crashes = 0
        ep_outs = 0
        t0 = time.monotonic()

        for _ in range(steps):
            assert self._obs is not None
            img_t, state_t = self._obs_to_tensors(self._obs)
            with torch.no_grad():
                exec_act_t, raw_act_t, logp_t, _, val_t = self.agent.get_action_and_value(
                    img_t, state_t, deterministic=False
                )
            exec_act = exec_act_t.squeeze(0).cpu().numpy().astype(np.float32)
            raw_act = raw_act_t.squeeze(0).cpu().numpy().astype(np.float32)
            logp = float(logp_t.item())
            val = float(val_t.item())

            next_obs, reward, terminated, truncated, info = self.train_env.step(exec_act)
            done = bool(terminated or truncated)

            self._ep_return += float(reward)
            self._ep_length += 1
            self._ep_crashed = self._ep_crashed or bool(
                info.get("crash", False)
                or info.get("crash_vehicle", False)
                or info.get("crash_object", False)
            )
            self._ep_out_of_road = self._ep_out_of_road or bool(info.get("out_of_road", False))

            terminal_val = 0.0
            if truncated and not terminated:
                next_img_t, next_state_t = self._obs_to_tensors(next_obs)
                with torch.no_grad():
                    terminal_val = float(self.agent.get_value(next_img_t, next_state_t).item())

            self.buffer.add(
                image=self._obs["image"],
                state=self._obs["state"],
                raw_action=raw_act,
                log_prob=logp,
                reward=float(reward),
                done=done,
                value=val,
                terminal_value=terminal_val,
            )
            self.env_steps += 1

            if done:
                self.total_episodes += 1
                ep_returns.append(self._ep_return)
                ep_lengths.append(self._ep_length)
                ep_routes.append(float(info.get("route_completion", 0.0) or 0.0))
                if bool(info.get("arrive_dest", False)):
                    ep_successes += 1
                if self._ep_crashed:
                    ep_crashes += 1
                if self._ep_out_of_road:
                    ep_outs += 1

                self._obs, _ = self.train_env.reset()
                self._ep_return = 0.0
                self._ep_length = 0
                self._ep_crashed = False
                self._ep_out_of_road = False
            else:
                self._obs = next_obs

        assert self._obs is not None
        last_img_t, last_state_t = self._obs_to_tensors(self._obs)
        with torch.no_grad():
            last_val = float(self.agent.get_value(last_img_t, last_state_t).item())
        self.buffer.compute_gae(last_val, gamma=self.gamma, gae_lambda=self.gae_lambda)

        elapsed = max(time.monotonic() - t0, 1e-6)
        n_eps = len(ep_returns)
        metrics: dict[str, float] = {
            "collect/fps": round(steps / elapsed, 1),
            "collect/episodes": float(n_eps),
        }
        if n_eps > 0:
            metrics["collect/mean_return"] = round(float(np.mean(ep_returns)), 3)
            metrics["collect/mean_length"] = round(float(np.mean(ep_lengths)), 1)
            metrics["collect/mean_route"] = round(float(np.mean(ep_routes)), 4)
            metrics["collect/success_rate"] = round(ep_successes / n_eps, 4)
            metrics["collect/crash_rate"] = round(ep_crashes / n_eps, 4)
            metrics["collect/out_of_road_rate"] = round(ep_outs / n_eps, 4)
        return metrics

    def update(self, progress_fraction: float) -> dict[str, float]:
        """Run PPO clipped surrogate optimization on the collected rollout."""
        self.agent.train()
        if self.anneal_lr:
            lr_now = self.initial_lr + (self.min_lr - self.initial_lr) * float(np.clip(progress_fraction, 0.0, 1.0))
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr_now
        else:
            lr_now = self.initial_lr

        n = self.buffer.ptr
        b_states = torch.as_tensor(self.buffer.states[:n], device=self.device, dtype=torch.float32)
        b_raw_actions = torch.as_tensor(self.buffer.raw_actions[:n], device=self.device, dtype=torch.float32)
        b_logprobs = torch.as_tensor(self.buffer.log_probs[:n], device=self.device, dtype=torch.float32)
        b_advantages = torch.as_tensor(self.buffer.advantages[:n], device=self.device, dtype=torch.float32)
        b_returns = torch.as_tensor(self.buffer.returns[:n], device=self.device, dtype=torch.float32)
        b_values = torch.as_tensor(self.buffer.values[:n], device=self.device, dtype=torch.float32)

        clipfracs: list[float] = []
        pg_losses: list[float] = []
        v_losses: list[float] = []
        ent_losses: list[float] = []
        approx_kls: list[float] = []
        grad_norms: list[float] = []

        mb_size = min(self.minibatch_size, n)
        early_stop = False

        for _epoch in range(self.ppo_epochs):
            inds = np.random.permutation(n)
            for start in range(0, n, mb_size):
                end = start + mb_size
                mb_inds = inds[start:end]
                if len(mb_inds) < 2:
                    continue

                mb_imgs_np = self.buffer.images[mb_inds]
                mb_imgs = (
                    torch.as_tensor(mb_imgs_np, device=self.device, dtype=torch.float32)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                    / 255.0
                )
                mb_states = b_states[mb_inds]
                mb_actions = b_raw_actions[mb_inds]
                mb_old_logp = b_logprobs[mb_inds]
                mb_adv = b_advantages[mb_inds]
                mb_ret = b_returns[mb_inds]
                mb_old_val = b_values[mb_inds]

                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                _, _, new_logp, entropy, new_val = self.agent.get_action_and_value(
                    mb_imgs, mb_states, raw_action=mb_actions
                )
                logratio = new_logp - mb_old_logp
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                    clipfracs.append(float(((ratio - 1.0).abs() > self.clip_coef).float().mean().item()))
                    approx_kls.append(approx_kl)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                if self.clip_vloss:
                    v_loss_unclipped = (new_val - mb_ret).pow(2)
                    v_clipped = mb_old_val + torch.clamp(new_val - mb_old_val, -self.clip_coef, self.clip_coef)
                    v_loss_clipped = (v_clipped - mb_ret).pow(2)
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * (new_val - mb_ret).pow(2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - self.ent_coef * entropy_loss + self.vf_coef * v_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = float(nn.utils.clip_grad_norm_(self.agent.parameters(), self.max_grad_norm).item())
                self.optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                ent_losses.append(float(entropy_loss.item()))
                grad_norms.append(grad_norm)

            if self.target_kl is not None and approx_kls and np.mean(approx_kls[-max(1, n // mb_size):]) > 1.5 * float(self.target_kl):
                early_stop = True
                break

        # Update running state statistics AFTER PPO epochs so importance ratios stay exact
        if self.agent.normalize_state:
            self.agent.state_norm.update(b_states)

        y_pred = self.buffer.values[:n]
        y_true = self.buffer.returns[:n]
        var_y = float(np.var(y_true))
        explained_var = float(1.0 - np.var(y_true - y_pred) / (var_y + 1e-8)) if var_y > 1e-8 else 0.0

        self.update_idx += 1
        std_now = torch.exp(self.agent.actor_logstd.detach().clamp(-2.5, 0.5)).mean().item()
        return {
            "ppo/lr": round(lr_now, 6),
            "ppo/policy_loss": round(float(np.mean(pg_losses)), 5),
            "ppo/value_loss": round(float(np.mean(v_losses)), 4),
            "ppo/entropy": round(float(np.mean(ent_losses)), 4),
            "ppo/approx_kl": round(float(np.mean(approx_kls)), 5),
            "ppo/clipfrac": round(float(np.mean(clipfracs)), 4),
            "ppo/explained_var": round(explained_var, 4),
            "ppo/grad_norm": round(float(np.mean(grad_norms)), 4),
            "ppo/action_std": round(float(std_now), 4),
            "ppo/early_stop": 1.0 if early_stop else 0.0,
        }

    def evaluate_holdout(
        self,
        *,
        use_shield: bool = False,
        output_path: str | Path | None = None,
        reopen_train_env: bool = True,
    ) -> dict[str, float]:
        """Close training env, evaluate on unseen hold-out seeds (10000..10019), and reopen training env."""
        if self.train_env is not None:
            self.train_env.close()
            self.train_env = None

        num_episodes = int(self.eval_cfg.get("num_episodes", 20))
        start_seed = int(self.eval_cfg.get("start_seed", 10000))
        eval_horizon = int(self.eval_cfg.get("horizon", 1400))

        cfg = dict(
            self.eval_env_cfg,
            start_seed=start_seed,
            num_scenarios=num_episodes,
            horizon=eval_horizon,
            use_render=False,
        )
        eval_env = make_env(cfg)
        try:
            policy = PPOPolicyAdapter(self.agent, device=self.device, deterministic=True)
            shield = AdaptiveTrafficAvoidanceShield() if use_shield else None
            metrics = evaluate_policy(
                eval_env,
                policy,
                num_episodes=num_episodes,
                start_seed=start_seed,
                output_path=output_path,
                shield=shield,
            )
        finally:
            eval_env.close()

        if reopen_train_env:
            self.train_env = make_env(self.train_env_cfg)
            self._obs = None
            self._ep_return = 0.0
            self._ep_length = 0
            self._ep_crashed = False
            self._ep_out_of_road = False
        return metrics

    def save_checkpoint(self, filename: str) -> Path:
        ckpt_dir = Path(self.paths_cfg.get("checkpoint_dir", "checkpoints/ppo_baseline"))
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / filename
        payload = {
            "algorithm": "ppo_multimodal_c23",
            "env_steps": self.env_steps,
            "update_idx": self.update_idx,
            "total_episodes": self.total_episodes,
            "best_score": list(self.best_score),
            "state_dim": self.agent.state_dim,
            "image_shape": list(self.agent.image_shape),
            "action_dim": self.agent.action_dim,
            "agent": self.agent.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "ppo_cfg": self.ppo_cfg,
            "eval_cfg": self.eval_cfg,
            "env_cfg": self.train_env_cfg,
            "full_cfg": self.full_cfg_snapshot,
        }
        torch.save(payload, path)
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.agent.load_state_dict(ckpt["agent"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self.env_steps = int(ckpt.get("env_steps", 0))
        self.update_idx = int(ckpt.get("update_idx", 0))
        self.total_episodes = int(ckpt.get("total_episodes", 0))
        bs = ckpt.get("best_score", [-1.0, -1.0])
        self.best_score = (float(bs[0]), float(bs[1]))

    def close(self) -> None:
        if self.train_env is not None:
            self.train_env.close()
            self.train_env = None
