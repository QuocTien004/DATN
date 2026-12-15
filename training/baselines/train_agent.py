from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterable, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.actor_critic import ActorCritic
from models.experimental.control_state import with_predicted_control
from models.experimental.continuous_state import with_continuous_control
from models.predictors import predict_from_state
from training.posterior import (
    LatentState,
    _validate_optimizer_scope,
    _validate_start_states,
    freeze_parameters,
    posterior_start_states,
    symexp,
)


@dataclass(frozen=True)
class ImaginedTrajectory:
    """Time-major tensors produced by a latent imagination rollout."""

    h: torch.Tensor  # (H + 1, B, deter_dim)
    z: torch.Tensor  # (H + 1, B, stoch_dim, stoch_classes)
    action: torch.Tensor  # (H, B, action_dim)
    reward: torch.Tensor  # (H, B)
    discount: torch.Tensor  # (H, B), gamma * P(continue)
    value: torch.Tensor  # (H + 1, B)
    log_prob: torch.Tensor  # (H, B)
    entropy: torch.Tensor  # (H, B)
    std: torch.Tensor  # (H, B, action_dim)
    control: torch.Tensor | None = None  # (H+1, B, D); predicted, never future observations


def imagine_rollout(
    start_states: LatentState,
    world_model: dict[str, nn.Module],
    actor_critic: ActorCritic,
    *,
    horizon: int,
    gamma: float,
    diagnostic_control: bool = False,
) -> ImaginedTrajectory:
    """Roll the frozen RSSM prior forward under stochastic Actor actions."""
    # Default production entry points retain the readiness guard. An explicit
    # diagnostic caller may exercise the learned branch without claiming that
    # a checkpoint is ready for unrestricted RL.
    use_control = bool(actor_critic.actor.control_state_dim)
    continuous_control = actor_critic.actor.control_state_source == 'continuous'
    if diagnostic_control:
        has_model = (getattr(world_model.get('rssm'), 'continuous', None) is not None
                     if continuous_control else 'control_state' in world_model)
        if not use_control or not has_model:
            raise ValueError("diagnostic_control requires a bridge and learned control_state head")
    else:
        actor_critic.require_imagination_ready()
    _validate_start_states(start_states)
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")

    rssm = world_model["rssm"]
    reward_predictor = world_model["reward"]
    continue_predictor = world_model["continue"]
    current = {"h": start_states["h"], "z": start_states["z"]}
    if getattr(rssm, 'continuous', None) is not None:
        if 'c' not in start_states:
            raise ValueError('Continuous RSSM imagination requires posterior c')
        current['c'] = start_states['c']
    if use_control:
        current = (with_continuous_control(current, rssm) if continuous_control else
                   with_predicted_control(current, world_model["control_state"]))
    all_control = [current["control"]] if use_control else []
    all_h = [current["h"]]
    all_z = [current["z"]]
    actions: list[torch.Tensor] = []
    rewards: list[torch.Tensor] = []
    discounts: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    log_probs: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    stds: list[torch.Tensor] = []

    for _time in range(horizon):
        # Bootstrap values computed using Slow Critic with return cap ~700 (ln(701) = 6.55)
        value_sym = actor_critic.slow_value(current)
        values.append(symexp(value_sym, max_val=6.55))
        policy = actor_critic.act(current, deterministic=False)
        next_state, _stats = rssm.imagine_step(current, policy.action)
        if use_control:
            next_state = (with_continuous_control(next_state, rssm) if continuous_control else
                          with_predicted_control(next_state, world_model["control_state"]))
            all_control.append(next_state["control"])
        # Single-step reward capped at ~25.0 (ln(26) = 3.26)
        reward_sym = predict_from_state(reward_predictor, next_state).squeeze(-1)
        reward = symexp(reward_sym, max_val=3.26)
        continue_logit = predict_from_state(continue_predictor, next_state).squeeze(-1)
        discount = gamma * torch.sigmoid(continue_logit)

        actions.append(policy.action)
        rewards.append(reward)
        discounts.append(discount)
        log_probs.append(policy.log_prob)
        entropies.append(policy.entropy)
        stds.append(policy.std)
        all_h.append(next_state["h"])
        all_z.append(next_state["z"])
        current = next_state

    value_sym = actor_critic.slow_value(current)
    values.append(symexp(value_sym, max_val=6.55))
    trajectory = ImaginedTrajectory(
        h=torch.stack(all_h, dim=0),
        z=torch.stack(all_z, dim=0),
        action=torch.stack(actions, dim=0),
        reward=torch.stack(rewards, dim=0),
        discount=torch.stack(discounts, dim=0),
        value=torch.stack(values, dim=0),
        log_prob=torch.stack(log_probs, dim=0),
        entropy=torch.stack(entropies, dim=0),
        std=torch.stack(stds, dim=0),
        control=torch.stack(all_control, dim=0) if all_control else None,
    )
    for name in ("action", "reward", "discount", "value", "log_prob", "entropy", "std"):
        tensor = getattr(trajectory, name)
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"Non-finite values in imagined {name}")
    if trajectory.control is not None and not torch.isfinite(trajectory.control).all():
        raise FloatingPointError("Non-finite values in imagined control")
    return trajectory


def lambda_return(
    reward: torch.Tensor,
    discount: torch.Tensor,
    value: torch.Tensor,
    bootstrap: torch.Tensor,
    lambda_: float,
) -> torch.Tensor:
    """Generalized lambda-return for time-major tensors ``(H, B)``."""
    if reward.shape != discount.shape or reward.shape != value.shape:
        raise ValueError("reward, discount, and value must have the same (H, B) shape")
    if bootstrap.shape != reward.shape[1:]:
        raise ValueError(
            f"bootstrap must have shape {tuple(reward.shape[1:])}, got {tuple(bootstrap.shape)}"
        )
    if not 0.0 <= lambda_ <= 1.0:
        raise ValueError("lambda_ must be in [0, 1]")

    next_return = bootstrap
    returns: list[torch.Tensor] = []
    for time in range(reward.shape[0] - 1, -1, -1):
        next_return = reward[time] + discount[time] * (
            (1.0 - lambda_) * value[time] + lambda_ * next_return
        )
        returns.append(next_return)
    returns.reverse()
    return torch.stack(returns, dim=0)


def _continuation_weights(discount: torch.Tensor) -> torch.Tensor:
    """Weight step t by survival probability before reaching that step."""
    first = torch.ones_like(discount[:1])
    return torch.cat([first, torch.cumprod(discount[:-1], dim=0)], dim=0)


def train_actor_critic_step(
    start_states: LatentState,
    world_model: dict[str, nn.Module],
    actor_critic: ActorCritic,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    cfg: dict[str, Any],
    *,
    diagnostic_control: bool = False,
    demo_states: LatentState | None = None,
) -> dict[str, float]:
    """Run one differentiable imagination update for Actor and Critic."""
    if diagnostic_control:
        if (actor_critic.actor.control_state_source != 'continuous'
                or actor_critic.critic.control_state_dim != actor_critic.actor.control_state_dim
                or not actor_critic.critic.control_state_dim):
            raise ValueError('Diagnostic control RL requires continuous Actor and matching model-state Critic')
    else:
        actor_critic.require_imagination_ready()
    ac_cfg = cfg.get("actor_critic", cfg)
    horizon = int(ac_cfg.get("imagination_horizon", 15))
    gamma = float(ac_cfg.get("gamma", 0.997))
    lambda_ = float(ac_cfg.get("lambda", 0.95))
    entropy_scale = float(ac_cfg.get("entropy_scale", 1e-4))
    grad_clip = float(ac_cfg.get("grad_clip", 100.0))
    _validate_optimizer_scope(actor_optimizer, actor_critic.actor, name="actor_optimizer")
    _validate_optimizer_scope(
        critic_optimizer, actor_critic.critic, name="critic_optimizer"
    )

    frozen_world_modules = list(world_model.values())
    with freeze_parameters(frozen_world_modules):
        # Critic acts as a differentiable scoring function for latent states, but
        # its weights must not receive the Actor update.
        with freeze_parameters([actor_critic.critic]):
            trajectory = imagine_rollout(
                start_states,
                world_model,
                actor_critic,
                horizon=horizon,
                gamma=gamma,
                diagnostic_control=diagnostic_control,
            )
            returns = lambda_return(
                trajectory.reward,
                trajectory.discount,
                trajectory.value[1:],
                trajectory.value[-1],
                lambda_,
            )
            weights = _continuation_weights(trajectory.discount).detach()
            weight_sum = weights.sum().clamp_min(1.0)

            ret_detach = returns.detach()
            valid_mask = weights > 0.01
            valid_returns = ret_detach[valid_mask]

            if valid_returns.numel() > 0:
                batch_p95 = torch.quantile(valid_returns, 0.95)
                batch_p05 = torch.quantile(valid_returns, 0.05)
            else:
                batch_p95 = torch.tensor(0.0, device=returns.device)
                batch_p05 = torch.tensor(0.0, device=returns.device)

            if not actor_critic.ema_initialized.item() and valid_returns.numel() > 0:
                actor_critic.ret_p95.copy_(batch_p95.detach())
                actor_critic.ret_p05.copy_(batch_p05.detach())
                actor_critic.ema_initialized.fill_(1)
            elif actor_critic.ema_initialized.item():
                actor_critic.ret_p95.mul_(0.99).add_(batch_p95.detach() * 0.01)
                actor_critic.ret_p05.mul_(0.99).add_(batch_p05.detach() * 0.01)

            scale = (actor_critic.ret_p95 - actor_critic.ret_p05).clamp_min(1.0)
            # Advantage = returns - baseline (detached value), centering gradients to prevent saturation
            baseline = trajectory.value[:-1].detach()
            advantages = returns - baseline
            norm_advantages = advantages / scale

            actor_objective = (weights * norm_advantages).sum() / weight_sum
            entropy = (weights * trajectory.entropy).sum() / weight_sum
            actor_loss = -actor_objective - entropy_scale * entropy

            bc_loss = None
            bc_scale = float(ac_cfg.get("bc_scale", 0.0))
            if bc_scale > 0.0 and demo_states is not None and "action" in demo_states:
                demo_policy = actor_critic.act(demo_states, deterministic=True)
                bc_loss = F.mse_loss(demo_policy.action, demo_states["action"])
                actor_loss = actor_loss + bc_scale * bc_loss

            actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                actor_critic.actor.parameters(), grad_clip, error_if_nonfinite=True
            )
            actor_optimizer.step()

        # Detaching both states and targets confines this backward pass to Critic.
        horizon_size, batch_size = trajectory.reward.shape
        critic_kwargs = {}
        if actor_critic.critic.control_state_dim:
            if trajectory.control is None:
                raise ValueError('Control Critic requires model-generated trajectory control')
            critic_kwargs['control_state'] = trajectory.control[:-1].detach().reshape(horizon_size * batch_size, -1)
        critic_value = actor_critic.critic(
            trajectory.h[:-1].detach().reshape(horizon_size * batch_size, -1),
            trajectory.z[:-1].detach().reshape(
                horizon_size * batch_size,
                *trajectory.z.shape[2:],
            ),
            **critic_kwargs,
        ).reshape(horizon_size, batch_size)
        critic_target = returns.detach()
        sym_target = torch.clamp(
            torch.sign(critic_target) * torch.log1p(torch.abs(critic_target)),
            -6.55,
            6.55,
        )
        critic_weights = weights.detach()
        critic_loss = (
            critic_weights * F.mse_loss(critic_value, sym_target, reduction="none")
        ).sum() / critic_weights.sum().clamp_min(1.0)

        critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_grad_norm = torch.nn.utils.clip_grad_norm_(
            actor_critic.critic.parameters(), grad_clip, error_if_nonfinite=True
        )
        critic_optimizer.step()
        actor_critic.update_slow_critic(tau=0.02)

    return {
        "actor_loss": float(actor_loss.detach()),
        "bc_loss": float(bc_loss.detach()) if bc_loss is not None else 0.0,
        "critic_loss": float(critic_loss.detach()),
        "imagined_reward_mean": float((trajectory.reward.detach() * weights).sum() / weight_sum),
        "continue_mean": float((trajectory.discount.detach() * weights).sum() / weight_sum),
        "continue_probability_mean": float((trajectory.discount.detach() * weights).sum() / weight_sum / gamma) if gamma > 0 else 0.0,
        "value_mean": float((trajectory.value[:-1].detach() * weights).sum() / weight_sum),
        "lambda_return_mean": float((returns.detach() * weights).sum() / weight_sum),
        "entropy": float(entropy.detach()),
        "policy_std": float(trajectory.std.detach().mean()),
        "std_steering": float(trajectory.std.detach()[..., 0].mean()),
        "std_throttle": float(trajectory.std.detach()[..., 1].mean()),
        "actor_grad_norm": float(actor_grad_norm.detach()),
        "critic_grad_norm": float(critic_grad_norm.detach()),
    }
