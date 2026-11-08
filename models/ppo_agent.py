"""Model-Free Multimodal PPO Agent sharing the exact Dual-Branch Encoder backbone."""
from __future__ import annotations

from typing import Any
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from models.encoder import Encoder


def _ortho_init(module: nn.Module, std: float = float(np.sqrt(2.0)), bias_const: float = 0.0) -> nn.Module:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, std)
        if module.bias is not None:
            nn.init.constant_(module.bias, bias_const)
    return module


def _build_mlp(in_dim: int, hidden_dims: list[int], out_dim: int, out_std: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    curr = in_dim
    for h in hidden_dims:
        layers.append(_ortho_init(nn.Linear(curr, int(h)), std=float(np.sqrt(2.0))))
        layers.append(nn.Tanh())
        curr = int(h)
    layers.append(_ortho_init(nn.Linear(curr, out_dim), std=out_std))
    return nn.Sequential(*layers)


class RunningStateNormalizer(nn.Module):
    """Welford running mean/variance normalizer stored inside state_dict buffers."""

    def __init__(self, dim: int, eps: float = 1e-5, clip: float = 10.0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.clip = float(clip)
        self.register_buffer("mean", torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = float(x.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * (self.count * batch_count / tot_count)
        new_var = m2 / tot_count

        self.mean.copy_(new_mean)
        self.var.copy_(new_var.clamp(min=1e-6))
        self.count.fill_(tot_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = (x - self.mean) / torch.sqrt(self.var + self.eps)
        return normed.clamp(-self.clip, self.clip)


class PPOAgent(nn.Module):
    """
    Model-Free Multimodal PPO Agent (CNN + MLP Encoder + 23D Control State Skip).

    Matches the exact sensory modalities (64x64 RGB + 23D state) and MLP capacity
    ([512, 512]) of the proposed World Model system, but without the recurrent
    RSSM world model or offline critic-guided trajectory learning.
    """

    def __init__(
        self,
        wm_cfg: dict[str, Any],
        ppo_cfg: dict[str, Any],
        state_dim: int,
        image_shape: tuple[int, int, int],
        action_dim: int = 2,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.image_shape = tuple(image_shape)
        self.action_dim = int(action_dim)
        self.normalize_state = bool(ppo_cfg.get("normalize_state", True))
        self.action_low = float(ppo_cfg.get("action_low", -1.0))
        self.action_high = float(ppo_cfg.get("action_high", 1.0))

        # Clean base encoder config (without RSSM-specific control_embedding)
        enc_root = {"encoder": dict(wm_cfg.get("encoder", {}))}
        enc_root["encoder"].pop("control_embedding", None)
        self.encoder = Encoder(enc_root, state_dim=self.state_dim, image_shape=self.image_shape)
        for m in self.encoder.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                _ortho_init(m, std=float(np.sqrt(2.0)))

        self.state_norm = RunningStateNormalizer(self.state_dim)

        feat_dim = self.encoder.embed_dim + self.state_dim
        actor_hidden = list(ppo_cfg.get("actor_hidden", [512, 512]))
        critic_hidden = list(ppo_cfg.get("critic_hidden", [512, 512]))

        self.actor_mean = _build_mlp(feat_dim, actor_hidden, self.action_dim, out_std=0.01)
        init_log_std = float(ppo_cfg.get("init_log_std", -0.5))
        self.actor_logstd = nn.Parameter(torch.full((1, self.action_dim), init_log_std, dtype=torch.float32))
        self.critic = _build_mlp(feat_dim, critic_hidden, 1, out_std=1.0)

    def extract_features(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Encode (B, C, H, W) float [0, 1] image and (B, state_dim) vector."""
        norm_state = self.state_norm(state) if self.normalize_state else state
        emb = self.encoder(image, norm_state)
        return torch.cat([emb, norm_state], dim=-1)

    def get_value(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        feat = self.extract_features(image, state)
        return self.critic(feat).squeeze(-1)

    def get_action_and_value(
        self,
        image: torch.Tensor,
        state: torch.Tensor,
        raw_action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        exec_action : (B, action_dim) bounded in [action_low, action_high]
        raw_action  : (B, action_dim) unclipped Gaussian sample (stored in PPO buffer)
        log_prob    : (B,) summed log-probability of raw_action
        entropy     : (B,) summed Gaussian entropy
        value       : (B,) state value prediction V(s)
        """
        feat = self.extract_features(image, state)
        mean = torch.tanh(self.actor_mean(feat))
        log_std = self.actor_logstd.clamp(-2.5, 0.5).expand_as(mean)
        std = torch.exp(log_std)
        dist = Normal(mean, std)

        if raw_action is None:
            raw_action = mean if deterministic else dist.rsample()

        log_prob = dist.log_prob(raw_action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(feat).squeeze(-1)
        exec_action = raw_action.clamp(self.action_low, self.action_high)
        return exec_action, raw_action, log_prob, entropy, value


class PPOPolicyAdapter:
    """Stateless observation policy compatible with evaluation.evaluate.evaluate_policy."""

    def __init__(
        self,
        agent: PPOAgent,
        *,
        device: torch.device,
        deterministic: bool = True,
    ) -> None:
        self.agent = agent
        self.device = device
        self.deterministic = bool(deterministic)
        self.agent.eval()

    def reset(self) -> None:
        """No recurrent hidden state in Model-Free PPO (kept for API symmetry)."""
        return None

    def __call__(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        image_np = np.asarray(observation["image"])
        state_np = np.asarray(observation["state"], dtype=np.float32).reshape(-1)
        if image_np.ndim != 3:
            raise ValueError(f"Expected HWC image, got {image_np.shape}")
        image = torch.as_tensor(image_np, device=self.device, dtype=torch.float32)
        image = image.permute(2, 0, 1).unsqueeze(0)
        if image_np.dtype == np.uint8 or float(image.max()) > 1.0:
            image = image / 255.0
        state = torch.as_tensor(state_np, device=self.device, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            exec_action, _, _, _, _ = self.agent.get_action_and_value(
                image, state, deterministic=self.deterministic
            )
        return exec_action.squeeze(0).cpu().numpy().astype(np.float32, copy=False)
