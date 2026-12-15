"""Posterior latent state extraction over replay sequences for offline c23 Actor-Critic training."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable, Iterator

import torch
import torch.nn as nn


LatentState = dict[str, torch.Tensor]


def _unique_modules(modules: Iterable[nn.Module]) -> list[nn.Module]:
    result: list[nn.Module] = []
    seen: set[int] = set()
    for module in modules:
        if id(module) not in seen:
            result.append(module)
            seen.add(id(module))
    return result


@contextmanager
def freeze_parameters(modules: Iterable[nn.Module]) -> Iterator[None]:
    """Freeze parameter leaves without disabling gradients through module inputs."""
    unique = _unique_modules(modules)
    parameters = [parameter for module in unique for parameter in module.parameters()]
    original = [parameter.requires_grad for parameter in parameters]
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
            parameter.grad = None
        yield
    finally:
        for parameter, requires_grad in zip(parameters, original):
            parameter.requires_grad_(requires_grad)


def _validate_start_states(start_states: LatentState) -> None:
    if not {"h", "z"}.issubset(start_states):
        raise KeyError("start_states must contain 'h' and 'z'")
    h, z = start_states["h"], start_states["z"]
    if h.ndim != 2 or z.ndim != 3 or h.shape[0] != z.shape[0]:
        raise ValueError(
            "Expected h=(B,D), z=(B,G,C); got "
            f"h={tuple(h.shape)}, z={tuple(z.shape)}"
        )


def _validate_optimizer_scope(
    optimizer: torch.optim.Optimizer,
    module: nn.Module,
    *,
    name: str,
) -> None:
    expected = {id(parameter) for parameter in module.parameters()}
    configured = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    missing = expected - configured
    unexpected = configured - expected
    if missing or unexpected:
        raise ValueError(
            f"{name} must contain exactly the parameters of its matching module "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )


def symexp(x: torch.Tensor, max_val: float) -> torch.Tensor:
    """Invert symlog with a strict clamping ceiling to prevent numerical explosion."""
    clamped = torch.clamp(x, -max_val, max_val)
    return torch.where(clamped >= 0, torch.expm1(clamped), -torch.expm1(-clamped))


def posterior_start_states(
    batch: dict[str, torch.Tensor],
    world_model: dict[str, nn.Module],
    *,
    max_states: int | None = None,
    deterministic: bool = False,
    include_control: bool = False,
    include_actions: bool = False,
) -> LatentState:
    """Encode a replay sequence through the frozen World Model and return posterior states."""
    encoder = world_model["encoder"]
    rssm = world_model["rssm"]
    image, vector, action = batch["image"], batch["state"], batch["action"]
    if image.ndim != 5 or vector.ndim != 3 or action.ndim != 3:
        raise ValueError("Expected replay tensors image=(B,T,C,H,W), state/action=(B,T,D)")
    batch_size, sequence_length = image.shape[:2]
    if vector.shape[:2] != (batch_size, sequence_length) or action.shape[:2] != (
        batch_size,
        sequence_length,
    ):
        raise ValueError("Replay tensors must share batch and time dimensions")
    with torch.no_grad():
        embedding = encoder(
            image.reshape(batch_size * sequence_length, *image.shape[2:]),
            vector.reshape(batch_size * sequence_length, vector.shape[-1]),
        ).reshape(batch_size, sequence_length, -1)
        current = rssm.initial_state(batch_size, image.device)
        zero_action = torch.zeros_like(action[:, 0])
        all_h: list[torch.Tensor] = []
        all_z: list[torch.Tensor] = []
        all_c: list[torch.Tensor] = []
        is_first = batch.get("is_first", None)
        for time in range(sequence_length):
            first_t = is_first[:, time] if is_first is not None else None
            previous_action = zero_action if time == 0 else action[:, time - 1]
            current, _stats = rssm.observe_step(
                current,
                previous_action,
                embedding[:, time],
                is_first=first_t,
                deterministic=deterministic,
            )
            all_h.append(current["h"])
            all_z.append(current["z"])
            if "c" in current:
                all_c.append(current["c"])

        h = torch.stack(all_h, dim=1).reshape(batch_size * sequence_length, -1)
        z = torch.stack(all_z, dim=1).reshape(
            batch_size * sequence_length,
            *all_z[0].shape[1:],
        )
        control = vector.reshape(batch_size * sequence_length, -1) if include_control else None
        continuous = torch.stack(all_c, dim=1).reshape(batch_size * sequence_length, -1) if all_c else None
        act_tensor = action.reshape(batch_size * sequence_length, -1) if include_actions else None
        if max_states is not None and max_states > 0 and h.shape[0] > max_states:
            indices = torch.randperm(h.shape[0], device=h.device)[:max_states]
            h, z = h[indices], z[indices]
            if control is not None:
                control = control[indices]
            if continuous is not None:
                continuous = continuous[indices]
            if act_tensor is not None:
                act_tensor = act_tensor[indices]
    states = {"h": h.detach(), "z": z.detach()}
    if control is not None:
        states["control"] = control.detach()
    if continuous is not None:
        states["c"] = continuous.detach()
    if act_tensor is not None:
        states["action"] = act_tensor.detach()
    return states
