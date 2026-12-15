"""Distill a dense-traffic teacher into the last throttle row of a c23 Actor.

Caches contain the base Actor's last hidden features (x), and the easy and
hard teachers' raw throttle logits on the same recurrent observation history.
Only training caches should be passed to fit_delta.
"""
from __future__ import annotations

import numpy as np
import torch


def _arrays(cache):
    x, easy, hard = (np.asarray(cache[k], dtype=np.float64) for k in ("x", "easy", "hard"))
    if x.ndim != 2 or not len(x) or easy.shape != (len(x),) or hard.shape != easy.shape:
        raise ValueError("Expected aligned feature rows and scalar throttle logits")
    if not all(np.isfinite(a).all() for a in (x, easy, hard)):
        raise ValueError("Teacher cache contains non-finite values")
    return np.column_stack((x, np.ones(len(x)))), easy, hard


def fit_delta(easy_cache, hard_cache, *, ridge: float = 0.001) -> np.ndarray:
    """Equal group weight, independent of trajectory length or cache size."""
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")
    easy_x, _, _ = _arrays(easy_cache)
    hard_x, base, teacher = _arrays(hard_cache)
    if easy_x.shape[1] != hard_x.shape[1]:
        raise ValueError("Teachers must use the same base feature space")
    gram = 0.5 * (easy_x.T @ easy_x / len(easy_x) + hard_x.T @ hard_x / len(hard_x))
    rhs = 0.5 * (hard_x.T @ (teacher - base)) / len(hard_x)
    return np.linalg.solve(gram + ridge * np.eye(len(rhs)), rhs)


def evaluate_delta(cache, delta: np.ndarray, group: str) -> dict:
    x, easy, hard = _arrays(cache)
    if group not in {"easy", "hard"}:
        raise ValueError("Expected easy or hard split")
    target = easy if group == "easy" else hard
    pred = easy + x @ delta
    return dict(rows=len(x), candidate_logit_rmse=float(np.sqrt(np.mean((pred - target) ** 2))),
                teacher_gap_logit_rmse=float(np.sqrt(np.mean((hard - easy) ** 2))))


@torch.no_grad()
def apply_delta(actor, delta: np.ndarray) -> None:
    """Add the weight and bias deltas only to throttle in the deterministic mean."""
    head = actor.net[-1]
    if (actor.control_state_dim != 23 or actor.action_dim != 2 or
            not isinstance(head, torch.nn.Linear) or head.out_features != 4):
        raise ValueError("Expected the c23 steering/throttle Actor head")
    d = torch.as_tensor(delta, device=head.weight.device, dtype=head.weight.dtype)
    if d.shape != (head.in_features + 1,) or not torch.isfinite(d).all():
        raise ValueError("Invalid throttle delta")
    head.weight[1].add_(d[:-1])
    head.bias[1].add_(d[-1])


def main() -> None:
    """Rebuild an experimental checkpoint from saved training caches."""
    import argparse
    import hashlib
    from pathlib import Path
    import sys

    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "models").is_dir() and (p / "envs").is_dir())))
    from models.actor_critic import ActorCritic
    from models.world_model import build_world_model
    from utils.checkpoint import load_checkpoint, save_checkpoint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--easy-train", required=True, type=Path)
    parser.add_argument("--hard-train", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New candidate checkpoint")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new file")
    payload = load_checkpoint(args.base, map_location="cpu")
    if payload.get("state_dim") != 23 or payload.get("action_dim") != 2:
        parser.error("Expected a c23 checkpoint")
    wm = build_world_model(payload["wm_cfg"], tuple(payload["image_shape"]), 23, 2,
                           torch.device("cpu"), include_decoder=False)
    rssm = wm["rssm"]
    ac = ActorCritic(payload["actor_critic_cfg"], rssm.deter_dim, rssm.stoch_size, 2)
    ac.load_state_dict(payload["actor_critic"], strict=True)
    head = ac.actor.net[-1]
    with np.load(args.easy_train) as easy, np.load(args.hard_train) as hard:
        for cache in (easy, hard):
            x, logits, _ = _arrays(cache)
            params = np.append(head.weight[1].detach().numpy(), head.bias[1].item())
            if x.shape[1] != len(params) or not np.allclose(x @ params, logits, atol=2e-4, rtol=2e-4):
                parser.error("Cache logits disagree with this base Actor")
        apply_delta(ac.actor, fit_delta(easy, hard))
    payload["actor_critic"] = ac.state_dict()
    payload.pop("bc_optimizer", None)
    payload["retention_refit"] = {
        "status": "experimental", "ridge": 0.001, "easy_weight": 0.5,
        "sha256": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in
                   [("base", args.base), ("easy_train", args.easy_train), ("hard_train", args.hard_train)]},
    }
    save_checkpoint(args.out, payload)


if __name__ == "__main__":
    main()
