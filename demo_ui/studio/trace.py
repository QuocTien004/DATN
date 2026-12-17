"""Read-only taps on the control call. No second forward to explain a live step."""

from __future__ import annotations

import base64
import copy
from io import BytesIO

import numpy as np
from PIL import Image


def picture(pixels, *, scene=False):
    buf = BytesIO()
    Image.fromarray(pixels).save(
        buf, "JPEG" if scene else "PNG", quality=86, compress_level=1
    )
    return (
        "data:image/"
        + ("jpeg" if scene else "png")
        + ";base64,"
        + base64.b64encode(buf.getvalue()).decode()
    )


def inputs(src, vector):
    if not isinstance(src, str) or not src.startswith(
        ("data:image/png;base64,", "data:image/jpeg;base64,")
    ):
        raise ValueError("Chọn ảnh PNG hoặc JPEG RGB, 64 × 64.")
    raw = base64.b64decode(src.split(",")[1], validate=True)
    if raw.startswith(b"\x89PNG") and (len(raw) < 26 or raw[24:26] != b"\x08\x02"):
        raise ValueError("Chọn PNG RGB 8 bit mỗi kênh, không có kênh alpha.")
    with Image.open(BytesIO(raw)) as im:
        if (
            im.size != (64, 64)
            or im.mode != "RGB"
            or im.format not in ("PNG", "JPEG")
            or getattr(im, "n_frames", 1) != 1
        ):
            raise ValueError(
                "Cần ảnh RGB 8 bit, 64 × 64, một khung. Không tự thay đổi kích thước."
            )
        image = np.array(im)
    if (
        not isinstance(vector, list)
        or len(vector) != 23
        or any(type(x) not in (int, float) for x in vector)
    ):
        raise ValueError("Nhập đúng 23 số theo thứ tự c₀ … c₂₂.")
    for i, value in enumerate(vector):
        low = -1 if i in (20, 21) else 0
        if not low <= value <= 1:
            raise ValueError(f"c[{i}] phải thuộc [{low}, 1].")
    return dict(image=image, state=np.asarray(vector, np.float32))


def numbers(x):
    return x.detach().reshape(-1).cpu().tolist()


def pack(x):
    v = x.detach().cpu().numpy().astype("<f4", copy=False)
    return dict(
        shape=list(v.shape),
        data=base64.b64encode(v.tobytes()).decode(),
        min=float(v.min()),
        max=float(v.max()),
        mean=float(v.mean()),
    )


class Capture:
    def __init__(self, engine):
        self.engine = engine
        pol = engine.policy
        enc, rssm, ac = pol.encoder, pol.rssm, pol.actor_critic
        actor = ac.actor
        if (
            engine.state_dim != 23
            or engine.image_shape != (64, 64, 3)
            or actor.control_state_source != "observed"
            or actor.control_state_dim != 23
            or rssm.continuous is not None
            or enc.control_embedding is not None
        ):
            raise ValueError(
                "Chọn c23 với 23 số đo trực tiếp, ảnh 64 × 64 và RSSM phân loại."
            )
        self.cache = {}
        self.handles = []
        self.meta = dict(
            sha=engine.metadata["checkpoint_sha256"],
            name=engine.metadata["checkpoint_name"],
            device=str(pol.device),
            transform=actor.mean_transform,
            scale=numbers((actor.action_high - actor.action_low) / 2),
            bias=numbers((actor.action_high + actor.action_low) / 2),
            mean=numbers(actor.control_state_mean),
            std=numbers(actor.control_state_std),
            hidden=[m.out_features for m in actor.net if hasattr(m, "out_features")],
            critic_hidden=[
                m.out_features for m in ac.critic.net if hasattr(m, "out_features")
            ],
            critic_dim=ac.critic.control_state_dim,
            channels=[m.out_channels for m in enc.cnn if hasattr(m, "out_channels")],
            g=rssm.stoch_dim,
            classes=rssm.stoch_classes,
            h=rssm.deter_dim,
            embedding=enc.embed_dim,
            used=rssm.categorical_embed_dim,
        )

        def tap(key, module, index=None):
            def save(_, args, result):
                self.cache[key] = result if index is None else args[index]

            self.handles.append(module.register_forward_hook(save))

        tap("pixels", enc, 0)
        tap("cnn", enc.cnn)
        tap("visual", enc.image_proj)
        tap("sensors", enc.state_mlp)
        tap("embedding", enc)
        tap("transition", rssm.img_in)
        tap("prior", rssm.prior_net)
        tap("posterior", rssm.posterior_net)
        tap("features", actor.net, 0)
        tap("raw", actor.net)
        tap("policy", actor)
        tap("critic_input", ac.critic.net, 0)

    def close(self):
        for h in self.handles:
            h.remove()
        self.cache.clear()
        self.handles.clear()

    def call(self, policy, obs):
        import torch

        self.cache.clear()
        prev, last = policy._latent, policy._previous_action
        with torch.inference_mode():
            action = policy(obs).copy()
            cur = policy._latent
            # Readout after action selection, never fed into the policy.
            value = policy.actor_critic.value(cur).item()
            t = self.cache
            c = obs["state"]
            shape = (1, self.meta["g"], self.meta["classes"])
            tensors = dict(
                h0=prev["h"],
                z0=prev["z"],
                h=cur["h"],
                z=cur["z"],
                prior=t["prior"].view(shape),
                posterior=t["posterior"].view(shape),
            )
            for key in (
                "visual",
                "sensors",
                "embedding",
                "transition",
                "features",
                "critic_input",
            ):
                tensors[key] = t[key]
            px = t["pixels"]
            data = dict(
                state=c.tolist(),
                prev=numbers(last),
                actor=action.tolist(),
                net=numbers(t["policy"].mean),
                std=numbers(t["policy"].std),
                raw=numbers(t["raw"]),
                ctrl=numbers(t["features"][0, -23:]),
                critic=value,
                cnn=list(t["cnn"].shape),
                cnn_sample=pack(t["cnn"][:, :8]),
                pixel_shape=list(px.shape),
                pixel_min=px.min().item(),
                pixel_max=px.max().item(),
                tensors={k: pack(v) for k, v in tensors.items()},
                rules=[
                    bool(c[19] < np.float32(0.26) and c[20] < np.float32(-0.02)),
                    bool(c[22] > np.float32(0.22)),
                    bool(
                        c[3] < np.float32(0.08)
                        and c[19] > np.float32(0.30)
                        and c[22] < np.float32(0.18)
                    ),
                ],
            )
        self.cache.clear()
        return action, data

    def sandbox(self, obs, history=None):
        # Copy only the recurrent context. Shared frozen modules, serialized on the same worker.
        pol = copy.copy(self.engine.policy)
        embedding = self.engine.embedding
        try:
            if history is None:
                pol.reset()
            else:
                pol._latent, pol._previous_action = history
            return self.call(pol, obs)[1]
        finally:
            self.engine.embedding = embedding
            self.cache.clear()
