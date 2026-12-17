"""One owner for MetaDrive, camera and recurrent memory. Only serializable values leave this process."""

from __future__ import annotations

import importlib.util
import json
import secrets
import time
import uuid
from pathlib import Path

import numpy as np

from demo_ui.recording import EpisodeWriter, contained, json_safe, sha256

from .trace import Capture, inputs, picture


def config(raw):
    limits = {
        "seed": (0, 2**31 - 2, 10000),
        "horizon": (1, 5000, 1400),
        "density": (0.0, 1.0, 0.1),
        "accident": (0.0, 1.0, 0.0),
        "rng": (0, 2**31 - 1, 0),
        "repeat": (1, 20, 5),
    }
    out = {}
    for key, (lo, hi, default) in limits.items():
        v = raw.get(key, default)
        if (
            type(v) not in (int, float)
            or not lo <= v <= hi
            or type(default) is int
            and type(v) is not int
        ):
            raise ValueError(f"{key} phải trong [{lo}, {hi}] và đúng kiểu số.")
        out[key] = v
    for key, default in dict(shield=True, random=False, record=False).items():
        out[key] = raw.get(key, default)
        if type(out[key]) is not bool:
            raise ValueError("Cần bật hoặc tắt " + key)
    if out["random"]:
        out["seed"] = secrets.randbelow(99999) + 1
    return out


def status():
    import torch

    cuda = torch.cuda.is_available()
    return dict(
        cuda=cuda,
        gpu=torch.cuda.get_device_name(0) if cuda else None,
        torch=torch.__version__,
        simulator=importlib.util.find_spec("metadrive") is not None,
        panda=importlib.util.find_spec("panda3d") is not None,
    )


class Simulation:
    def __init__(self, checkpoints, output):
        self.root, self.output = Path(checkpoints), Path(output)
        self.engine = self.capture = self.env = self.camera = self.writer = None
        self.history = self.last = self.model_key = None
        self.session = uuid.uuid4().hex

    def load(self, args):
        from demo_ui.inference import InferenceEngine

        def file(key):
            f = contained(self.root, args.get(key) or "")
            if not f.is_file() or f.suffix != ".pt":
                raise ValueError(
                    "Chọn checkpoint .pt c23 đáng tin cậy trong thư mục checkpoints."
                )
            return f

        agent = file("checkpoint")
        wm = file("wm") if args.get("wm") else None
        device = args.get("device", "cpu")
        if device not in ("cpu", "cuda"):
            raise ValueError("Chọn CPU hoặc CUDA.")
        key = (
            agent,
            agent.stat().st_mtime_ns,
            wm,
            wm and wm.stat().st_mtime_ns,
            device,
        )
        if self.model_key == key:
            return self.capture.meta
        if self.env:
            raise ValueError("Dừng phiên trước khi đổi mô hình.")
        try:
            engine = InferenceEngine(agent, wm, device)
            capture = Capture(engine)
        except (KeyError, RuntimeError, ValueError) as exc:
            raise ValueError(f"Checkpoint không tương thích với c23. {exc}") from exc
        if self.capture:
            self.capture.close()
        self.model_key, self.engine, self.capture = key, engine, capture
        return capture.meta

    def open(self, raw):
        from envs.metadrive_wrapper import MetaDriveImageEnv
        from evaluation.safety_shield import AdaptiveTrafficAvoidanceShield
        from utils.seed import set_seed

        if not self.engine:
            raise ValueError("Hãy nạp mô hình trước.")
        cfg = config(raw)
        self.stop()
        set_seed(cfg["rng"])
        effective = dict(
            self.engine.env_cfg,
            start_seed=cfg["seed"],
            num_scenarios=1,
            horizon=cfg["horizon"],
            traffic_density=cfg["density"],
            accident_prob=cfg["accident"],
            use_render=False,
            manual_control=False,
            decision_repeat=cfg["repeat"],
        )

        class ObservedEnv(MetaDriveImageEnv):
            def _format_obs(self, obs):
                if (
                    not isinstance(obs, dict)
                    or "image" not in obs
                    or "state" not in obs
                ):
                    raise ValueError("Thiếu ảnh hoặc số đo từ MetaDrive.")
                im = np.asarray(obs["image"])
                self.raw = dict(
                    shape=list(im.shape),
                    dtype=str(im.dtype),
                    low=float(im.min()),
                    high=float(im.max()),
                    state_size=np.size(obs["state"]),
                    center=im[im.shape[0] // 2, im.shape[1] // 2, :, -1].tolist()
                    if im.ndim == 4
                    else im[32, 32].tolist(),
                )
                return super()._format_obs(obs)

        try:
            self.env = ObservedEnv(effective)
            self.obs, _ = self.env.reset(seed=cfg["seed"])
            self.engine.reset()
            self.shield = AdaptiveTrafficAvoidanceShield() if cfg["shield"] else None
            core = self.env._env
            eng = core.engine
            self.episode = uuid.uuid4().hex
            self.t = self.total = 0
            self.done = False
            actual = core.config
            self.settings = json_safe(
                dict(
                    cfg,
                    renderer=eng.win.getGsg().getDriverRenderer(),
                    seed=int(core.current_seed),
                    map=actual["map"],
                    density=actual["traffic_density"],
                    accident=actual["accident_prob"],
                    repeat=actual["decision_repeat"],
                    horizon=actual["horizon"],
                    dt=actual["decision_repeat"] * actual["physics_world_step_size"],
                )
            )
            # An independent camera on the scene graph. Never call perceive with a new
            # parent during a step (that would trigger additional render tasks).
            from metadrive.component.sensors.rgb_camera import RGBCamera

            self.camera = RGBCamera(896, 504, eng)
            self.camera.track(core.agent.origin, (0, -8.5, 4.1), (0, -16, 0))
            self.camera.lens.setFov(74)
            eng.graphicsEngine.renderFrame()
            self.scene = self.frame()
            if cfg["record"]:
                self.writer = EpisodeWriter(
                    self.output,
                    dict(
                        self.engine.metadata,
                        env_cfg=effective,
                        session=self.session,
                        episode=self.episode,
                        effective=self.settings,
                        model=self.capture.meta,
                        map_seed=self.settings["seed"],
                        safety_shield=cfg["shield"],
                        rng_seed=cfg["rng"],
                    ),
                )
            return dict(
                cfg=self.settings,
                session=self.session,
                episode=self.episode,
                scene=self.scene,
                image=picture(self.obs["image"]),
                state=self.obs["state"].tolist(),
                raw_info=self.env.raw,
                folder=self.writer.folder.name if self.writer else None,
            )
        except Exception:
            self.stop()
            raise

    def frame(self):
        # MetaDrive 0.4.3 ImageBuffer CPU returns Panda BGR. Only the spectator view is swapped.
        return picture(self.camera.perceive(to_float=False)[:, :, ::-1], scene=True)

    def step(self):
        if not self.env or self.done:
            raise ValueError("Chưa khởi tạo hoặc hành trình đã kết thúc.")
        tic = time.perf_counter()
        import torch

        policy = self.engine.policy
        self.history = policy._latent, policy._previous_action
        old, raw_info = self.obs, self.env.raw
        start = time.perf_counter()
        base, trace = self.capture.call(policy, old)
        model_ms = (time.perf_counter() - start) * 1000
        vehicle = self.env._env.agent
        speed0 = float(vehicle.speed_km_h)
        action, detail, diag = base.copy(), {}, {}
        if self.shield:
            action, diag = self.shield.modulate_action(base, vehicle, trace=detail)
            policy.record_executed_action(action)
            detail["stuck"] = self.shield.stuck_counter
        self.obs, reward, terminated, truncated, info = self.env.step(action)
        self.total += reward
        self.done = bool(terminated or truncated)
        flags = {
            k: bool(info.get(k, False))
            for k in (
                "crash",
                "crash_vehicle",
                "crash_object",
                "crash_sidewalk",
                "out_of_road",
                "arrive_dest",
            )
        }
        before = self.scene
        self.scene = self.frame()
        row = dict(
            t=self.t,
            session=self.session,
            episode=self.episode,
            state=trace["state"],
            action_actor=base.tolist(),
            action_executed=action.tolist(),
            changed=not np.array_equal(base, action),
            shield=diag,
            detail=detail,
            raw_info=raw_info,
            trace=trace,
            reward=float(reward),
            episode_return=float(self.total),
            reward_base=info.get("reward_base"),
            reward_shaping=info.get("reward_shaping"),
            terminated=bool(terminated),
            truncated=bool(truncated),
            flags=flags,
            route_completion=info.get("route_completion"),
            speed0=speed0,
            speed=float(self.env._env.agent.speed_km_h),
            next_state=self.obs["state"].tolist(),
            next_image=picture(self.obs["image"]),
            scene=self.scene,
            inference_ms=model_ms,
            simulation_time_s=self.t * self.settings["dt"],
            done=self.done,
        )
        if self.writer:
            # Keep the seek index small even for a full-length run. Store large
            # values next to each frame, covered by the hash in steps.jsonl.
            rel = f"frames/{self.t:06d}_trace.json"
            path = self.writer.folder / rel
            heavy = ("trace", "scene", "next_image")
            path.write_text(
                json.dumps(
                    {k: row[k] for k in heavy}, allow_nan=False, separators=(",", ":")
                ),
                encoding="utf8",
            )
            light = {k: v for k, v in row.items() if k not in heavy}
            light.update(trace_file=rel, trace_sha256=sha256(path))
            self.writer.append(light, old["image"])
            if self.done:
                self.writer.close(
                    complete=True, reason="terminated" if terminated else "timeout"
                )
        self.last = dict(
            row,
            image=picture(old["image"]),
            scene0=before,
            duration_ms=(time.perf_counter() - tic) * 1000,
            vram_mb=round(torch.cuda.memory_allocated() / 1048576, 1)
            if self.engine.device.type == "cuda"
            else None,
        )
        self.t += 1
        return self.last

    def experiment(self, data):
        if self.capture is None:
            raise ValueError("Nạp c23 ở trang Thiết lập trước khi thử.")
        obs = inputs(data["image"], data["state"])
        if data.get("history") == "live":
            if not self.last or (data.get("episode"), data.get("t")) != (
                self.episode,
                self.last["t"],
            ):
                raise ValueError(
                    "Phiên hoặc bước đã đổi. Lấy lại mẫu khi đang tạm dừng."
                )
            history = self.history
        elif data.get("history") == "initial":
            history = None
        else:
            raise ValueError("Cần xác định lịch sử RSSM.")
        return self.capture.sandbox(obs, history)

    def stop(self):
        camera, writer, env = self.camera, self.writer, self.env
        self.camera = self.writer = self.env = self.last = self.history = self.obs = (
            self.scene
        ) = None
        try:
            if writer:
                writer.close(reason="user_stop")
        finally:
            try:
                if camera:
                    camera.destroy()
            finally:
                if env:
                    env.close()
                if self.engine:
                    self.engine.reset()


def worker(connection, checkpoints, output):
    import traceback

    sim = Simulation(checkpoints, output)
    try:
        while True:
            cmd, data = connection.recv()
            try:
                if cmd == "quit":
                    break
                if cmd == "status":
                    result = status()
                else:
                    fn = getattr(sim, cmd)
                    result = fn(**data)
                connection.send((True, result))
            except Exception as exc:
                traceback.print_exc()
                connection.send((False, str(exc) or type(exc).__name__))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        sim.stop()
        if sim.capture:
            sim.capture.close()
        connection.close()
