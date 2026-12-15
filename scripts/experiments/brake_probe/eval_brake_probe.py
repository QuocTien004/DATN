"""Paired MetaDrive evaluation of a frozen c23 and its optional throttle correction."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "models").is_dir() and (p / "envs").is_dir())))
from envs.metadrive_wrapper import make_env
from evaluation.evaluate import evaluate_policy
from scripts.experiments.brake_probe.collect_brake_replay import closest_approach, load_policy
from training.experimental.brake_probe import BrakeProbe, alarm_deadline, metrics, read_samples, replay_index
from utils.seed import set_seed


class PairedPolicy:
    def __init__(self, base, probe, env, hold_steps=5, alarm_delay=0):
        self.alarm_delay = alarm_delay
        self.hold_steps = hold_steps
        self.base = base
        self.probe = probe
        self.env = env

    def reset(self):
        self.base.reset()
        self.history = deque(maxlen=6)
        self.pending_alarms = deque([False] * self.alarm_delay)
        self.step = 0
        self.until = -1
        self.trace = []

    def __call__(self, obs):
        action = self.base(obs).copy()
        raw_throttle = float(action[1])
        vehicle = self.env._env.agent
        speed = float(vehicle.speed_km_h)
        approach = closest_approach(vehicle)
        self.history.append((obs["state"].copy(), approach))
        score = np.nan
        active = False
        if self.probe is not None and len(self.history) == 6:
            first, last = self.history[0], self.history[-1]
            x = np.r_[last[0], last[0] - first[0]][None, :]
            c = np.r_[last[1], last[1] - first[1]][None, :]
            latent = self.base._latent
            hz = torch.cat([latent["h"].flatten(), latent["z"].flatten()]).cpu().numpy()
            score = float(self.probe.score(x, hz.astype(np.float16).astype(np.float32)[None, :], c)[0])
            self.pending_alarms.append(speed >= 8 and score >= self.probe.threshold)
            due = self.pending_alarms.popleft()
            self.until = alarm_deadline(self.step, speed, due, self.until, self.hold_steps)
            active = self.step <= self.until
            if active:
                action[1] = np.clip(raw_throttle + self.probe.correction, -1, 1)
        self.base.record_executed_action(action)
        self.trace.append((speed, *approach, score, active, action[0], raw_throttle, action[1]))
        self.step += 1
        return action


def summarize(rows):
    return dict(
        episodes=len(rows),
        finish=sum(r["success"] for r in rows),
        crash=sum(r["crash_vehicle"] for r in rows),
        out=sum(r["out_of_road"] for r in rows),
        timeout=sum(r["truncated"] and not r["terminated"] for r in rows),
        route=float(np.mean([r["route_completion"] for r in rows])),
        changed_steps=sum(r["changed_steps"] for r in rows),
    )


def passes(base, candidate, density):
    safe = candidate["crash"] <= base["crash"] and candidate["out"] <= base["out"]
    if density == 0.1:
        return (
            safe and candidate["finish"] >= base["finish"] and candidate["route"] >= base["route"] - 0.02
        )
    return safe and (
        candidate["finish"] > base["finish"]
        or (candidate["finish"] == base["finish"] and candidate["route"] >= base["route"] + 0.03)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--probe", required=True, type=Path)
    p.add_argument("--screen-data", required=True, type=Path, nargs="+")
    p.add_argument("--start-seed", required=True, type=int)
    p.add_argument("--maps", required=True, type=int)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--hold-steps", type=int, choices=(0, 5), default=5,
        help="Extra steps to keep braking after an alarm (0 for immediate release)",
    )
    p.add_argument(
        "--alarm-delay", type=int, choices=(0, 5), default=0,
        help="Steps from a warning to applying its correction (5 matches the expert-label horizon)",
    )
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.maps < 1 or a.start_seed < 0:
        p.error("Expected a positive map count and nonnegative seed")
    probe, sha, train = BrakeProbe.load(a.probe)
    entries, source = replay_index(a.screen_data)
    screen = {s for _, s, _ in entries}
    seeds = list(range(a.start_seed, a.start_seed + a.maps))
    if sha != source or hashlib.sha256(a.base.read_bytes()).hexdigest() != sha:
        p.error("Base c23 fingerprint mismatch")
    if set(train) & screen or set(seeds) & (screen | set(train)):
        p.error("Use disjoint train, screen and paired maps")
    screening = metrics(probe, read_samples(entries))
    if not screening["trial_pass"]:
        p.error(f"Offline screening below pilot threshold: {screening}")
    a.out.mkdir(exist_ok=True, parents=True)
    manifest = dict(
        base_sha256=sha,
        probe_sha256=hashlib.sha256(a.probe.read_bytes()).hexdigest(),
        screen=sorted(screen),
        screening=screening,
        seeds=seeds,
        horizon=1400,
        accident_prob=0.0,
        shield=False,
        device=a.device,
        hold_steps=a.hold_steps,
        alarm_delay=a.alarm_delay,
    )
    index = a.out / "manifest.json"
    if index.exists():
        saved = json.loads(index.read_text())
        saved.setdefault("hold_steps", 5)  # Earlier evaluations always held for five steps.
        saved.setdefault("alarm_delay", 0)
        if saved != manifest:
            p.error("Use a new directory for a different evaluation")
    elif any(a.out.iterdir()):
        p.error("Choose an empty output directory")
    else:
        index.write_text(json.dumps(manifest, indent=2))
    ck = torch.load(a.base, map_location="cpu", weights_only=False)
    policy = load_policy(ck, torch.device(a.device))
    result = dict(groups={}, paired_pass=False)
    for density in [0.1, 0.2]:
        group = {}
        for mode in ["base", "candidate"]:
            rows = []
            for seed in seeds:
                key = f"{mode}_{round(100 * density)}_{seed}"
                final = a.out / (key + ".json")
                if not final.exists():
                    set_seed(seed)
                    env = make_env(
                        dict(
                            ck["env_cfg"],
                            start_seed=seed,
                            num_scenarios=1,
                            horizon=1400,
                            traffic_density=density,
                            accident_prob=0.0,
                        )
                    )
                    paired = PairedPolicy(
                        policy, probe if mode == "candidate" else None, env, a.hold_steps, a.alarm_delay
                    )
                    tmp = final.with_suffix(".partial")
                    try:
                        evaluate_policy(env, paired, num_episodes=1, start_seed=seed, output_path=tmp)
                    finally:
                        env.close()
                    row = json.loads(tmp.read_text())["episodes"][0]
                    trace = np.array(paired.trace)
                    row["changed_steps"] = int(np.count_nonzero(trace[:, 6] != trace[:, 7]))
                    np.savez_compressed(
                        a.out / (key + ".npz"),
                        values=trace,
                        columns=[
                            "speed_kmh",
                            "distance_m",
                            "time_s",
                            "score",
                            "active",
                            "steer",
                            "base_throttle",
                            "executed_throttle",
                        ],
                    )
                    tmp.write_text(json.dumps(row, indent=2))
                    tmp.replace(final)
                    print(key, row, flush=True)
                rows.append(json.loads(final.read_text()))
            group[mode] = summarize(rows)
        group["pass"] = bool(passes(group["base"], group["candidate"], density))
        result["groups"][str(density)] = group
        if not group["pass"]:
            break
    result["paired_pass"] = len(result["groups"]) == 2 and result["groups"]["0.2"]["pass"]
    (a.out / "gate.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
