"""Offline five-step braking recognition for the frozen, observed-state c23 policy."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


def replay_index(directories):
    """Validate complete episode collections and reject duplicate map seeds."""
    entries = []
    seeds = set()
    fingerprint = None
    collection = None
    for directory in map(Path, directories):
        m = json.loads((directory / "manifest.json").read_text())
        if m["schema"] != 1 or m["densities"] != [0.1, 0.2]:
            raise ValueError("Expected two-density brake replay schema 1")
        protocol = (m["horizon"], m["max_steps"], m["accident_prob"])
        if collection is not None and protocol != collection:
            raise ValueError("Inconsistent replay configuration")
        collection = protocol
        if fingerprint is not None and fingerprint != m["checkpoint_sha256"]:
            raise ValueError("Replays came from different c23 checkpoints")
        fingerprint = m["checkpoint_sha256"]
        if not m["seeds"] or len(set(m["seeds"])) != len(m["seeds"]) or seeds.intersection(m["seeds"]):
            raise ValueError("Empty collection or overlapping map seeds")
        seeds.update(m["seeds"])
        for density in m["densities"]:
            for seed in m["seeds"]:
                f = directory / f"episode_{round(100 * density)}_{seed}.npz"
                if not f.is_file():
                    raise FileNotFoundError(f)
                entries.append((density, seed, f))
    return sorted(entries), fingerprint


def sample_times(actor, expert, speed):
    """Positive anchors are five steps before a sustained expert brake onset."""
    labels = []
    last = -100
    for onset in range(10, len(speed) - 2):
        t = onset - 5
        if (
            onset - last >= 15
            and speed[t] >= 8
            and np.all(expert[t:onset] > -0.35)
            and np.all(expert[onset : onset + 3] <= -0.35)
            and actor[onset] - expert[onset] >= 0.2
        ):
            labels.append((t, True))
            last = onset
    for t in range(5, len(speed) - 7, 10):
        if speed[t] >= 8 and np.all(expert[t : t + 8] > -0.1):
            labels.append((t, False))
    return labels


def observations(state, hz, approach, indices):
    t = np.asarray(indices, dtype=int)
    if (t < 5).any():
        raise ValueError("Five preceding steps are required")
    return (
        np.column_stack([state[t], state[t] - state[t - 5]]),
        np.asarray(hz[t], dtype=np.float32),
        np.column_stack([approach[t], approach[t] - approach[t - 5]]),
    )


def read_samples(entries):
    blocks = []
    for density, seed, path in entries:
        with np.load(path) as episode:
            state, hz, approach, speed, act, exp = (
                episode[k] for k in ("state", "hz", "approach", "speed", "action", "expert")
            )
        n = len(state)
        if (
            state.shape != (n, 23)
            or approach.shape != (n, 2)
            or speed.shape != (n,)
            or hz.ndim != 2
            or len(hz) != n
            or act.shape != (n, 2)
            or exp.shape != (n, 2)
            or not all(np.isfinite(a).all() for a in (state, hz, approach, speed, act, exp))
        ):
            raise ValueError(f"Invalid brake replay: {path.name}")
        labels = sample_times(act[:, 1], exp[:, 1], speed)
        if labels:
            t = np.array([i for i, _ in labels])
            x, h, c = observations(state, hz, approach, t)
            blocks.append(
                dict(
                    x=x,
                    hz=h,
                    cpa=c,
                    pos=np.array([label for _, label in labels]),
                    dense=np.full(len(t), density == 0.2),
                    speed=speed[t],
                    steer=act[t, 0],
                    seed=np.full(len(t), seed),
                    step=t,
                )
            )
    if not blocks:
        raise ValueError("No qualifying events or clear windows in these episodes")
    return {k: np.concatenate([block[k] for block in blocks]) for k in blocks[0]}


@dataclass
class BrakeProbe:
    pca_mean: np.ndarray
    components: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    threshold: float
    use_cpa: bool
    correction: float = 0.0

    def score(self, x, hz, cpa):
        latent = hz @ self.components.T - self.pca_mean @ self.components.T
        parts = [x, latent]
        if self.use_cpa:
            parts.append(cpa)
        features = np.column_stack(parts)
        return ((features - self.center) / self.scale) @ self.coef + self.intercept

    def save(self, path, source, train_seeds):
        with Path(path).open("xb") as stream:
            np.savez_compressed(stream, **vars(self), schema=1, source=source, train_seeds=train_seeds)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if int(data["schema"]) != 1:
                raise ValueError("Unknown brake probe schema")
            source, seeds = str(data["source"]), data["train_seeds"].tolist()
            probe = cls(
                *(data[k] for k in ("pca_mean", "components", "center", "scale", "coef")),
                float(data["intercept"]),
                float(data["threshold"]),
                bool(data["use_cpa"]),
                float(data["correction"]),
            )
        n = len(probe.coef)
        if (
            probe.components.ndim != 2
            or probe.pca_mean.shape != (probe.components.shape[1],)
            or n != 46 + probe.components.shape[0] + 4 * probe.use_cpa
            or any(a.shape != (n,) for a in (probe.center, probe.scale, probe.coef))
            or not all(np.isfinite(a).all() for a in vars(probe).values())
            or (probe.scale <= 0).any()
            or not -0.25 <= probe.correction <= 0
        ):
            raise ValueError("Invalid brake probe dimensions, weights or correction")
        return probe, source, seeds


def fit_probe(samples, use_cpa=True):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    y = samples["pos"]
    easy = ~y & ~samples["dense"]
    if len(np.unique(y)) != 2 or not easy.any() or not (y & samples["dense"]).any():
        raise ValueError("Need both dense brake events and clear sparse-road samples")
    h = samples["hz"]
    pca = PCA(n_components=min(16, len(h) - 1, h.shape[1]), svd_solver="randomized", random_state=0).fit(
        h
    )
    parts = [samples["x"], pca.transform(h)]
    if use_cpa:
        parts.append(samples["cpa"])
    x = np.column_stack(parts)
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(C=0.3, class_weight="balanced", max_iter=1500, random_state=0).fit(
        scaler.transform(x), y
    )
    probe = BrakeProbe(
        pca.mean_,
        pca.components_,
        scaler.mean_,
        scaler.scale_,
        clf.coef_[0],
        float(clf.intercept_[0]),
        0.0,
        use_cpa,
    )
    scores = probe.score(samples["x"], h, samples["cpa"])
    probe.threshold = float(np.quantile(scores[easy], 0.95, method="higher"))
    return probe


def alarm_deadline(step, speed, alarm, until, hold_steps=5):
    if speed < 8:
        return -1
    return step + hold_steps if alarm else until


def engaged(alarm, speed):
    """Hold an alarm through its five-step lead; release at low speed."""
    result = np.zeros(len(speed), dtype=bool)
    until = -1
    for t in range(5, len(speed)):
        until = alarm_deadline(t, speed[t], alarm[t], until)
        result[t] = t <= until
    return result


def fit_correction(probe, entries):
    """Fit one bounded, brake-only offset on engaged training steps, equal domain mass."""
    hard_sum = 0.0
    counts = {0.1: 0, 0.2: 0}
    for density, _, path in entries:
        with np.load(path) as a:
            speed = a["speed"]
            if len(speed) <= 5:
                continue
            x, h, c = observations(a["state"], a["hz"], a["approach"], np.arange(5, len(speed)))
            alarm = np.r_[np.zeros(5, dtype=bool), probe.score(x, h, c) >= probe.threshold]
            use = engaged(alarm, speed)
            counts[density] += int(use.sum())
            if density == 0.2:
                delta = 0.3 * (a["expert"][use, 1] - a["action"][use, 1])
                hard_sum += float(np.minimum(delta, 0).sum())
    if not all(counts.values()):
        raise ValueError("Cannot fit correction: missing engaged steps in a training domain")
    # Clean targets are zero. Fit the least-squares constant and enforce the brake budget.
    probe.correction = float(np.clip(0.5 * hard_sum / counts[0.2], -0.25, 0))
    return counts


def metrics(probe, samples):
    y, dense = samples["pos"], samples["dense"]
    scores = probe.score(samples["x"], samples["hz"], samples["cpa"])
    alarm = scores >= probe.threshold
    p = np.flatnonzero(y & dense)
    n = np.flatnonzero(~y & ~dense)
    pool = set(n.tolist())
    ordered = pairs = 0
    speed, steer = samples["speed"], np.abs(samples["steer"])
    for i in p:
        allowed = [j for j in pool if abs(speed[i] - speed[j]) <= 5 and abs(steer[i] - steer[j]) <= 0.12]
        if allowed:
            j = min(
                allowed,
                key=lambda j: (abs(speed[i] - speed[j]) / 5 + abs(steer[i] - steer[j]) / 0.12, j),
            )
            pool.remove(j)
            pairs += 1
            ordered += int(scores[i] > scores[j])
    tp, fp = int(alarm[p].sum()), int(alarm[n].sum())
    support = len(p) >= 10 and len(n) >= 20 and pairs >= 8
    ranking = support and ordered >= 0.7 * pairs
    return dict(
        events=len(p),
        detected=tp,
        clear_windows=len(n),
        false_alarms=fp,
        pairs=pairs,
        ordered=ordered,
        strict_pass=bool(ranking and tp >= 0.6 * len(p) and fp <= 0.1 * len(n)),
        trial_pass=bool(ranking and tp >= 0.4 * len(p) and fp <= 0.15 * len(n)),
    )
