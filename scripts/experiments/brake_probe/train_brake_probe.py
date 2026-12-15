"""Fit an offline c23 brake probe or score its frozen checkpoint on disjoint maps."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "models").is_dir() and (p / "envs").is_dir())))
from training.experimental.brake_probe import (
    BrakeProbe,
    fit_correction,
    fit_probe,
    metrics,
    read_samples,
    replay_index,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("fit")
    score = modes.add_parser("score")
    for sub in (fit, score):
        sub.add_argument("--data", nargs="+", required=True, type=Path)
        sub.add_argument("--checkpoint", required=True, type=Path)
        sub.add_argument("--report", required=True, type=Path)
    fit.add_argument(
        "--without-cpa",
        action="store_true",
        help="Control with the same c23 history and no extra geometry",
    )
    args = p.parse_args()
    if (
        args.report.exists()
        or (args.mode == "fit" and args.checkpoint.exists())
        or args.checkpoint.resolve() == args.report.resolve()
    ):
        p.error("Use distinct, new output files")
    entries, fingerprint = replay_index(args.data)
    seeds = sorted({seed for _, seed, _ in entries})
    extra = {}
    if args.mode == "score":
        probe, original, trained = BrakeProbe.load(args.checkpoint)
        if original != fingerprint or set(trained).intersection(seeds):
            p.error("Checkpoint mismatch or evaluation maps overlap training")
    samples = read_samples(entries)
    if args.mode == "fit":
        probe = fit_probe(samples, use_cpa=not args.without_cpa)
        extra["engaged_train_steps"] = fit_correction(probe, entries)
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        probe.save(args.checkpoint, fingerprint, seeds)
    result = dict(
        mode=args.mode,
        base_sha256=fingerprint,
        seeds=seeds,
        episodes=len(entries),
        use_cpa=probe.use_cpa,
        threshold=probe.threshold,
        throttle_offset=probe.correction,
        metrics=metrics(probe, samples),
        **extra,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
