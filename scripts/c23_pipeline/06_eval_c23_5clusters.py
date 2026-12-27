#!/usr/bin/env python
"""
Đánh giá mô hình chính c23 trên 5 cụm bản đồ độc lập (5 × 20 = 100 bản đồ)
và tự động tổng hợp Mean ± Std cùng biểu đồ đánh giá 300 DPI.

Ví dụ chạy:
    python scripts/c23_pipeline/06_eval_c23_5clusters.py --device cuda
    python scripts/c23_pipeline/06_eval_c23_5clusters.py --device cuda --safety-shield
    python scripts/c23_pipeline/06_eval_c23_5clusters.py --plot-only
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "models").is_dir() and (p / "envs").is_dir())
DEFAULT_CKPT = "checkpoints/critic_warmup/continuous_seed0_refit_warmup_c23.pt"
DEFAULT_SEEDS = [10000, 20000, 30000, 40000, 50000]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate c23 across 5 independent map clusters (5 x 20 = 100 maps)")
    p.add_argument("--checkpoint", type=str, default=DEFAULT_CKPT, help="Path to c23 Actor-Critic checkpoint")
    p.add_argument("--wm-checkpoint", type=str, default=None, help="Optional World Model checkpoint (omit if bundled in --checkpoint)")
    p.add_argument("--config", type=str, default="configs/train.yaml")
    p.add_argument("--device", type=str, default="cuda", help="cuda | cpu")
    p.add_argument("--episodes", type=int, default=20, help="Number of maps per cluster (default: 20)")
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS, help="Start seeds for each cluster")
    p.add_argument("--safety-shield", action="store_true", help="Enable Adaptive Traffic Avoidance Shield")
    p.add_argument("--out-dir", type=str, default=None, help="Output folder for JSON results")
    p.add_argument("--fig-out", type=str, default=None, help="Output path for PNG figure")
    p.add_argument("--overwrite", action="store_true", help="Re-run evaluation even if cluster JSON exists")
    p.add_argument("--plot-only", action="store_true", help="Skip evaluation and only plot existing JSONs")
    return p.parse_args()


def run_cluster_eval(
    eval_script: Path,
    args: argparse.Namespace,
    start_seed: int,
    out_json: Path,
) -> dict:
    if out_json.exists() and not args.overwrite:
        print(f"[skip] Đã có kết quả sẵn: {out_json}")
        return json.loads(out_json.read_text(encoding="utf-8"))

    if args.plot_only:
        raise FileNotFoundError(f"--plot-only được bật nhưng không tìm thấy file: {out_json}")

    cmd = [
        sys.executable,
        str(eval_script),
        "--config", args.config,
        "--checkpoint", args.checkpoint,
        "--episodes", str(args.episodes),
        "--start-seed", str(start_seed),
        "--device", args.device,
        "--output", str(out_json),
    ]
    if args.wm_checkpoint:
        cmd.extend(["--wm-checkpoint", args.wm_checkpoint])
    if args.safety_shield:
        cmd.append("--safety-shield")

    print(f"\n=== Đang chạy cụm seed {start_seed}..{start_seed + args.episodes - 1} ===")
    subprocess.run(cmd, cwd=str(_ROOT), check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def summarize_clusters(cluster_records: list[dict]) -> dict:
    keys = [
        "success_rate",
        "mean_route_completion",
        "crash_rate",
        "crash_vehicle_rate",
        "out_of_road_rate",
        "mean_episode_return",
        "mean_episode_length",
    ]
    stats = {}
    for k in keys:
        vals = np.array([float(r["aggregate"][k]) for r in cluster_records], dtype=np.float64)
        stats[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=0)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "per_cluster": vals.tolist(),
        }
    return stats


def plot_clusters(
    cluster_records: list[dict],
    summary: dict,
    episodes_per_cluster: int,
    shield_enabled: bool,
    fig_paths: list[Path],
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#4A5866",
        "axes.linewidth": 0.9,
    })

    n = len(cluster_records)
    labels = [
        f"Cụm {i+1}\n({r['start_seed']}–{r['start_seed'] + episodes_per_cluster - 1})"
        for i, r in enumerate(cluster_records)
    ]
    x = np.arange(n)

    sr = np.array(summary["success_rate"]["per_cluster"]) * 100.0
    rc = np.array(summary["mean_route_completion"]["per_cluster"]) * 100.0
    cr = np.array(summary["crash_rate"]["per_cluster"]) * 100.0
    oor = np.array(summary["out_of_road_rate"]["per_cluster"]) * 100.0
    ret = np.array(summary["mean_episode_return"]["per_cluster"])

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # --- Panel 1: Success Rate & Route Completion ---
    ax = axes[0]
    ax.set_facecolor("white")
    w = 0.36
    b1 = ax.bar(x - w / 2, sr, width=w, color="#2B6CB0", edgecolor="#1E4E8C", linewidth=0.9, label="Success Rate (%)")
    b2 = ax.bar(x + w / 2, rc, width=w, color="#76B7B2", edgecolor="#3B7A75", linewidth=0.9, label="Route Completion (%)")

    sr_mean, sr_std = summary["success_rate"]["mean"] * 100.0, summary["success_rate"]["std"] * 100.0
    ax.axhline(sr_mean, color="#1A365D", linestyle="--", linewidth=1.3, label=f"TB Success: {sr_mean:.1f}% ± {sr_std:.1f}%")
    ax.axhspan(sr_mean - sr_std, min(100.0, sr_mean + sr_std), color="#2B6CB0", alpha=0.10)

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1A365D")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#285E5A")

    ax.set_title("Hoàn thành nhiệm vụ & Tiến độ lộ trình", fontsize=10.5, fontweight="bold", color="#1A222B", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("Tỉ lệ (%)", fontsize=9.2, color="#1A222B")
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle=":", alpha=0.5, color="#CBD5E0")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    # --- Panel 2: Crash & Out-of-Road Rate ---
    ax = axes[1]
    ax.set_facecolor("white")
    b3 = ax.bar(x - w / 2, cr, width=w, color="#E07A5F", edgecolor="#B84A30", linewidth=0.9, label="Crash Rate (%)")
    b4 = ax.bar(x + w / 2, oor, width=w, color="#F2CC8F", edgecolor="#B78A38", linewidth=0.9, label="Out-of-Road (%)")

    cr_mean, cr_std = summary["crash_rate"]["mean"] * 100.0, summary["crash_rate"]["std"] * 100.0
    ax.axhline(cr_mean, color="#9B2C2C", linestyle="--", linewidth=1.3, label=f"TB Crash: {cr_mean:.1f}% ± {cr_std:.1f}%")
    ax.axhspan(max(0.0, cr_mean - cr_std), cr_mean + cr_std, color="#E07A5F", alpha=0.10)

    for bar in b3:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#9B2C2C")
    for bar in b4:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#744210")

    ymax_err = max(35.0, float(np.max(np.concatenate([cr, oor]))) + 10.0)
    ax.set_title("Tỉ lệ Va chạm & Văng khỏi đường", fontsize=10.5, fontweight="bold", color="#1A222B", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("Tỉ lệ (%)", fontsize=9.2, color="#1A222B")
    ax.set_ylim(0, ymax_err)
    ax.grid(axis="y", linestyle=":", alpha=0.5, color="#CBD5E0")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    # --- Panel 3: Mean Episode Return ---
    ax = axes[2]
    ax.set_facecolor("white")
    b5 = ax.bar(x, ret, width=0.52, color="#48BB78", edgecolor="#276749", linewidth=0.9, label="Mean Return")

    ret_mean, ret_std = summary["mean_episode_return"]["mean"], summary["mean_episode_return"]["std"]
    ax.axhline(ret_mean, color="#22543D", linestyle="--", linewidth=1.3, label=f"TB Return: {ret_mean:.1f} ± {ret_std:.1f}")
    ax.axhspan(ret_mean - ret_std, ret_mean + ret_std, color="#48BB78", alpha=0.12)

    for bar in b5:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 6.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#22543D")

    ax.set_title("Phần thưởng tích lũy trung bình (Return)", fontsize=10.5, fontweight="bold", color="#1A222B", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("Điểm Return", fontsize=9.2, color="#1A222B")
    ax.set_ylim(0, max(420.0, float(np.max(ret)) * 1.18))
    ax.grid(axis="y", linestyle=":", alpha=0.5, color="#CBD5E0")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    mode_str = "c23 + Safety Shield" if shield_enabled else "c23 (bản chính)"
    total_maps = n * episodes_per_cluster
    fig.suptitle(
        f"Đánh giá độ ổn định mô hình {mode_str} qua {n} cụm bản đồ ({n} × {episodes_per_cluster} = {total_maps} map chưa từng thấy)",
        fontsize=12.0,
        fontweight="bold",
        color="#1A222B",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.93])

    for path in fig_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, facecolor="white")
        print(f"[saved figure] {path}")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    eval_script = _ROOT / "scripts" / "c23_pipeline" / "04_evaluate_c23.py"

    tag = "c23_shield_5clusters" if args.safety_shield else "c23_5clusters"
    out_dir = Path(args.out_dir) if args.out_dir else (_ROOT / "evaluation" / "results" / tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    cluster_records = []
    for idx, s in enumerate(args.seeds, start=1):
        out_json = out_dir / f"cluster_{idx}_seed{s}.json"
        data = run_cluster_eval(eval_script, args, s, out_json)
        data["cluster_index"] = idx
        data["start_seed"] = s
        cluster_records.append(data)

    summary = summarize_clusters(cluster_records)
    summary_payload = {
        "model": "c23 + Safety Shield" if args.safety_shield else "c23",
        "checkpoint": args.checkpoint,
        "wm_checkpoint": args.wm_checkpoint or "bundled_in_checkpoint",
        "clusters": len(args.seeds),
        "episodes_per_cluster": args.episodes,
        "total_maps": len(args.seeds) * args.episodes,
        "start_seeds": args.seeds,
        "summary": summary,
    }
    summary_path = out_dir / "summary_5clusters.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[saved summary] {summary_path}")

    total_maps = len(args.seeds) * args.episodes
    print(f"\n================ TỔNG HỢP {len(args.seeds)} CỤM ({total_maps} BẢN ĐỒ) ================")
    for label, key, scale, unit in [
        ("Success Rate     ", "success_rate", 100.0, "%"),
        ("Route Completion ", "mean_route_completion", 100.0, "%"),
        ("Crash Rate       ", "crash_rate", 100.0, "%"),
        ("Out-of-Road Rate ", "out_of_road_rate", 100.0, "%"),
        ("Episode Return   ", "mean_episode_return", 1.0, ""),
    ]:
        m = summary[key]["mean"] * scale
        sd = summary[key]["std"] * scale
        mn = summary[key]["min"] * scale
        mx = summary[key]["max"] * scale
        print(f"{label}: {m:6.2f}{unit} ± {sd:5.2f}{unit}   (min={mn:.2f}{unit}, max={mx:.2f}{unit})")

    fig_name = f"{tag}_eval.png"
    default_fig = _ROOT / "docs" / "figures" / fig_name
    fig_paths = [Path(args.fig_out)] if args.fig_out else [default_fig, out_dir / fig_name]
    plot_clusters(cluster_records, summary, args.episodes, args.safety_shield, fig_paths)


if __name__ == "__main__":
    main()
