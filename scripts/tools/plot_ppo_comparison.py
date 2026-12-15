#!/usr/bin/env python
"""Generate academic comparison figure: Model-Free PPO vs Proposed World Model (c23)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> None:
    root = next(p for p in Path(__file__).resolve().parents if (p / "models").is_dir() and (p / "envs").is_dir())
    ppo_log = root / "logs/ppo_baseline/metrics.jsonl"
    ppo_pure_path = root / "evaluation/results/baseline_ppo_pure.json"
    c23_pure_path = root / "evaluation/results/baseline_c23_pure.json"
    c23_shield_path = root / "evaluation/results/baseline_c23_shield.json"

    rows = _load_jsonl(ppo_log)
    eval_steps, eval_sr, eval_rc = [], [], []
    for r in rows:
        if "eval/success_rate" in r:
            eval_steps.append(float(r.get("env_steps", r.get("step", 0))) / 1000.0)
            eval_sr.append(float(r["eval/success_rate"]) * 100.0)
            eval_rc.append(float(r["eval/mean_route_completion"]) * 100.0)

    ppo_pure = json.loads(ppo_pure_path.read_text(encoding="utf-8"))["aggregate"]
    c23_pure = json.loads(c23_pure_path.read_text(encoding="utf-8"))["aggregate"]
    c23_shield = json.loads(c23_shield_path.read_text(encoding="utf-8"))["aggregate"]

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.3), gridspec_kw={"width_ratios": [1.0, 1.38]})

    # Panel A: PPO On-Policy Learning Curve on Hold-out Maps
    if eval_steps:
        ax1.plot(eval_steps, eval_rc, marker="o", lw=2.2, color="#2563EB", label="PPO Route Completion (%)")
        ax1.plot(eval_steps, eval_sr, marker="s", lw=2.2, color="#DC2626", label="PPO Success Rate (%)")
        best_idx = int(np.argmax(eval_sr))
        ax1.scatter(
            [eval_steps[best_idx]],
            [eval_sr[best_idx]],
            s=95,
            color="#B91C1C",
            edgecolors="gold",
            linewidths=1.8,
            zorder=6,
        )
        ax1.annotate(
            f"Best: {eval_sr[best_idx]:.1f}%",
            xy=(eval_steps[best_idx], eval_sr[best_idx]),
            xytext=(-14, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#991B1B",
        )
        ax1.annotate(
            f"{eval_rc[best_idx]:.1f}%",
            xy=(eval_steps[best_idx], eval_rc[best_idx]),
            xytext=(-8, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#1D4ED8",
        )
    ax1.axhline(
        float(c23_pure["success_rate"]) * 100.0,
        color="#059669",
        ls="--",
        lw=1.8,
        label=f"Proposed c23 Pure ({c23_pure['success_rate']*100:.0f}%)",
    )
    ax1.axhline(
        float(c23_shield["success_rate"]) * 100.0,
        color="#0F766E",
        ls=":",
        lw=1.8,
        label=f"Proposed c23 + Shield ({c23_shield['success_rate']*100:.0f}%)",
    )
    ax1.set_title("(a) Đường cong Hội tụ PPO trên 20 Hold-out Maps")
    ax1.set_xlabel("Số bước tương tác môi trường (×10³ env steps)")
    ax1.set_ylabel("Tỉ lệ (%)")
    ax1.set_ylim(-3, 108)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.02, 0.77), fontsize=8.5, framealpha=0.95)

    # Panel B: Standard Academic Benchmark Progression (PPO Baseline vs Proposed Ours)
    models = [
        "PPO Model-Free\n(Baseline — Best 205k)",
        "Proposed c23 Pure\n(Ours — Tắt Shield)",
        "Proposed c23 + Shield\n(Ours Full — Bật Shield)",
    ]
    sr_vals = [
        float(ppo_pure["success_rate"]) * 100.0,
        float(c23_pure["success_rate"]) * 100.0,
        float(c23_shield["success_rate"]) * 100.0,
    ]
    rc_vals = [
        float(ppo_pure["mean_route_completion"]) * 100.0,
        float(c23_pure["mean_route_completion"]) * 100.0,
        float(c23_shield["mean_route_completion"]) * 100.0,
    ]
    oor_vals = [
        float(ppo_pure["out_of_road_rate"]) * 100.0,
        float(c23_pure["out_of_road_rate"]) * 100.0,
        float(c23_shield["out_of_road_rate"]) * 100.0,
    ]
    crash_vals = [
        float(ppo_pure["crash_vehicle_rate"]) * 100.0,
        float(c23_pure["crash_vehicle_rate"]) * 100.0,
        float(c23_shield["crash_vehicle_rate"]) * 100.0,
    ]

    x = np.arange(len(models))
    w = 0.19
    b1 = ax2.bar(x - 1.5 * w, sr_vals, w, label="Success Rate (%) ↑", color="#1E3A8A")
    b2 = ax2.bar(x - 0.5 * w, rc_vals, w, label="Route Completion (%) ↑", color="#0EA5E9")
    b3 = ax2.bar(x + 0.5 * w, oor_vals, w, label="Out-of-Road Rate (%) ↓", color="#F97316")
    b4 = ax2.bar(x + 1.5 * w, crash_vals, w, label="Crash Rate (%) ↓", color="#DC2626")
    ax2.axvline(0.5, color="#64748B", linestyle="--", linewidth=1.4, alpha=0.8)
    ax2.text(
        0.0,
        109.0,
        "Đối chuẩn (Baseline)",
        ha="center",
        va="center",
        fontsize=8.9,
        fontweight="bold",
        color="#334155",
    )
    ax2.text(
        1.5,
        109.0,
        "Kiến trúc Đề xuất (Proposed Ours)",
        ha="center",
        va="center",
        fontsize=8.9,
        fontweight="bold",
        color="#0F766E",
    )

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
            )

    ax2.set_title("(b) Đối sánh Hiệu năng trên 20 Bản đồ Kiểm thử Lạ (Seeds 10000–10019)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=8.7)
    ax2.set_ylabel("Tỉ lệ (%)")
    ax2.set_ylim(0, 118)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.90), fontsize=8.4, framealpha=0.92)

    fig.tight_layout()
    out_fig = root / "docs/figures/chart5_ppo_comparison.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=220)
    plt.close(fig)
    print(f"[Plot] Saved {out_fig}")


if __name__ == "__main__":
    main()
