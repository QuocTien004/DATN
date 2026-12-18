"""Render the four archived 1,400-step comparisons from individual episodes."""
import json
import statistics
from pathlib import Path


def summarize(folder: Path) -> str:
    rows = ["| Hệ thống | Shield ngoài | Về đích | Tiến độ trung bình | Va chạm xe | Ra khỏi đường |",
            "|---|---|---:|---:|---:|---:|"]
    for policy, label in (("c23", "c23"), ("ppo", "PPO")):
        for mode, shield in (("pure", "Tắt"), ("shield", "Bật")):
            name = f"baseline_{policy}_{mode}.json"
            data = json.loads((folder / name).read_text(encoding="utf-8"))
            episodes = data["episodes"]
            if data["horizon"] != 1400 or sorted(e["seed"] for e in episodes) != list(range(10000, 10020)):
                raise ValueError(f"{name} does not match the fixed 20-map protocol")
            if data.get("safety_shield", mode == "shield") != (mode == "shield"):
                raise ValueError(f"Unexpected shield setting in {name}")
            route = statistics.mean(e["route_completion"] for e in episodes)
            progress = f"{route:.2%}".replace(".", ",")
            finished, crash, road = (sum(int(e[k]) for e in episodes)
                                     for k in ("success", "crash_vehicle", "out_of_road"))
            rows.append(f"| [{label}](evaluation/results/{name}) | {shield} | {finished}/20 | "
                        f"{progress} | {crash} | {road} |")
    return "\n".join(rows)


if __name__ == "__main__":
    print(summarize(Path(__file__).resolve().parents[2] / "evaluation/results"))
