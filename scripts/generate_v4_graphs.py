"""Generate Version 4 PNG charts in graphs/version_4/ without touching V1-V3 graphs."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
V4_CSV = BASE_DIR / "results" / "version_4" / "adaptive_v4_results.csv"
OUT_DIR = BASE_DIR / "graphs" / "version_4"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    if not V4_CSV.exists():
        raise FileNotFoundError(f"Missing V4 results: {V4_CSV}")

    df = pd.read_csv(V4_CSV)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Predicted vs Actual Graph Latency (First-Use, N=10 and N=100)
    fu = df[df["execution_scenario"] == "first_use"]
    sub = fu[fu["expected_repetitions"].isin([10, 100])]
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"B{int(r.batch_size)}-N{int(r.expected_repetitions)}" for _, r in sub.iterrows()]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, sub["graph_predicted_latency_ms"], w, label="Predicted Graph (First-Use)", color="#2b5c8f")
    ax.bar(x + w / 2, sub["graph_actual_latency_ms"], w, label="Actual Graph (First-Use)", color="#1f9d73")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Median Latency (ms)")
    ax.set_title("Version 4: Predicted vs Actual First-Use CUDA Graph Latency (N=10, N=100)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v4_predicted_vs_actual_first_use.png", dpi=180)
    plt.close(fig)

    # 2. First-Use vs Cached Speedup across Batch Sizes (N=1000)
    n1000 = df[df["expected_repetitions"] == 1000]
    fu1000 = n1000[n1000["execution_scenario"] == "first_use"]
    ca1000 = n1000[n1000["execution_scenario"] == "cached"]
    x = np.arange(len(fu1000))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 0.18, fu1000["actual_speedup"], 0.36, label="First-Use Speedup", color="#d97706")
    ax.bar(x + 0.18, ca1000["actual_speedup"], 0.36, label="Cached Speedup", color="#1f9d73")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(fu1000["batch_size"].astype(str))
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Actual Speedup vs Normal CUDA (x)")
    ax.set_title("Version 4: First-Use vs Cached CUDA Graph Speedup (N=1000)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v4_first_use_vs_cached_n1000.png", dpi=180)
    plt.close(fig)

    print("Generated Version 4 graphs in:", OUT_DIR)


if __name__ == "__main__":
    main()
