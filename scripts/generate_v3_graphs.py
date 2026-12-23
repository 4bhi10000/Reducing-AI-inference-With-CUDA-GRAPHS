"""Generate Version 3 publication-quality PNG charts from adaptive_v3_results.csv.

Preserves original Version 1 graphs in graphs/. Saves Version 3 graphs to
graphs/version_3/.

Run from project root:
    python scripts/generate_v3_graphs.py
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_CSV = BASE_DIR / "results" / "version_3" / "adaptive_v3_results.csv"
OUT_DIR = BASE_DIR / "graphs" / "version_3"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    if not RESULTS_CSV.exists():
        raise FileNotFoundError(f"Missing Version 3 results: {RESULTS_CSV}")

    df = pd.read_csv(RESULTS_CSV)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. End-to-End Latency Comparison at N=1000
    sub1000 = df[df["expected_repetitions"] == 1000]
    x = np.arange(len(sub1000))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width, sub1000["normal_wall_median_ms"], width, label="Always Normal CUDA", color="#2b5c8f")
    ax.bar(x, sub1000["graph_e2e_median_ms"], width, label="Always CUDA Graph (e2e)", color="#1f9d73")
    ax.bar(x + width, sub1000["adaptive_e2e_median_ms"], width, label="Adaptive Selection (e2e)", color="#d97706")
    ax.set_xticks(x)
    ax.set_xticklabels(sub1000["batch_size"].astype(str))
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Median End-to-End Latency (ms)")
    ax.set_title("Version 3: Three-Strategy Latency Comparison (N=1000, Dynamic Inputs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v3_latency_comparison_n1000.png", dpi=180)
    plt.close(fig)

    # 2. Adaptive Speedup Heatmap
    pivot = df.pivot(index="batch_size", columns="expected_repetitions", values="adaptive_speedup")
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(pivot.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns.astype(str))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index.astype(str))
    ax.set_xlabel("Expected Repetitions (N)")
    ax.set_ylabel("Batch Size")
    ax.set_title("Version 3: Adaptive End-to-End Speedup Heatmap (RTX 2050)")
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax.text(j, i, f"{pivot.values[i, j]:.2f}x", ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, label="Speedup (x)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v3_speedup_heatmap.png", dpi=180)
    plt.close(fig)

    # 3. Graph Preparation & Input-Update Overhead
    fig, ax = plt.subplots(figsize=(9, 5))
    for n_val in sorted(df["expected_repetitions"].unique()):
        sub = df[df["expected_repetitions"] == n_val]
        ax.plot(
            sub["batch_size"].astype(str),
            sub["input_update_total_median_ms"],
            marker="o",
            label=f"Input Update Total (N={n_val})",
        )
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Median Time (ms)")
    ax.set_title("Version 3: Dynamic Input-Update Overhead Across Batch Sizes")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v3_input_update_overhead.png", dpi=180)
    plt.close(fig)

    print("Generated Version 3 graphs in:", OUT_DIR)


if __name__ == "__main__":
    main()
