
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# =====================================================
# 1. PATHS AND CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = BASE_DIR / "graphs"

GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILE = RESULTS_DIR / "summary_results.csv"

if not CSV_FILE.exists():
    raise FileNotFoundError(
        f"Summary file not found: {CSV_FILE}"
    )

df = pd.read_csv(CSV_FILE)

print("=" * 65)
print("CUDA GRAPHS PERFORMANCE VISUALIZATION")
print("=" * 65)

print("\nLoaded benchmark results:")
print(df.to_string(index=False))


# =====================================================
# 2. EXTRACT DATA
# =====================================================

batch_sizes = df["batch_size"].astype(int).tolist()

normal_latency = df["normal_wall_median_ms"].tolist()
graph_latency = df["graph_wall_median_ms"].tolist()

normal_throughput = df[
    "normal_throughput_inputs_per_second"
].tolist()

graph_throughput = df[
    "graph_throughput_inputs_per_second"
].tolist()

speedups = df["wall_speedup"].tolist()

x = np.arange(len(batch_sizes))
width = 0.35


# =====================================================
# 3. GRAPH 1: LATENCY COMPARISON
# =====================================================

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(
    x - width / 2,
    normal_latency,
    width,
    label="Normal CUDA"
)

bars2 = ax.bar(
    x + width / 2,
    graph_latency,
    width,
    label="CUDA Graph"
)

ax.set_title(
    "Inference Latency Comparison",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel("Batch Size")
ax.set_ylabel("Median Wall-Clock Latency (ms)")

ax.set_xticks(x)
ax.set_xticklabels(batch_sizes)

ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

ax.bar_label(
    bars1,
    fmt="%.4f",
    padding=3,
    fontsize=8
)

ax.bar_label(
    bars2,
    fmt="%.4f",
    padding=3,
    fontsize=8
)

fig.tight_layout()

fig.savefig(
    GRAPHS_DIR / "latency_comparison.png",
    dpi=300
)

plt.close(fig)


# =====================================================
# 4. GRAPH 2: CUDA GRAPH SPEEDUP
# =====================================================

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    x,
    speedups,
    width=0.55,
    label="CUDA Graph speedup"
)

ax.set_title(
    "CUDA Graph Inference Speedup",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel("Batch Size")
ax.set_ylabel("Speedup (Normal CUDA / CUDA Graph)")

ax.set_xticks(x)
ax.set_xticklabels(batch_sizes)

ax.axhline(
    y=1,
    linestyle="--",
    label="Equal performance"
)

ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

ax.bar_label(
    bars,
    labels=[f"{v:.2f}x" for v in speedups],
    padding=4
)

fig.tight_layout()

fig.savefig(
    GRAPHS_DIR / "speedup.png",
    dpi=300
)

plt.close(fig)


# =====================================================
# 5. GRAPH 3: THROUGHPUT COMPARISON
# =====================================================

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(
    x - width / 2,
    normal_throughput,
    width,
    label="Normal CUDA"
)

bars2 = ax.bar(
    x + width / 2,
    graph_throughput,
    width,
    label="CUDA Graph"
)

ax.set_title(
    "Inference Throughput Comparison",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel("Batch Size")
ax.set_ylabel("Throughput (Inputs per Second)")

ax.set_xticks(x)
ax.set_xticklabels(batch_sizes)

ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

fig.tight_layout()

fig.savefig(
    GRAPHS_DIR / "throughput_comparison.png",
    dpi=300
)

plt.close(fig)


# =====================================================
# 6. PRINT FINAL PERFORMANCE TABLE
# =====================================================

print("\n" + "=" * 85)
print("FINAL PERFORMANCE COMPARISON")
print("=" * 85)

display_df = df[
    [
        "batch_size",
        "normal_wall_median_ms",
        "graph_wall_median_ms",
        "wall_speedup",
        "wall_latency_reduction_percent"
    ]
].copy()

print(
    display_df.to_string(
        index=False,
        float_format=lambda v: f"{v:.5f}"
    )
)

display_df.to_csv(
    RESULTS_DIR / "final_performance_table.csv",
    index=False
)


# =====================================================
# 7. COMPLETION
# =====================================================

print("\nGRAPHS GENERATED SUCCESSFULLY!")

print("\nSaved files:")

print(GRAPHS_DIR / "latency_comparison.png")
print(GRAPHS_DIR / "speedup.png")
print(GRAPHS_DIR / "throughput_comparison.png")

print(
    RESULTS_DIR / "final_performance_table.csv"
)

print("\nVISUALIZATION COMPLETED!")
