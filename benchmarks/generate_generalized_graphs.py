"""Generate multi-workload performance and decision accuracy charts in graphs/generalized/."""

from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RES_ROOT = BASE_DIR / "results" / "generalized"
DEFAULT_OUT_ROOT = BASE_DIR / "graphs" / "generalized"


def plot_workload(workload: str, df: pd.DataFrame, out_root: Path = DEFAULT_OUT_ROOT, gpu_label: str = "") -> None:
    out_dir = out_root / workload
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    suffix = f" ({gpu_label})" if gpu_label else ""

    # 1. Latency comparison at N=1000
    sub = df[df["expected_replays"] == df["expected_replays"].max()]
    x = np.arange(len(sub))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, sub["normal_wall_median_ms"], w, label="Normal CUDA", color="#2b5c8f")
    ax.bar(x + w / 2, sub["graph_e2e_wall_median_ms"], w, label="CUDA Graph (e2e)", color="#1f9d73")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["batch_size"].astype(str))
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Median End-to-End Latency (ms)")
    ax.set_title(f"{workload.upper()}: Latency Comparison (N={int(sub['expected_replays'].iloc[0])}){suffix}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{workload}_latency_comparison.png", dpi=180)
    plt.close(fig)

    # 2. Speedup comparison across batch sizes & N
    fig, ax = plt.subplots(figsize=(8, 5))
    for n_val in sorted(df["expected_replays"].unique()):
        n_sub = df[df["expected_replays"] == n_val]
        ax.plot(n_sub["batch_size"].astype(str), n_sub["actual_speedup"], marker="o", label=f"N={int(n_val)}")
    ax.axhline(1.0, color="gray", linestyle="--")
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Actual Speedup (x)")
    ax.set_title(f"{workload.upper()}: CUDA Graph End-to-End Speedup{suffix}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{workload}_speedup_comparison.png", dpi=180)
    plt.close(fig)

    # 3. Throughput comparison at max N
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, sub["normal_throughput_samples_s"], w, label="Normal CUDA", color="#2b5c8f")
    ax.bar(x + w / 2, sub["graph_e2e_throughput_samples_s"], w, label="CUDA Graph (e2e)", color="#1f9d73")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["batch_size"].astype(str))
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Throughput (samples/sec)")
    ax.set_title(f"{workload.upper()}: Throughput Comparison (N={int(sub['expected_replays'].iloc[0])}){suffix}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{workload}_throughput_comparison.png", dpi=180)
    plt.close(fig)

    # 4. Execution strategy selection map
    pivot = df.pivot(index="batch_size", columns="expected_replays", values="selected_strategy")
    num_map = pivot.replace({"Normal CUDA": 0, "CUDA Graph": 1}).to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.imshow(num_map, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns.astype(str))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index.astype(str))
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            label = "Graph" if num_map[i, j] == 1 else "Normal"
            ax.text(j, i, label, ha="center", va="center", color="black", fontweight="bold")
    ax.set_xlabel("Expected Replays (N)")
    ax.set_ylabel("Batch Size")
    ax.set_title(f"{workload.upper()}: Adaptive Strategy Selection{suffix}")
    fig.tight_layout()
    fig.savefig(out_dir / f"{workload}_strategy_selection.png", dpi=180)
    plt.close(fig)


def generate_generalized_graphs(
    results_root: Path = DEFAULT_RES_ROOT,
    graphs_root: Path = DEFAULT_OUT_ROOT,
    gpu_label: str = "",
) -> None:
    graphs_root.mkdir(parents=True, exist_ok=True)
    frames = []
    for workload in ("mlp", "cnn", "transformer"):
        csv_path = results_root / workload / f"{workload}_results.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            plot_workload(workload, df, out_root=graphs_root, gpu_label=gpu_label)
            frames.append(df)

    if frames:
        all_df = pd.concat(frames, ignore_index=True)
        acc = all_df.groupby("workload", as_index=False)["decision_correct"].mean()
        acc["accuracy_pct"] = acc["decision_correct"] * 100.0
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(acc["workload"].str.upper(), acc["accuracy_pct"], color=["#2b5c8f", "#1f9d73", "#d97706"][: len(acc)])
        ax.set_ylim(0, 105)
        ax.set_ylabel("Decision Accuracy (%)")
        suffix = f" ({gpu_label})" if gpu_label else ""
        ax.set_title(f"Cross-Workload Adaptive Decision Accuracy{suffix}")
        for idx, row in acc.iterrows():
            ax.text(idx, row["accuracy_pct"] + 2, f"{row['accuracy_pct']:.1f}%", ha="center")
        fig.tight_layout()
        fig.savefig(graphs_root / "cross_workload_decision_accuracy.png", dpi=180)
        plt.close(fig)
        print("Generated generalized charts in:", graphs_root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate generalized workload performance charts.")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RES_ROOT)
    parser.add_argument("--graphs-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--gpu-label", type=str, default="")
    args = parser.parse_args()
    generate_generalized_graphs(args.results_root, args.graphs_root, args.gpu_label)


if __name__ == "__main__":
    main()
