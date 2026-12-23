"""Generate Version 4.1 PNG charts in graphs/version_4_1/."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
V4_SUM = BASE_DIR / "results" / "version_4" / "adaptive_v4_summary.csv"
V41_SUM = BASE_DIR / "results" / "version_4_1" / "adaptive_v41_summary.csv"
B256_CSV = BASE_DIR / "results" / "version_4_1" / "adaptive_v41_b256_n1000_investigation.csv"
OUT_DIR = BASE_DIR / "graphs" / "version_4_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    if V4_SUM.exists() and V41_SUM.exists():
        s4 = pd.read_csv(V4_SUM)
        s41 = pd.read_csv(V41_SUM)
        fig, ax = plt.subplots(figsize=(8, 5))
        scenarios = ["first_use", "cached"]
        x = np.arange(len(scenarios))
        v4_acc = [float(s4[s4["execution_scenario"] == s]["accuracy_pct"].iloc[0]) for s in scenarios]
        v41_acc = [float(s41[s41["execution_scenario"] == s]["accuracy_pct"].iloc[0]) for s in scenarios]
        ax.bar(x - 0.18, v4_acc, 0.36, label="V4 (Sequential Cal)", color="#2b5c8f")
        ax.bar(x + 0.18, v41_acc, 0.36, label="V4.1 (Shared Cal)", color="#1f9d73")
        ax.set_xticks(x)
        ax.set_xticklabels(["First-Use", "Cached"])
        ax.set_ylim(0, 105)
        ax.set_ylabel("Selection Accuracy (%)")
        ax.set_title("V4 vs V4.1 Prediction Selection Accuracy (RTX 2050)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT_DIR / "v4_vs_v41_accuracy.png", dpi=180)
        plt.close(fig)

    if B256_CSV.exists():
        b_df = pd.read_csv(B256_CSV)
        fig, ax = plt.subplots(figsize=(9, 5))
        for sess in sorted(b_df["session"].unique()):
            sub = b_df[b_df["session"] == sess]
            ax.plot(sub["trial"], sub["trial_first_use_speedup"], marker="o", label=f"Session {sess} (Pred {sub['cal_first_use_pred_speedup'].iloc[0]:.2f}x)")
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("Trial")
        ax.set_ylabel("First-Use Speedup (x)")
        ax.set_title("V4.1 B=256, N=1000 Repeated Sessions: First-Use Speedup Stability")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT_DIR / "v41_b256_n1000_stability.png", dpi=180)
        plt.close(fig)

    print("Generated Version 4.1 graphs in:", OUT_DIR)


if __name__ == "__main__":
    main()
