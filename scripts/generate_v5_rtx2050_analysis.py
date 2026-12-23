"""V5 Stage 4C-4 — RTX 2050 Analysis & 15-Graph Generator.

Strictly read-only on:
- results/v5/rtx2050/
- results/v5/rtx2050/evaluation/
- profiles/rtx2050/v5_calibration_v2.json

Outputs 15 PNG graphs under graphs/v5/rtx2050/ and prints exact verified summary tables.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
CAL_DIR = BASE_DIR / "results" / "v5" / "rtx2050"
EVAL_DIR = CAL_DIR / "evaluation"
PROFILE_PATH = BASE_DIR / "profiles" / "rtx2050" / "v5_calibration_v2.json"
OUT_DIR = BASE_DIR / "graphs" / "v5" / "rtx2050"

ARCHS = ("mlp_baseline", "cnn_baseline", "transformer_baseline")
ARCH_LABELS = {
    "mlp_baseline": "MLP Baseline",
    "cnn_baseline": "CNN Baseline",
    "transformer_baseline": "Transformer Baseline",
}
ARCH_COLORS = {
    "mlp_baseline": "#1f77b4",
    "cnn_baseline": "#ff7f0e",
    "transformer_baseline": "#2ca02c",
}
BATCHES = (4, 32, 128)
REPLAYS = (1, 10, 100, 1000)


def _load_data():
    summary = json.loads((EVAL_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    val_ev = json.loads((EVAL_DIR / "validation_evidence.json").read_text(encoding="utf-8"))
    with open(EVAL_DIR / "v5_deval_results.csv", encoding="utf-8") as f:
        res_rows = list(csv.DictReader(f))
    with open(EVAL_DIR / "v5_deval_raw_trials.csv", encoding="utf-8") as f:
        raw_eval = list(csv.DictReader(f))
    with open(EVAL_DIR / "gpu_telemetry_1hz.csv", encoding="utf-8") as f:
        tel_rows = list(csv.DictReader(f))
    with open(CAL_DIR / "residuals" / "v5_observations.csv", encoding="utf-8") as f:
        cal_obs = list(csv.DictReader(f))
    return summary, profile, val_ev, res_rows, raw_eval, tel_rows, cal_obs


def _save(fig, name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / name
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    summary, profile, val_ev, res_rows, raw_eval, tel_rows, cal_obs = _load_data()

    # Parse numeric fields in res_rows
    for r in res_rows:
        r["batch_size"] = int(r["batch_size"])
        r["expected_replays"] = int(r["expected_replays"])
        for k in (
            "actual_normal_ms", "actual_graph_cached_ms", "actual_capture_ms", "actual_graph_e2e_ms",
            "actual_speedup", "regret_ms", "pred_normal_lower_ms", "pred_normal_upper_ms",
            "pred_graph_lower_ms", "pred_graph_upper_ms", "rel_diff_pct",
        ):
            r[k] = float(r[k]) if r[k] not in ("", "None", None) else math.nan
        for k in ("decision_correct", "effectively_tied", "pred_normal_interval_hit", "pred_graph_interval_hit"):
            r[k] = str(r[k]).lower() == "true"

    # 01: Normal vs Graph E2E Latency (B x Arch @ N=100)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)
    for ax, arch in zip(axes, ARCHS):
        sub = [r for r in res_rows if r["variant_name"] == arch and r["expected_replays"] == 100]
        sub.sort(key=lambda x: x["batch_size"])
        bs = [str(r["batch_size"]) for r in sub]
        x = np.arange(len(bs))
        w = 0.35
        ax.bar(x - w / 2, [r["actual_normal_ms"] for r in sub], w, label="Normal CUDA", color="#4c72b0")
        ax.bar(x + w / 2, [r["actual_graph_e2e_ms"] for r in sub], w, label="CUDA Graph E2E", color="#55a868")
        ax.set_title(ARCH_LABELS[arch])
        ax.set_xticks(x)
        ax.set_xticklabels([f"B={b}" for b in bs])
        ax.set_ylabel("Latency (ms)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("RTX 2050 D_eval: Normal CUDA vs CUDA Graph End-to-End Latency (N=100)\nSource: results/v5/rtx2050/evaluation/v5_deval_results.csv")
    _save(fig, "01_normal_vs_graph_e2e_latency.png")

    # 02: Latency vs Replay Count (log-log, B=32 across 3 archs)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, arch in zip(axes, ARCHS):
        sub = [r for r in res_rows if r["variant_name"] == arch and r["batch_size"] == 32]
        sub.sort(key=lambda x: x["expected_replays"])
        ns = [r["expected_replays"] for r in sub]
        ax.loglog(ns, [r["actual_normal_ms"] for r in sub], "o-", label="Normal CUDA", color="#4c72b0")
        ax.loglog(ns, [r["actual_graph_e2e_ms"] for r in sub], "s-", label="CUDA Graph E2E", color="#55a868")
        ax.set_title(f"{ARCH_LABELS[arch]} (B=32)")
        ax.set_xlabel("Expected Replays (N)")
        ax.set_ylabel("Total Latency (ms)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("RTX 2050 D_eval: Total Latency vs Replay Count at B=32\nSource: results/v5/rtx2050/evaluation/v5_deval_results.csv")
    _save(fig, "02_latency_vs_replay_count.png")

    # 03: Graph Capture/Setup Overhead
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(BATCHES))
    w = 0.25
    for idx, arch in enumerate(ARCHS):
        vals = []
        for b in BATCHES:
            r = next(x for x in res_rows if x["variant_name"] == arch and x["batch_size"] == b and x["expected_replays"] == 100)
            vals.append(r["actual_capture_ms"])
        ax.bar(x + (idx - 1) * w, vals, w, label=ARCH_LABELS[arch], color=ARCH_COLORS[arch])
    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in BATCHES])
    ax.set_ylabel("Graph Capture / Setup Time (ms)")
    ax.set_title("RTX 2050 D_eval: CUDA Graph Capture Overhead by Architecture & Batch Size\nSource: results/v5/rtx2050/evaluation/v5_deval_results.csv")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save(fig, "03_graph_capture_setup_overhead.png")

    # 04: Graph Replay-Only vs Normal Latency (per-replay us at N=100)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, arch in zip(axes, ARCHS):
        sub = [r for r in res_rows if r["variant_name"] == arch and r["expected_replays"] == 100]
        sub.sort(key=lambda x: x["batch_size"])
        x = np.arange(len(sub))
        w = 0.35
        ln_us = [r["actual_normal_ms"] * 1000.0 / 100.0 for r in sub]
        lg_us = [r["actual_graph_cached_ms"] * 1000.0 / 100.0 for r in sub]
        ax.bar(x - w / 2, ln_us, w, label="Normal per-replay (µs)", color="#4c72b0")
        ax.bar(x + w / 2, lg_us, w, label="Graph replay-only (µs)", color="#dd8452")
        ax.set_xticks(x)
        ax.set_xticklabels([f"B={r['batch_size']}" for r in sub])
        ax.set_title(ARCH_LABELS[arch])
        ax.set_ylabel("Per-Replay Latency (µs)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("RTX 2050 D_eval: Per-Replay Normal vs Cached Graph Replay Latency (N=100)\nSource: results/v5/rtx2050/evaluation/v5_deval_results.csv")
    _save(fig, "04_graph_replay_vs_normal_latency.png")

    # 05: Predicted vs Actual Latency (HIGH, B in {4, 32})
    high_rows = [r for r in res_rows if r["confidence"] == "HIGH"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (title, act_key, lo_key, hi_key) in zip(
        axes,
        [
            ("Normal CUDA Total Cost (HIGH, B∈{4,32})", "actual_normal_ms", "pred_normal_lower_ms", "pred_normal_upper_ms"),
            ("Graph E2E Total Cost (HIGH, B∈{4,32})", "actual_graph_e2e_ms", "pred_graph_lower_ms", "pred_graph_upper_ms"),
        ],
    ):
        for arch in ARCHS:
            sub = [r for r in high_rows if r["variant_name"] == arch]
            pts = [math.sqrt(r[lo_key] * r[hi_key]) for r in sub]
            acts = [r[act_key] for r in sub]
            ax.loglog(pts, acts, "o", label=ARCH_LABELS[arch], color=ARCH_COLORS[arch], alpha=0.85)
        lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
        ax.loglog(lims, lims, "k--", alpha=0.5, label="y = x")
        ax.set_title(title)
        ax.set_xlabel("Predicted Point Cost (ms)")
        ax.set_ylabel("Actual Measured Cost (ms)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("RTX 2050 D_eval: Predicted vs Actual Total Cost (HIGH Confidence)\nSource: results/v5/rtx2050/evaluation/v5_deval_results.csv")
    _save(fig, "05_predicted_vs_actual_latency.png")

    # 06: Prediction Interval Coverage
    fig, ax = plt.subplots(figsize=(9, 4.8))
    cats = ["All D_eval (n=36)", "HIGH (B∈{4,32}, n=24)", "B=4 (n=12)", "B=32 (n=12)"]
    subsets = [
        res_rows,
        high_rows,
        [r for r in res_rows if r["batch_size"] == 4],
        [r for r in res_rows if r["batch_size"] == 32],
    ]
    n_cov = [100.0 * sum(1 for r in s if r["pred_normal_interval_hit"]) / len(s) for s in subsets]
    g_cov = [100.0 * sum(1 for r in s if r["pred_graph_interval_hit"]) / len(s) for s in subsets]
    j_cov = [100.0 * sum(1 for r in s if r["pred_normal_interval_hit"] and r["pred_graph_interval_hit"]) / len(s) for s in subsets]
    x = np.arange(len(cats))
    w = 0.25
    ax.bar(x - w, n_cov, w, label="Normal CUDA Coverage %", color="#4c72b0")
    ax.bar(x, g_cov, w, label="Graph E2E Coverage %", color="#55a868")
    ax.bar(x + w, j_cov, w, label="Joint Coverage %", color="#c44e52")
    ax.axhline(90.0, color="black", linestyle="--", linewidth=1, label="Nominal 90% Target")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Empirical Coverage (%)")
    ax.set_title("RTX 2050 D_eval: Split-Conformal Prediction Interval Coverage\nSource: results/v5/rtx2050/evaluation/v5_deval_results.csv")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, "06_prediction_interval_coverage.png")

    # 07: Decision Accuracy by Architecture
    fig, ax = plt.subplots(figsize=(8, 4.5))
    vals = [summary["by_architecture"][a]["accuracy_pct"] for a in ARCHS]
    bars = ax.bar([ARCH_LABELS[a] for a in ARCHS], vals, color=[ARCH_COLORS[a] for a in ARCHS])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Decision Accuracy (%)")
    ax.set_title("RTX 2050 D_eval: Decision Accuracy by Architecture\nSource: results/v5/rtx2050/evaluation/evaluation_summary.json")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "07_decision_accuracy_by_architecture.png")

    # 08: Decision Accuracy by Batch Size
    fig, ax = plt.subplots(figsize=(8, 4.5))
    vals = [summary["by_batch_size"][str(b)]["accuracy_pct"] for b in BATCHES]
    bars = ax.bar([f"B={b}\n({'HIGH' if b < 128 else 'LOW extrap'})" for b in BATCHES], vals, color=["#55a868", "#4c72b0", "#8172b3"])
    for b_bar, v in zip(bars, vals):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, v + 1.5, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Decision Accuracy (%)")
    ax.set_title("RTX 2050 D_eval: Decision Accuracy by Batch Size\nSource: results/v5/rtx2050/evaluation/evaluation_summary.json")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "08_decision_accuracy_by_batch_size.png")

    # 09: Decision Accuracy by Replay Count
    fig, ax = plt.subplots(figsize=(8, 4.5))
    vals = [summary["by_replay_count"][str(n)]["accuracy_pct"] for n in REPLAYS]
    bars = ax.bar([f"N={n}" for n in REPLAYS], vals, color="#4c72b0")
    for b_bar, v in zip(bars, vals):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, v + 1.5, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Decision Accuracy (%)")
    ax.set_title("RTX 2050 D_eval: Decision Accuracy by Replay Count\nSource: results/v5/rtx2050/evaluation/evaluation_summary.json")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "09_decision_accuracy_by_replay_count.png")

    # 10: Harmful vs Conservative Decisions
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ov = summary["overall"]
    labels = ["Correct Graph", "Correct Normal", "Conservative Normal", "Harmful Graph"]
    counts = [ov["correct_graph"], ov["correct_normal"], ov["conservative_normal"], ov["harmful_graph"]]
    colors = ["#55a868", "#4c72b0", "#dd8452", "#c44e52"]
    bars = ax.bar(labels, counts, color=colors)
    for b_bar, c in zip(bars, counts):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, c + 0.3, str(c), ha="center", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(counts) + 4)
    ax.set_ylabel("Configuration Count (out of 36)")
    ax.set_title("RTX 2050 D_eval: Decision Outcomes (0 Harmful Graph Selections)\nSource: results/v5/rtx2050/evaluation/evaluation_summary.json")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "10_harmful_vs_conservative_decisions.png")

    # 11: Regret by Architecture
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    high_reg = [sum(r["regret_ms"] for r in res_rows if r["variant_name"] == a and r["confidence"] == "HIGH") for a in ARCHS]
    low_reg = [sum(r["regret_ms"] for r in res_rows if r["variant_name"] == a and r["confidence"] == "LOW") for a in ARCHS]
    x = np.arange(len(ARCHS))
    ax.bar(x, high_reg, label="HIGH Confidence Regret (ms)", color="#dd8452")
    ax.bar(x, low_reg, bottom=high_reg, label="LOW Extrapolation Regret (ms)", color="#8172b3")
    for i, (h, l) in enumerate(zip(high_reg, low_reg)):
        ax.text(i, h + l + 12, f"{h + l:.1f} ms", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([ARCH_LABELS[a] for a in ARCHS])
    ax.set_ylabel("Total Regret (ms)")
    ax.set_title("RTX 2050 D_eval: Total Regret by Architecture (HIGH vs LOW)\nSource: results/v5/rtx2050/evaluation/v5_deval_results.csv")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save(fig, "11_regret_by_architecture.png")

    # 12: Regret by Replay Count
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    vals = [summary["by_replay_count"][str(n)]["total_regret_ms"] for n in REPLAYS]
    bars = ax.bar([f"N={n}" for n in REPLAYS], vals, color="#c44e52")
    for b_bar, v in zip(bars, vals):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, v + 18, f"{v:.1f} ms", ha="center", fontsize=9)
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_ylabel("Total Regret (ms)")
    ax.set_title("RTX 2050 D_eval: Total Regret by Replay Count\nSource: results/v5/rtx2050/evaluation/evaluation_summary.json")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "12_regret_by_replay_count.png")

    # 13: Confidence Distribution
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    cd = ov["confidence_distribution"]
    lvls = ["HIGH", "MEDIUM", "LOW"]
    cnts = [cd.get(l, 0) for l in lvls]
    bars = ax.bar(lvls, cnts, color=["#55a868", "#dd8452", "#8172b3"])
    for b_bar, c in zip(bars, cnts):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, c + 0.5, str(c), ha="center", fontsize=10)
    ax.set_ylim(0, 28)
    ax.set_ylabel("Configuration Count")
    ax.set_title("RTX 2050 D_eval: Confidence Level Distribution (n=36)\nSource: results/v5/rtx2050/evaluation/evaluation_summary.json")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "13_confidence_distribution.png")

    # 14: Graph Selection Rate vs Actual Graph-Win Rate
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(ARCHS))
    w = 0.35
    sel_rates = [summary["by_architecture"][a]["graph_selection_rate_pct"] for a in ARCHS]
    win_rates = [summary["by_architecture"][a]["actual_graph_win_rate_pct"] for a in ARCHS]
    ax.bar(x - w / 2, sel_rates, w, label="V5 Graph Selection Rate %", color="#55a868")
    ax.bar(x + w / 2, win_rates, w, label="Actual Graph Win Rate %", color="#4c72b0")
    ax.set_xticks(x)
    ax.set_xticklabels([ARCH_LABELS[a] for a in ARCHS])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("RTX 2050 D_eval: V5 Graph Selection Rate vs Actual Graph Win Rate\nSource: results/v5/rtx2050/evaluation/evaluation_summary.json")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save(fig, "14_graph_selection_vs_actual_win_rate.png")

    # 15: GPU Memory and Utilization During Evaluation
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    t_idx = np.arange(len(tel_rows))
    mem = [float(r["mem_used_mib"]) for r in tel_rows]
    util = [float(r["util_gpu_pct"]) for r in tel_rows]
    temp = [float(r["temp_c"]) for r in tel_rows]
    axes[0].plot(t_idx, mem, color="#4c72b0", label="System GPU Memory Used (MiB)")
    axes[0].set_ylabel("Memory Used (MiB)")
    axes[0].set_title("RTX 2050 D_eval: 1 Hz GPU Memory, Utilization & Temperature (282 samples)\nSource: results/v5/rtx2050/evaluation/gpu_telemetry_1hz.csv")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    ax2 = axes[1].twinx()
    axes[1].plot(t_idx, util, color="#55a868", label="GPU Utilization (%)")
    ax2.plot(t_idx, temp, color="#c44e52", alpha=0.8, label="Temperature (°C)")
    axes[1].set_ylabel("GPU Utilization (%)")
    ax2.set_ylabel("Temperature (°C)")
    axes[1].set_xlabel("Telemetry Sample Index (~1 Hz)")
    axes[1].grid(alpha=0.3)
    _save(fig, "15_gpu_memory_and_utilization.png")

    # Print verified analytical tables for report
    print("=== EMPIRICAL BREAK-EVEN & SPEEDUP MATRIX (D_eval N=100) ===")
    for arch in ARCHS:
        for b in BATCHES:
            r1 = next(x for x in res_rows if x["variant_name"] == arch and x["batch_size"] == b and x["expected_replays"] == 1)
            r10 = next(x for x in res_rows if x["variant_name"] == arch and x["batch_size"] == b and x["expected_replays"] == 10)
            r100 = next(x for x in res_rows if x["variant_name"] == arch and x["batch_size"] == b and x["expected_replays"] == 100)
            r1000 = next(x for x in res_rows if x["variant_name"] == arch and x["batch_size"] == b and x["expected_replays"] == 1000)
            ln_us = r100["actual_normal_ms"] * 1000.0 / 100.0
            lg_us = r100["actual_graph_cached_ms"] * 1000.0 / 100.0
            cs_ms = r100["actual_capture_ms"]
            n_star = (cs_ms * 1000.0 / (ln_us - lg_us)) if ln_us > lg_us else float("inf")
            print(f"{arch} B={b}: Ln={ln_us:.1f}us Lg={lg_us:.1f}us Cs={cs_ms:.3f}ms N*={n_star:.1f} | Spd: {r1['actual_speedup']:.3f}x, {r10['actual_speedup']:.3f}x, {r100['actual_speedup']:.3f}x, {r1000['actual_speedup']:.3f}x")

    print("\n=== TRIAL CV% BY REPLAY COUNT ===")
    by_cfg = defaultdict(list)
    for tr in raw_eval:
        by_cfg[(tr["observation_id"], int(tr["expected_replays"]))].append(tr)
    for n in REPLAYS:
        n_cvs, g_cvs = [], []
        for (oid, rn), trs in by_cfg.items():
            if rn != n:
                continue
            nw = [float(x["normal_wall_ms"]) for x in trs]
            ge = [float(x["graph_e2e_wall_ms"]) for x in trs]
            n_cvs.append(100.0 * np.std(nw, ddof=1) / np.mean(nw))
            g_cvs.append(100.0 * np.std(ge, ddof=1) / np.mean(ge))
        print(f"N={n}: Normal med CV={np.median(n_cvs):.2f}% (max {np.max(n_cvs):.2f}%), Graph E2E med CV={np.median(g_cvs):.2f}% (max {np.max(g_cvs):.2f}%)")

    print("\n=== HIGH POINT PREDICTION SIGNED & ABS LOG RESIDUALS (n=8/arch) ===")
    for arch in ARCHS:
        sub = [r for r in high_rows if r["variant_name"] == arch]
        rn = [math.log(r["actual_normal_ms"] / math.sqrt(r["pred_normal_lower_ms"] * r["pred_normal_upper_ms"])) for r in sub]
        rg = [math.log(r["actual_graph_e2e_ms"] / math.sqrt(r["pred_graph_lower_ms"] * r["pred_graph_upper_ms"])) for r in sub]
        print(f"{arch}: Normal med|r|={np.median(np.abs(rn)):.3f} (med r={np.median(rn):+.3f}), GraphE2E med|r|={np.median(np.abs(rg)):.3f} (med r={np.median(rg):+.3f})")

    print("\n=== CONSERVATIVE NORMAL DETAILS ===")
    for r in res_rows:
        if r["classification"] == "conservative_normal":
            print(f"  {r['variant_name']} B={r['batch_size']} N={r['expected_replays']} conf={r['confidence']} reason={r['reason_code']} speedup={r['actual_speedup']:.3f}x regret={r['regret_ms']:.4f}ms")


if __name__ == "__main__":
    main()
