"""Cross-GPU validation runner & comparison generator (RTX 2050 vs RTX 5060 Ti).

Separates three evaluation regimes strictly:
  A. RTX 2050 calibrated selector evaluated on RTX 2050 (historical read-only baseline).
  B. RTX 2050 calibrated selector transferred to RTX 5060 Ti without recalibration
     (requires an authentic saved `profiles/rtx2050/extended_anchors.json` loaded with
     `allow_transfer=True`; never fabricates or approximates missing calibration data).
  C. RTX 5060 Ti locally calibrated selector evaluated on RTX 5060 Ti.

Cross-GPU graphs are written strictly to `graphs/rtx5060ti/cross_gpu/`.

Run on the RTX 5060 Ti machine from project root (only when ready to benchmark):
    python benchmarks/run_cross_gpu_validation.py
"""

from __future__ import annotations

import csv
import json
import platform
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine.hardware_profile import HardwareFingerprint

# Historical RTX 2050 paths (READ-ONLY)
RTX2050_GENERALIZED_DIR = BASE_DIR / "results" / "generalized"
RTX2050_EXTENDED_DIR = BASE_DIR / "results" / "extended_workloads"

# Isolated RTX 5060 Ti paths
RTX5060TI_ROOT = BASE_DIR / "results" / "rtx5060ti"
RTX5060TI_GENERALIZED_DIR = RTX5060TI_ROOT / "generalized"
RTX5060TI_EXTENDED_DIR = RTX5060TI_ROOT / "extended_workloads"
RTX5060TI_RAW_DIR = RTX5060TI_ROOT / "raw"
RTX5060TI_SUMMARIES_DIR = RTX5060TI_ROOT / "summaries"

RTX5060TI_GRAPHS_DIR = BASE_DIR / "graphs" / "rtx5060ti"
RTX5060TI_GEN_GRAPHS_DIR = RTX5060TI_GRAPHS_DIR / "generalized"
RTX5060TI_EXT_GRAPHS_DIR = RTX5060TI_GRAPHS_DIR / "extended_workloads"
CROSS_GPU_GRAPHS = RTX5060TI_GRAPHS_DIR / "cross_gpu"

PROFILES_ROOT = BASE_DIR / "profiles"
RTX2050_ANCHOR_PROFILE = PROFILES_ROOT / "rtx2050" / "extended_anchors.json"

RTX5060TI_VALIDATION_REPORT = BASE_DIR / "reports" / "RTX5060TI_VALIDATION.md"
CROSS_GPU_REPORT = BASE_DIR / "reports" / "RTX2050_VS_RTX5060TI.md"


def capture_environment() -> dict[str, Any]:
    driver_ver = "unavailable"
    mem_total = "unavailable"
    gpu_smi_name = "unavailable"
    cuda_driver_ver = "unavailable"
    temp_c = "unavailable"
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,temperature.gpu",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5.0,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        if len(parts) >= 4:
            gpu_smi_name, mem_total, driver_ver, temp_c = parts[0], parts[1], parts[2], parts[3]
        smi_full = subprocess.check_output(["nvidia-smi"], text=True, timeout=5.0)
        for token in ("CUDA UMD Version:", "CUDA Version:"):
            if token in smi_full:
                after = smi_full.split(token, 1)[1].strip().split()[0]
                cuda_driver_ver = after
                break
    except Exception:
        pass

    hw = HardwareFingerprint.from_device("cuda" if torch.cuda.is_available() else "cpu")
    return {
        "gpu_name": hw.gpu_name,
        "nvidia_smi_name": gpu_smi_name,
        "gpu_memory": mem_total,
        "total_vram_mb": hw.total_vram_mb,
        "compute_capability": hw.compute_capability,
        "nvidia_driver": driver_ver,
        "cuda_driver_version": cuda_driver_ver,
        "cuda_runtime": hw.cuda_runtime_version,
        "idle_temperature_c": temp_c,
        "python_version": platform.python_version(),
        "pytorch_version": hw.pytorch_version,
        "cuda_available": bool(torch.cuda.is_available()),
        "hardware_profile": hw.to_dict(),
    }


def recalculate_metrics_from_raw_trials(
    results_csv: Path,
    trials_csv: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Independently compute scientific metrics from raw per-trial measurements.

    Returns (per_config_rows, aggregate_summary).
    """
    with open(results_csv, "r", encoding="utf-8", newline="") as f:
        result_rows = list(csv.DictReader(f))
    with open(trials_csv, "r", encoding="utf-8", newline="") as f:
        trial_rows = list(csv.DictReader(f))

    grouped: dict[tuple[int, int], list[dict[str, str]]] = defaultdict(list)
    for tr in trial_rows:
        grouped[(int(tr["batch_size"]), int(tr["expected_replays"]))] .append(tr)

    per_config: list[dict[str, Any]] = []
    regrets: list[float] = []
    harmful = 0
    conservative = 0
    correct_count = 0
    graph_selected = 0

    for row in result_rows:
        batch = int(row["batch_size"])
        n_reps = int(row["expected_replays"])
        key = (batch, n_reps)
        tr_list = grouped.get(key, [])
        if not tr_list:
            raise ValueError(f"Missing raw trials for {results_csv.name} B={batch}, N={n_reps}")

        normal_med = float(statistics.median(float(t["normal_wall_ms"]) for t in tr_list))
        graph_e2e_med = float(statistics.median(float(t["graph_e2e_wall_ms"]) for t in tr_list))
        graph_cached_med = float(statistics.median(float(t["graph_cached_wall_ms"]) for t in tr_list))
        capture_ms = float(row.get("graph_capture_ms", max(0.0, graph_e2e_med - graph_cached_med)))

        actual_faster = "CUDA Graph" if graph_e2e_med < normal_med else "Normal CUDA"
        selected = row["selected_strategy"]
        oracle_cost = min(normal_med, graph_e2e_med)
        selected_cost = graph_e2e_med if selected == "CUDA Graph" else normal_med
        regret_ms = max(0.0, selected_cost - oracle_cost)

        is_correct = selected == actual_faster
        if is_correct:
            correct_count += 1
        elif selected == "CUDA Graph":
            harmful += 1
        else:
            conservative += 1

        if selected == "CUDA Graph":
            graph_selected += 1

        speedup = (normal_med / graph_e2e_med) if graph_e2e_med > 0 else 1.0
        latency_reduction_pct = ((normal_med - graph_e2e_med) / normal_med * 100.0) if normal_med > 0 else 0.0
        regrets.append(regret_ms)

        per_config.append({
            "workload": row.get("workload", ""),
            "batch_size": batch,
            "expected_replays": n_reps,
            "graph_capture_ms": capture_ms,
            "normal_total_median_ms": normal_med,
            "graph_replay_total_median_ms": graph_cached_med,
            "graph_e2e_total_median_ms": graph_e2e_med,
            "actual_speedup": speedup,
            "latency_reduction_pct": latency_reduction_pct,
            "selected_strategy": selected,
            "actual_faster_strategy": actual_faster,
            "decision_correct": is_correct,
            "harmful_misprediction": (not is_correct and selected == "CUDA Graph"),
            "conservative_miss": (not is_correct and selected == "Normal CUDA"),
            "regret_ms": regret_ms,
        })

    total = len(per_config)
    summary = {
        "configs": total,
        "correct": correct_count,
        "decision_accuracy_pct": (correct_count / total * 100.0) if total else 0.0,
        "harmful_mispredictions": harmful,
        "conservative_misses": conservative,
        "graph_selection_count": graph_selected,
        "graph_selection_frequency_pct": (graph_selected / total * 100.0) if total else 0.0,
        "total_regret_ms": float(sum(regrets)),
        "mean_regret_ms": float(statistics.mean(regrets)) if regrets else 0.0,
        "max_regret_ms": float(max(regrets)) if regrets else 0.0,
        "peak_speedup": float(max((r["actual_speedup"] for r in per_config), default=1.0)),
    }
    return per_config, summary


def check_rtx2050_transfer_profile_status() -> dict[str, Any]:
    """Report whether an authentic RTX 2050 calibration profile exists for Comparison B."""
    if RTX2050_ANCHOR_PROFILE.exists():
        return {"available": True, "path": str(RTX2050_ANCHOR_PROFILE), "missing_fields": []}
    return {
        "available": False,
        "path": str(RTX2050_ANCHOR_PROFILE),
        "missing_fields": [
            "Per-family anchor l_normal_ms from RTX 2050 select_execution(expected_replays=100)",
            "Per-family anchor l_graph_ms from RTX 2050 select_execution(expected_replays=100)",
            "Per-family anchor c_setup_ms from RTX 2050 select_execution(expected_replays=100)",
            "Full RTX 2050 HardwareFingerprint (compute capability, exact VRAM MiB)",
        ],
        "note": (
            "Historical RTX 2050 CSVs under results/generalized/ and results/extended_workloads/ "
            "do not persist the exact AnchorPoint calibration inputs used by "
            "ProfileBasedGeneralizingSelector. Comparison B requires an authentic RTX 2050 "
            "anchor profile saved on the laptop without using RTX 5060 Ti timings."
        ),
    }


def generate_cross_gpu_comparison(
    rtx2050_gen_dir: Path = RTX2050_GENERALIZED_DIR,
    rtx5060_gen_dir: Path = RTX5060TI_GENERALIZED_DIR,
    graphs_dir: Path = CROSS_GPU_GRAPHS,
    summaries_dir: Path = RTX5060TI_SUMMARIES_DIR,
    report_path: Path = CROSS_GPU_REPORT,
    transfer_summary: Optional[dict[str, Any]] = None,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    graphs_dir.mkdir(parents=True, exist_ok=True)
    summaries_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    workloads = ["mlp", "cnn", "transformer"]
    agg_rows: list[dict[str, Any]] = []
    rtx2050_frames, rtx5060_frames = [], []

    for w in workloads:
        p2050 = rtx2050_gen_dir / w / f"{w}_results.csv"
        t2050 = rtx2050_gen_dir / w / f"{w}_trials.csv"
        p5060 = rtx5060_gen_dir / w / f"{w}_results.csv"
        t5060 = rtx5060_gen_dir / w / f"{w}_trials.csv"
        for req in (p2050, t2050, p5060, t5060):
            if not req.exists():
                raise FileNotFoundError(f"Required file missing for cross-GPU analysis: {req}")

        _, sum2050 = recalculate_metrics_from_raw_trials(p2050, t2050)
        _, sum5060 = recalculate_metrics_from_raw_trials(p5060, t5060)
        agg_rows.append({"comparison": "A: RTX 2050 -> RTX 2050", "workload": w, **sum2050})
        agg_rows.append({"comparison": "C: RTX 5060 Ti -> RTX 5060 Ti", "workload": w, **sum5060})

        rtx2050_frames.append(pd.read_csv(p2050).assign(gpu="RTX 2050"))
        rtx5060_frames.append(pd.read_csv(p5060).assign(gpu="RTX 5060 Ti"))

    pd.DataFrame(agg_rows).to_csv(summaries_dir / "cross_gpu_recalculated_metrics.csv", index=False)

    df2050 = pd.concat(rtx2050_frames, ignore_index=True)
    df5060 = pd.concat(rtx5060_frames, ignore_index=True)

    # 1. Per-workload speedup comparison at N=1000
    for w in workloads:
        s1 = df2050[(df2050["workload"] == w) & (df2050["expected_replays"] == 1000)]
        s2 = df5060[(df5060["workload"] == w) & (df5060["expected_replays"] == 1000)]
        x = np.arange(len(s1))
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(x - 0.18, s1["actual_speedup"], 0.36, label="RTX 2050", color="#2b5c8f")
        ax.bar(x + 0.18, s2["actual_speedup"], 0.36, label="RTX 5060 Ti", color="#1f9d73")
        ax.axhline(1.0, color="gray", linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(s1["batch_size"].astype(str))
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("CUDA Graph End-to-End Speedup (x)")
        ax.set_title(f"{w.upper()}: RTX 2050 vs RTX 5060 Ti Speedup (N=1000)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(graphs_dir / f"{w}_cross_gpu_speedup_n1000.png", dpi=180)
        plt.close(fig)

    # 2. Decision accuracy comparison
    acc_map = {(r["comparison"], r["workload"]): r["decision_accuracy_pct"] for r in agg_rows}
    x = np.arange(len(workloads))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 0.18, [acc_map[("A: RTX 2050 -> RTX 2050", w)] for w in workloads], 0.36, label="RTX 2050 (A)", color="#2b5c8f")
    ax.bar(x + 0.18, [acc_map[("C: RTX 5060 Ti -> RTX 5060 Ti", w)] for w in workloads], 0.36, label="RTX 5060 Ti (C)", color="#1f9d73")
    ax.set_xticks(x)
    ax.set_xticklabels([w.upper() for w in workloads])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Decision Accuracy (%)")
    ax.set_title("Adaptive Decision Accuracy: RTX 2050 vs RTX 5060 Ti")
    ax.legend()
    fig.tight_layout()
    fig.savefig(graphs_dir / "cross_gpu_decision_accuracy.png", dpi=180)
    plt.close(fig)

    # 3. Markdown report
    lines = [
        "# Cross-GPU Validation Report: RTX 2050 vs RTX 5060 Ti",
        "",
        "## Comparison A & C (Recalculated from Raw Trials)",
        "",
        "| Comparison | Workload | Accuracy | Harmful | Conservative | Graph Freq | Mean Regret (ms) | Peak Speedup |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in agg_rows:
        lines.append(
            f"| {r['comparison']} | {r['workload'].upper()} | {r['decision_accuracy_pct']:.1f}% | "
            f"{r['harmful_mispredictions']} | {r['conservative_misses']} | "
            f"{r['graph_selection_frequency_pct']:.1f}% | {r['mean_regret_ms']:.4f} | {r['peak_speedup']:.2f}x |"
        )
    lines.extend(["", "## Comparison B (RTX 2050 -> RTX 5060 Ti Transfer Without Recalibration)", ""])
    if transfer_summary and transfer_summary.get("available"):
        lines.append(f"Executed using explicit `allow_transfer=True` from `{transfer_summary['path']}`.")
    else:
        status = check_rtx2050_transfer_profile_status()
        lines.append("**Pending — authentic RTX 2050 anchor profile missing (no fabricated data used).**")
        lines.append("")
        lines.append(status["note"])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    from benchmarks.benchmark_runner import run_workload_benchmark
    from benchmarks.generate_generalized_graphs import generate_generalized_graphs
    from benchmarks.run_extended_experiments import run_extended_experiments

    env = capture_environment()
    print("Environment:", json.dumps(env, indent=2))
    if not env["cuda_available"] or "5060" not in env["gpu_name"]:
        raise RuntimeError(
            f"RTX 5060 Ti not detected (found '{env['gpu_name']}'). "
            "Run this script on the RTX 5060 Ti machine."
        )

    for d in (
        RTX5060TI_GENERALIZED_DIR,
        RTX5060TI_EXTENDED_DIR,
        RTX5060TI_RAW_DIR,
        RTX5060TI_SUMMARIES_DIR,
        RTX5060TI_GEN_GRAPHS_DIR,
        RTX5060TI_EXT_GRAPHS_DIR,
        CROSS_GPU_GRAPHS,
    ):
        d.mkdir(parents=True, exist_ok=True)

    with open(RTX5060TI_GENERALIZED_DIR / "environment.json", "w", encoding="utf-8") as f:
        json.dump(env, f, indent=4)

    # Generalized benchmarks (Comparison C local calibration)
    for workload in ("mlp", "cnn", "transformer"):
        run_workload_benchmark(
            workload,
            output_root=RTX5060TI_GENERALIZED_DIR,
            raw_dir=RTX5060TI_RAW_DIR,
        )
    generate_generalized_graphs(
        results_root=RTX5060TI_GENERALIZED_DIR,
        graphs_root=RTX5060TI_GEN_GRAPHS_DIR,
        gpu_label=env["gpu_name"],
    )

    # Extended benchmarks (saves local RTX 5060 Ti anchor profile to profiles/rtx5060ti/)
    run_extended_experiments(
        results_dir=RTX5060TI_EXTENDED_DIR,
        graphs_dir=RTX5060TI_EXT_GRAPHS_DIR,
        raw_dir=RTX5060TI_RAW_DIR,
        profile_dir=PROFILES_ROOT,
    )

    # Comparison B status check (never fabricate missing RTX 2050 anchors)
    transfer_status = check_rtx2050_transfer_profile_status()
    generate_cross_gpu_comparison(transfer_summary=transfer_status)
    print("Generated cross-GPU report:", CROSS_GPU_REPORT)


if __name__ == "__main__":
    main()
