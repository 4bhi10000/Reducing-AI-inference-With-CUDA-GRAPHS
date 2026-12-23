"""Stage 5 — V5 Cross-GPU Evidence Audit, Metric Recalculation, and Comparison Charts.

Strictly read-only on all source evidence:
- RTX 2050: artifacts/v5/rtx2050/
- RTX 5060 Ti: results/v5/rtx5060ti/, profiles/rtx5060ti/, graphs/v5/rtx5060ti/, reports/

Outputs:
- graphs/v5/cross_gpu/*.png (7 comparison charts)
- artifacts/v5/cross_gpu/ (copied inputs, comparison metrics JSON, manifests)
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

RTX2050_PKG = BASE_DIR / "artifacts" / "v5" / "rtx2050"
RTX2050_EXPECTED_PROFILE_SHA = "EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3"

RTX5060_RES = BASE_DIR / "results" / "v5" / "rtx5060ti"
RTX5060_PROF = BASE_DIR / "profiles" / "rtx5060ti" / "v5_calibration_v2.json"
RTX5060_PROF_SHA = BASE_DIR / "profiles" / "rtx5060ti" / "v5_calibration_v2.sha256.txt"
RTX5060_GRAPHS = BASE_DIR / "graphs" / "v5" / "rtx5060ti"
RTX5060_EXPECTED_PROFILE_SHA = "22280D5B800A9701532285C35BCDDC633D9F11CEC44D3E23E36A2D243132DDB5"

OUT_GRAPHS = BASE_DIR / "graphs" / "v5" / "cross_gpu"
OUT_ARTIFACTS = BASE_DIR / "artifacts" / "v5" / "cross_gpu"

ARCHS = ("mlp_baseline", "cnn_baseline", "transformer_baseline")
ARCH_LABELS = {
    "mlp_baseline": "MLP Baseline",
    "cnn_baseline": "CNN Baseline",
    "transformer_baseline": "Transformer Baseline",
}
BATCHES = (4, 32, 128)
REPLAYS = (1, 10, 100, 1000)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def check_manifest(base: Path, mpath: Path) -> tuple[int, list[str]]:
    lines = [l.strip() for l in mpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    errors = []
    for l in lines:
        exp, rel = l.split(None, 1)
        fp = base / rel.strip()
        if not fp.exists():
            errors.append(f"MISSING: {rel}")
        elif sha256_file(fp) != exp.upper():
            errors.append(f"MISMATCH: {rel}")
    return len(lines), errors


def audit_gpu(
    label: str,
    cal_raw: Path,
    prof_path: Path,
    expected_prof_sha: str,
    ev_raw: Path,
    ev_res: Path,
    ev_val: Path,
    ev_fail: Path,
    ev_summary: Path,
    graphs_dir: Path,
    deval_ids_from_manifest: set[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    prof_sha = sha256_file(prof_path)
    assert prof_sha == expected_prof_sha, f"{label} profile SHA mismatch: {prof_sha}"

    with cal_raw.open(encoding="utf-8") as f:
        cal_rows = list(csv.DictReader(f))
    with ev_raw.open(encoding="utf-8") as f:
        ev_raw_rows = list(csv.DictReader(f))
    with ev_res.open(encoding="utf-8") as f:
        ev_res_rows = list(csv.DictReader(f))

    prof = json.loads(prof_path.read_text(encoding="utf-8"))
    summary = json.loads(ev_summary.read_text(encoding="utf-8"))
    val_ev = json.loads(ev_val.read_text(encoding="utf-8"))
    fails = json.loads(ev_fail.read_text(encoding="utf-8"))

    cal_obs_ids = {r["observation_id"] for r in cal_rows}
    ev_obs_ids = {r["observation_id"] for r in ev_raw_rows}
    check_deval_ids = deval_ids_from_manifest if deval_ids_from_manifest is not None else ev_obs_ids

    leakage = 0
    res_groups_count = 0
    min_res_obs = 999
    for gkey, comps in prof["residual_distributions"].items():
        for cname, dist in comps.items():
            res_groups_count += 1
            min_res_obs = min(min_res_obs, dist["n_observations"])
            if set(dist["observation_ids"]) & check_deval_ids:
                leakage += 1

    pngs = sorted(graphs_dir.glob("*.png"))
    non_empty_pngs = sum(1 for p in pngs if p.stat().st_size > 1000)

    audit = {
        "gpu": label,
        "profile_sha256": prof_sha,
        "profile_sha_matches_expected": prof_sha == expected_prof_sha,
        "calibration_raw_trials": len(cal_rows),
        "calibration_unique_configs": len(cal_obs_ids),
        "residual_distributions": res_groups_count,
        "min_residual_observations": min_res_obs,
        "deval_leakage_count": leakage,
        "eval_configs": len(ev_res_rows),
        "eval_raw_trials": len(ev_raw_rows),
        "eval_validation_pairs": len(val_ev),
        "eval_validation_passed": sum(1 for v in val_ev.values() if v["passed"]),
        "eval_failures": len(fails),
        "graphs_found": len(pngs),
        "graphs_non_empty": non_empty_pngs,
        "summary_accuracy_pct": summary["overall"]["accuracy_pct"],
    }
    return audit, ev_res_rows, ev_raw_rows


def recalculate_metrics(res_rows: list[dict[str, Any]], raw_rows: list[dict[str, Any]], val_path: Path, fail_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    by_oid: dict[str, list[dict[str, Any]]] = {}
    for tr in raw_rows:
        by_oid.setdefault(tr["observation_id"], []).append(tr)

    enriched: list[dict[str, Any]] = []
    for r in res_rows:
        oid = r["observation_id"]
        trs = by_oid[oid]
        assert len(trs) == 7
        act_n = float(np.median([float(x["normal_wall_ms"]) for x in trs]))
        act_g_cached = float(np.median([float(x["graph_cached_wall_ms"]) for x in trs]))
        cap = float(trs[0]["graph_capture_ms"])
        act_g_e2e = cap + act_g_cached
        best = min(act_n, act_g_e2e)
        ex = r["executed_strategy"]
        ex_cost = act_g_e2e if ex == "CUDA Graph" else act_n
        regret = max(0.0, ex_cost - best)
        norm_regret = (regret / best) if best > 0 else 0.0
        faster = "CUDA Graph" if act_g_e2e < act_n else "Normal CUDA"

        if ex == "CUDA Graph" and faster == "CUDA Graph":
            cls = "correct_graph"
        elif ex == "Normal CUDA" and faster == "Normal CUDA":
            cls = "correct_normal"
        elif ex == "CUDA Graph" and faster == "Normal CUDA":
            cls = "harmful_graph"
        else:
            cls = "conservative_normal"

        nh = str(r["pred_normal_interval_hit"]).lower() == "true"
        gh = str(r["pred_graph_interval_hit"]).lower() == "true"
        enriched.append(
            {
                "observation_id": oid,
                "variant_name": r["variant_name"],
                "batch_size": int(r["batch_size"]),
                "expected_replays": int(r["expected_replays"]),
                "confidence": r["confidence"],
                "selected_strategy": r["selected_strategy"],
                "executed_strategy": ex,
                "runtime_fallback": str(r["runtime_fallback_occurred"]).lower() == "true",
                "reason_code": r["reason_code"],
                "actual_normal_ms": act_n,
                "actual_graph_cached_ms": act_g_cached,
                "actual_capture_ms": cap,
                "actual_graph_e2e_ms": act_g_e2e,
                "best_cost_ms": best,
                "speedup": act_n / act_g_e2e if act_g_e2e > 0 else 0.0,
                "actual_faster": faster,
                "decision_correct": ex == faster,
                "classification": cls,
                "regret_ms": regret,
                "normalized_regret": norm_regret,
                "normal_hit": nh,
                "graph_hit": gh,
                "joint_hit": nh and gh,
            }
        )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"configs": 0}
        cg = sum(1 for x in rows if x["classification"] == "correct_graph")
        cn = sum(1 for x in rows if x["classification"] == "correct_normal")
        hg = sum(1 for x in rows if x["classification"] == "harmful_graph")
        conv = sum(1 for x in rows if x["classification"] == "conservative_normal")
        regs = [x["regret_ms"] for x in rows]
        nregs = [x["normalized_regret"] for x in rows]
        max_row = max(rows, key=lambda x: x["regret_ms"])
        nh = sum(1 for x in rows if x["normal_hit"])
        gh = sum(1 for x in rows if x["graph_hit"])
        jh = sum(1 for x in rows if x["joint_hit"])
        return {
            "configs": n,
            "correct": cg + cn,
            "accuracy_pct": round(100.0 * (cg + cn) / n, 2),
            "correct_graph": cg,
            "correct_normal": cn,
            "harmful_graph": hg,
            "conservative_normal": conv,
            "graph_selection_rate_pct": round(100.0 * (cg + hg) / n, 2),
            "actual_graph_win_rate_pct": round(100.0 * (cg + conv) / n, 2),
            "total_regret_ms": round(sum(regs), 4),
            "mean_regret_ms": round(float(np.mean(regs)), 4),
            "max_regret_ms": round(float(max_row["regret_ms"]), 4),
            "max_regret_config": f"{max_row['variant_name']} B={max_row['batch_size']} N={max_row['expected_replays']} ({max_row['confidence']})",
            "mean_normalized_regret_pct": round(100.0 * float(np.mean(nregs)), 2),
            "median_normalized_regret_pct": round(100.0 * float(np.median(nregs)), 2),
            "max_normalized_regret_pct": round(100.0 * float(np.max(nregs)), 2),
            "normal_hits": nh,
            "normal_cov_pct": round(100.0 * nh / n, 2),
            "graph_hits": gh,
            "graph_cov_pct": round(100.0 * gh / n, 2),
            "joint_hits": jh,
            "joint_cov_pct": round(100.0 * jh / n, 2),
        }

    val_ev = json.loads(val_path.read_text(encoding="utf-8"))
    fails = json.loads(fail_path.read_text(encoding="utf-8"))
    high_rows = [x for x in enriched if x["confidence"] == "HIGH"]
    low_rows = [x for x in enriched if x["confidence"] == "LOW"]

    metrics = {
        "overall": _agg(enriched),
        "high_confidence": _agg(high_rows),
        "low_confidence": _agg(low_rows),
        "confidence_counts": {"HIGH": len(high_rows), "MEDIUM": 0, "LOW": len(low_rows)},
        "by_architecture": {a: _agg([x for x in enriched if x["variant_name"] == a]) for a in ARCHS},
        "by_batch_size": {str(b): _agg([x for x in enriched if x["batch_size"] == b]) for b in BATCHES},
        "by_replay_count": {str(n): _agg([x for x in enriched if x["expected_replays"] == n]) for n in REPLAYS},
        "output_validation_passed": sum(1 for v in val_ev.values() if v["passed"]),
        "output_validation_total": len(val_ev),
        "failures": len(fails),
        "runtime_fallbacks": sum(1 for x in enriched if x["runtime_fallback"]),
    }
    return metrics, enriched


def _save_fig(fig, name: str) -> None:
    OUT_GRAPHS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT_GRAPHS / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_charts(m2050: dict[str, Any], m5060: dict[str, Any]) -> None:
    # 01: Decision Accuracy Comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    cats = ["Overall (n=36)", "HIGH Conf (n=24)", "MLP (n=12)", "CNN (n=12)", "Transformer (n=12)"]
    v2050 = [
        m2050["overall"]["accuracy_pct"],
        m2050["high_confidence"]["accuracy_pct"],
        m2050["by_architecture"]["mlp_baseline"]["accuracy_pct"],
        m2050["by_architecture"]["cnn_baseline"]["accuracy_pct"],
        m2050["by_architecture"]["transformer_baseline"]["accuracy_pct"],
    ]
    v5060 = [
        m5060["overall"]["accuracy_pct"],
        m5060["high_confidence"]["accuracy_pct"],
        m5060["by_architecture"]["mlp_baseline"]["accuracy_pct"],
        m5060["by_architecture"]["cnn_baseline"]["accuracy_pct"],
        m5060["by_architecture"]["transformer_baseline"]["accuracy_pct"],
    ]
    x = np.arange(len(cats))
    w = 0.35
    b1 = ax.bar(x - w / 2, v2050, w, label="RTX 2050 (4 GB)", color="#4c72b0")
    b2 = ax.bar(x + w / 2, v5060, w, label="RTX 5060 Ti (16 GB)", color="#55a868")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Decision Accuracy (%)")
    ax.set_title("Cross-GPU V5 Held-Out D_eval: Decision Accuracy Comparison\nNote: Accuracy alone omits safety & regret magnitude")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save_fig(fig, "01_decision_accuracy_comparison.png")

    # 02: Harmful vs Conservative Decisions
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    cats = ["Correct Graph", "Correct Normal", "Conservative Normal", "Harmful Graph"]
    c2050 = [m2050["overall"]["correct_graph"], m2050["overall"]["correct_normal"], m2050["overall"]["conservative_normal"], m2050["overall"]["harmful_graph"]]
    c5060 = [m5060["overall"]["correct_graph"], m5060["overall"]["correct_normal"], m5060["overall"]["conservative_normal"], m5060["overall"]["harmful_graph"]]
    x = np.arange(len(cats))
    b1 = ax.bar(x - w / 2, c2050, w, label="RTX 2050 (n=36)", color="#4c72b0")
    b2 = ax.bar(x + w / 2, c5060, w, label="RTX 5060 Ti (n=36)", color="#55a868")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, str(int(b.get_height())), ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 22)
    ax.set_ylabel("Configuration Count (out of 36)")
    ax.set_title("Cross-GPU V5 Held-Out D_eval: Decision Outcome Breakdown\nZero Harmful CUDA Graph Selections on Both GPUs")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save_fig(fig, "02_harmful_vs_conservative_decisions.png")

    # 03: Normalized Regret Comparison (Overall Mean & Median)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    cats = ["Mean Norm. Regret (%)", "Median Norm. Regret (%)", "HIGH Mean Norm. Regret (%)", "LOW Mean Norm. Regret (%)"]
    r2050 = [
        m2050["overall"]["mean_normalized_regret_pct"],
        m2050["overall"]["median_normalized_regret_pct"],
        m2050["high_confidence"]["mean_normalized_regret_pct"],
        m2050["low_confidence"]["mean_normalized_regret_pct"],
    ]
    r5060 = [
        m5060["overall"]["mean_normalized_regret_pct"],
        m5060["overall"]["median_normalized_regret_pct"],
        m5060["high_confidence"]["mean_normalized_regret_pct"],
        m5060["low_confidence"]["mean_normalized_regret_pct"],
    ]
    x = np.arange(len(cats))
    b1 = ax.bar(x - w / 2, r2050, w, label="RTX 2050 (4 GB)", color="#dd8452")
    b2 = ax.bar(x + w / 2, r5060, w, label="RTX 5060 Ti (16 GB)", color="#8172b3")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylabel("Normalized Regret (% of Oracle Cost)")
    ax.set_title("Cross-GPU Normalized Regret (regret / actual_best_cost)\nScale-Invariant Comparison Across Hardware")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save_fig(fig, "03_normalized_regret_comparison.png")

    # 04: Confidence Distribution Comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    lvls = ["HIGH", "MEDIUM", "LOW"]
    d2050 = [m2050["confidence_counts"][l] for l in lvls]
    d5060 = [m5060["confidence_counts"][l] for l in lvls]
    x = np.arange(len(lvls))
    ax.bar(x - w / 2, d2050, w, label="RTX 2050", color="#4c72b0")
    ax.bar(x + w / 2, d5060, w, label="RTX 5060 Ti", color="#55a868")
    ax.set_xticks(x)
    ax.set_xticklabels(lvls)
    ax.set_ylim(0, 28)
    ax.set_ylabel("Configuration Count (out of 36)")
    ax.set_title("Cross-GPU V5 Confidence Distribution\nIdentical 24 HIGH / 0 MEDIUM / 12 LOW Gating")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save_fig(fig, "04_confidence_distribution_comparison.png")

    # 05: HIGH-Confidence Interval Coverage Comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    cov_cats = ["Normal CUDA (HIGH, n=24)", "Graph E2E (HIGH, n=24)", "Joint Coverage (HIGH, n=24)"]
    cv2050 = [m2050["high_confidence"]["normal_cov_pct"], m2050["high_confidence"]["graph_cov_pct"], m2050["high_confidence"]["joint_cov_pct"]]
    cv5060 = [m5060["high_confidence"]["normal_cov_pct"], m5060["high_confidence"]["graph_cov_pct"], m5060["high_confidence"]["joint_cov_pct"]]
    x = np.arange(len(cov_cats))
    b1 = ax.bar(x - w / 2, cv2050, w, label="RTX 2050", color="#4c72b0")
    b2 = ax.bar(x + w / 2, cv5060, w, label="RTX 5060 Ti", color="#55a868")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=8)
    ax.axhline(90.0, color="black", linestyle="--", linewidth=1, label="Nominal 90% Marginal Target")
    ax.set_xticks(x)
    ax.set_xticklabels(cov_cats)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Empirical Coverage (%)")
    ax.set_title("Cross-GPU HIGH-Confidence Split-Conformal Interval Coverage\nNote: Three marginal 90% intervals do not imply 90% joint coverage")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    _save_fig(fig, "05_high_confidence_interval_coverage.png")

    # 06: Workload-Level Normalized Regret Comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    wl2050 = [m2050["by_architecture"][a]["mean_normalized_regret_pct"] for a in ARCHS]
    wl5060 = [m5060["by_architecture"][a]["mean_normalized_regret_pct"] for a in ARCHS]
    x = np.arange(len(ARCHS))
    b1 = ax.bar(x - w / 2, wl2050, w, label="RTX 2050", color="#dd8452")
    b2 = ax.bar(x + w / 2, wl5060, w, label="RTX 5060 Ti", color="#8172b3")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([ARCH_LABELS[a] for a in ARCHS])
    ax.set_ylabel("Mean Normalized Regret (% of Oracle Cost)")
    ax.set_title("Cross-GPU Mean Normalized Regret by Workload Family")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save_fig(fig, "06_workload_normalized_regret_comparison.png")

    # 07: Workload Graph Selection vs Actual Win Rate
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (title, m) in zip(axes, [("RTX 2050 (4 GB)", m2050), ("RTX 5060 Ti (16 GB)", m5060)]):
        sel = [m["by_architecture"][a]["graph_selection_rate_pct"] for a in ARCHS]
        win = [m["by_architecture"][a]["actual_graph_win_rate_pct"] for a in ARCHS]
        x = np.arange(len(ARCHS))
        ax.bar(x - w / 2, sel, w, label="V5 Graph Selection %", color="#55a868")
        ax.bar(x + w / 2, win, w, label="Actual Graph Win %", color="#4c72b0")
        ax.set_xticks(x)
        ax.set_xticklabels([ARCH_LABELS[a] for a in ARCHS], fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_title(title)
        ax.set_ylabel("Rate (%)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Cross-GPU Workload Graph Selection Rate vs Actual Graph Win Rate")
    _save_fig(fig, "07_workload_graph_selection_vs_win_rate.png")


def main() -> None:
    # Phase 1: Manifest & evidence audits
    n2050_pkg, e2050_pkg = check_manifest(RTX2050_PKG, RTX2050_PKG / "manifests/package_sha256_manifest.txt")
    n2050_cal, e2050_cal = check_manifest(RTX2050_PKG / "calibration", RTX2050_PKG / "calibration/sha256_manifest.txt")
    n2050_ev, e2050_ev = check_manifest(RTX2050_PKG / "evaluation", RTX2050_PKG / "evaluation/sha256_manifest.txt")

    n5060_cal, e5060_cal = check_manifest(RTX5060_RES, RTX5060_RES / "manifests/sha256_manifest.txt")
    n5060_ev, e5060_ev = check_manifest(RTX5060_RES / "evaluation", RTX5060_RES / "evaluation/sha256_manifest.txt")
    n5060_pr, e5060_pr = check_manifest(BASE_DIR, RTX5060_PROF_SHA)

    assert not (e2050_pkg or e2050_cal or e2050_ev or e5060_cal or e5060_ev or e5060_pr), (
        f"Manifest errors: {e2050_pkg + e2050_cal + e2050_ev + e5060_cal + e5060_ev + e5060_pr}"
    )

    with (RTX2050_PKG / "calibration/manifests/partition_manifest.csv").open(encoding="utf-8") as f:
        rtx2050_deval_ids = {r["observation_id"] for r in csv.DictReader(f) if r["partition"] == "D_eval"}
    rtx5060_deval_manifest = json.loads((RTX5060_RES / "evaluation/d_eval_manifest.json").read_text(encoding="utf-8"))
    rtx5060_deval_ids = {x["observation_id"] for x in rtx5060_deval_manifest}

    audit2050, res2050, er2050 = audit_gpu(
        "NVIDIA GeForce RTX 2050",
        RTX2050_PKG / "calibration/raw/v5_raw_trials.csv",
        RTX2050_PKG / "profile/v5_calibration_v2.json",
        RTX2050_EXPECTED_PROFILE_SHA,
        RTX2050_PKG / "evaluation/v5_deval_raw_trials.csv",
        RTX2050_PKG / "evaluation/v5_deval_results.csv",
        RTX2050_PKG / "evaluation/validation_evidence.json",
        RTX2050_PKG / "evaluation/failures.json",
        RTX2050_PKG / "evaluation/evaluation_summary.json",
        RTX2050_PKG / "analysis/graphs",
        deval_ids_from_manifest=rtx2050_deval_ids,
    )
    audit5060, res5060, er5060 = audit_gpu(
        "NVIDIA GeForce RTX 5060 Ti",
        RTX5060_RES / "raw/v5_raw_trials.csv",
        RTX5060_PROF,
        RTX5060_EXPECTED_PROFILE_SHA,
        RTX5060_RES / "evaluation/v5_deval_raw_trials.csv",
        RTX5060_RES / "evaluation/v5_deval_results.csv",
        RTX5060_RES / "evaluation/validation_evidence.json",
        RTX5060_RES / "evaluation/failures.json",
        RTX5060_RES / "evaluation/evaluation_summary.json",
        RTX5060_GRAPHS,
        deval_ids_from_manifest=rtx5060_deval_ids,
    )

    # Verify identical held-out matrix
    mat2050 = {(r["variant_name"], int(r["batch_size"]), int(r["expected_replays"])) for r in res2050}
    mat5060 = {(r["variant_name"], int(r["batch_size"]), int(r["expected_replays"])) for r in res5060}
    assert mat2050 == mat5060 and len(mat2050) == 36

    # Phase 2 & 3: Independent recalculation & normalized regret
    m2050, e2050 = recalculate_metrics(
        res2050, er2050, RTX2050_PKG / "evaluation/validation_evidence.json", RTX2050_PKG / "evaluation/failures.json"
    )
    m5060, e5060 = recalculate_metrics(
        res5060, er5060, RTX5060_RES / "evaluation/validation_evidence.json", RTX5060_RES / "evaluation/failures.json"
    )

    generate_charts(m2050, m5060)

    # Phase 4: Package cross-GPU comparison inputs, outputs, and manifests
    if OUT_ARTIFACTS.exists():
        shutil.rmtree(OUT_ARTIFACTS)
    for sub in ("inputs/rtx2050", "inputs/rtx5060ti", "outputs", "graphs", "manifests"):
        (OUT_ARTIFACTS / sub).mkdir(parents=True, exist_ok=True)

    for src, dst_rel in [
        (RTX2050_PKG / "evaluation/v5_deval_results.csv", "inputs/rtx2050/v5_deval_results.csv"),
        (RTX2050_PKG / "evaluation/v5_deval_raw_trials.csv", "inputs/rtx2050/v5_deval_raw_trials.csv"),
        (RTX2050_PKG / "evaluation/evaluation_summary.json", "inputs/rtx2050/evaluation_summary.json"),
        (RTX2050_PKG / "profile/v5_calibration_v2.json", "inputs/rtx2050/v5_calibration_v2.json"),
        (RTX5060_RES / "evaluation/v5_deval_results.csv", "inputs/rtx5060ti/v5_deval_results.csv"),
        (RTX5060_RES / "evaluation/v5_deval_raw_trials.csv", "inputs/rtx5060ti/v5_deval_raw_trials.csv"),
        (RTX5060_RES / "evaluation/evaluation_summary.json", "inputs/rtx5060ti/evaluation_summary.json"),
        (RTX5060_PROF, "inputs/rtx5060ti/v5_calibration_v2.json"),
    ]:
        shutil.copy2(src, OUT_ARTIFACTS / dst_rel)

    for p in sorted(OUT_GRAPHS.glob("*.png")):
        shutil.copy2(p, OUT_ARTIFACTS / "graphs" / p.name)

    payload = {
        "audit": {
            "rtx2050": audit2050,
            "rtx5060ti": audit5060,
            "rtx2050_manifest_counts": {"package": n2050_pkg, "calibration": n2050_cal, "evaluation": n2050_ev},
            "rtx5060ti_manifest_counts": {"calibration": n5060_cal, "evaluation": n5060_ev, "profile": n5060_pr},
            "rtx5060ti_package_gaps": [
                "No consolidated artifacts/v5/rtx5060ti/ directory or ZIP archive exists (artifacts reside in results/v5/rtx5060ti/, profiles/rtx5060ti/, graphs/v5/rtx5060ti/, and reports/).",
                "RTX 5060 Ti Stage 4C-4 analysis script (scratch/generate_stage4c4_analysis.py) is not present in the synced repository.",
            ],
        },
        "recalculated_metrics": {"rtx2050": m2050, "rtx5060ti": m5060},
    }
    (OUT_ARTIFACTS / "outputs/cross_gpu_comparison_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    # Write per-config comparison CSV
    with open(OUT_ARTIFACTS / "outputs/cross_gpu_per_config_comparison.csv", "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "gpu", "variant_name", "batch_size", "expected_replays", "confidence",
            "executed_strategy", "actual_faster", "decision_correct", "classification",
            "actual_normal_ms", "actual_graph_e2e_ms", "best_cost_ms", "speedup",
            "regret_ms", "normalized_regret", "normal_hit", "graph_hit", "joint_hit",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for gpu_name, rows in (("rtx2050", e2050), ("rtx5060ti", e5060)):
            for row in rows:
                w.writerow({"gpu": gpu_name, **{k: row[k] for k in fieldnames if k != "gpu"}})

    manifest_path = OUT_ARTIFACTS / "manifests/cross_gpu_sha256_manifest.txt"
    mlines = []
    for p in sorted(OUT_ARTIFACTS.rglob("*")):
        if not p.is_file() or p.resolve() == manifest_path.resolve():
            continue
        mlines.append(f"{sha256_file(p)}  {p.relative_to(OUT_ARTIFACTS).as_posix()}")
    manifest_path.write_text("\n".join(mlines) + "\n", encoding="utf-8")

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
