"""Read-only loader for verified RTX 2050, RTX 5060 Ti, and Cross-GPU V5 artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from dashboard.config import ARTIFACTS_V5_DIR


@dataclass
class GPUEvidenceBundle:
    gpu_slug: str
    display_name: str
    summary: dict[str, Any]
    eval_results_df: pd.DataFrame
    eval_raw_trials_df: pd.DataFrame
    validation_evidence: dict[str, Any]
    profile_sha256: str
    graph_paths: list[Path]
    source_dir: Path


def _require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required verified evidence file not found: {path}")
    return path


def load_gpu_evidence(gpu_slug: str) -> GPUEvidenceBundle:
    """Load verified Stage 4C evidence for `rtx2050` or `rtx5060ti` strictly read-only."""
    if gpu_slug not in ("rtx2050", "rtx5060ti"):
        raise ValueError(f"Unsupported GPU slug: {gpu_slug!r}")

    root = ARTIFACTS_V5_DIR / gpu_slug
    if not root.exists():
        raise FileNotFoundError(f"Evidence package directory missing: {root}")

    summary_path = _require_file(root / "evaluation" / "evaluation_summary.json")
    results_path = _require_file(root / "evaluation" / "v5_deval_results.csv")
    raw_path = _require_file(root / "evaluation" / "v5_deval_raw_trials.csv")
    val_path = _require_file(root / "evaluation" / "validation_evidence.json")
    prof_path = _require_file(root / "profile" / "v5_calibration_v2.json")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    eval_df = pd.read_csv(results_path)
    raw_df = pd.read_csv(raw_path)
    val_ev = json.loads(val_path.read_text(encoding="utf-8"))

    graphs_dir = root / "analysis" / "graphs"
    graph_paths = sorted(graphs_dir.glob("*.png")) if graphs_dir.exists() else []

    import hashlib

    prof_sha = hashlib.sha256(prof_path.read_bytes()).hexdigest().upper()
    display = "NVIDIA GeForce RTX 2050 (4 GB)" if gpu_slug == "rtx2050" else "NVIDIA GeForce RTX 5060 Ti (16 GB)"

    return GPUEvidenceBundle(
        gpu_slug=gpu_slug,
        display_name=display,
        summary=summary,
        eval_results_df=eval_df,
        eval_raw_trials_df=raw_df,
        validation_evidence=val_ev,
        profile_sha256=prof_sha,
        graph_paths=graph_paths,
        source_dir=root,
    )


def load_cross_gpu_comparison() -> tuple[dict[str, Any], pd.DataFrame, list[Path]]:
    """Load verified Stage 5 cross-GPU comparison metrics, per-config CSV, and charts."""
    cg_dir = ARTIFACTS_V5_DIR / "cross_gpu"
    if not cg_dir.exists():
        raise FileNotFoundError(f"Cross-GPU evidence directory missing: {cg_dir}")

    metrics_path = _require_file(cg_dir / "outputs" / "cross_gpu_comparison_metrics.json")
    per_cfg_path = _require_file(cg_dir / "outputs" / "cross_gpu_per_config_comparison.csv")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    df = pd.read_csv(per_cfg_path)
    graphs = sorted((cg_dir / "graphs").glob("*.png")) if (cg_dir / "graphs").exists() else []
    return metrics, df, graphs


def get_historical_overview_safe() -> dict[str, Optional[GPUEvidenceBundle]]:
    """Return available historical bundles without crashing if one is missing."""
    out: dict[str, Optional[GPUEvidenceBundle]] = {}
    for slug in ("rtx2050", "rtx5060ti"):
        try:
            out[slug] = load_gpu_evidence(slug)
        except FileNotFoundError:
            out[slug] = None
    return out
