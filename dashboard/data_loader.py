"""Data loading utilities for the Adaptive CUDA Execution Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
V3_DIR = RESULTS_DIR / "version_3"
V4_DIR = RESULTS_DIR / "version_4"


def safe_read_csv(path: Path) -> Optional[pd.DataFrame]:
    """Read a CSV file if it exists and is non-empty; otherwise return None."""
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        return df
    except Exception:
        return None


def safe_read_json(path: Path) -> Optional[dict[str, Any]]:
    """Read a JSON file if it exists; otherwise return None."""
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_v4_bundle() -> dict[str, Any]:
    """Load all Version 4 experiment outputs."""
    return {
        "results": safe_read_csv(V4_DIR / "adaptive_v4_results.csv"),
        "trials": safe_read_csv(V4_DIR / "adaptive_v4_trials.csv"),
        "audit": safe_read_csv(V4_DIR / "adaptive_v4_prediction_audit.csv"),
        "summary": safe_read_csv(V4_DIR / "adaptive_v4_summary.csv"),
        "gpu_monitor": safe_read_csv(V4_DIR / "adaptive_v4_gpu_monitor.csv"),
        "config": safe_read_json(V4_DIR / "adaptive_v4_config.json"),
    }


def load_v3_bundle() -> dict[str, Any]:
    """Load all Version 3 experiment outputs."""
    return {
        "results": safe_read_csv(V3_DIR / "adaptive_v3_results.csv"),
        "trials": safe_read_csv(V3_DIR / "adaptive_v3_trials.csv"),
        "setup": safe_read_csv(V3_DIR / "adaptive_v3_setup.csv"),
        "break_even": safe_read_csv(V3_DIR / "adaptive_v3_break_even.csv"),
        "gpu_monitor": safe_read_csv(V3_DIR / "adaptive_v3_gpu_monitor.csv"),
        "config": safe_read_json(V3_DIR / "adaptive_v3_config.json"),
    }


def load_v2_bundle() -> dict[str, Any]:
    """Load all Version 2 experiment outputs."""
    return {
        "results": safe_read_csv(RESULTS_DIR / "adaptive_selection_results_v2.csv"),
        "trials": safe_read_csv(RESULTS_DIR / "adaptive_trial_results_v2.csv"),
        "setup": safe_read_csv(RESULTS_DIR / "graph_preparation_measurements_v2.csv"),
        "break_even": safe_read_csv(RESULTS_DIR / "break_even_analysis_v2.csv"),
        "config": safe_read_json(RESULTS_DIR / "adaptive_experiment_config_v2.json"),
    }


def load_v1_bundle() -> dict[str, Any]:
    """Load Version 1 experiment outputs."""
    return {
        "summary": safe_read_csv(RESULTS_DIR / "summary_results.csv"),
        "raw": safe_read_csv(RESULTS_DIR / "raw_results.csv"),
        "gpu_monitor": safe_read_csv(RESULTS_DIR / "gpu_monitor.csv"),
        "config": safe_read_json(RESULTS_DIR / "experiment_config.json"),
    }
