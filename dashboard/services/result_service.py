"""Isolated storage for dashboard-triggered live execution runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd

from dashboard.config import DASHBOARD_RUNS_DIR


def save_dashboard_run(record: dict[str, Any], runs_dir: Path = DASHBOARD_RUNS_DIR) -> Path:
    """Persist a live dashboard execution run strictly under `results/v5/dashboard_runs/`."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_id = record["run_id"]
    json_path = runs_dir / f"{run_id}.json"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    index_csv = runs_dir / "dashboard_runs_index.csv"
    flat = {
        "run_id": run_id,
        "timestamp_utc": record.get("timestamp_utc"),
        "lab_mode": record.get("lab_mode", "live_execution"),
        "gpu_name": record.get("gpu_fingerprint", {}).get("gpu_name"),
        "variant_name": record.get("workload", {}).get("architecture_variant"),
        "batch_size": record.get("workload", {}).get("batch_size"),
        "expected_replays": record.get("workload", {}).get("expected_replays"),
        "confidence": record.get("decision", {}).get("confidence_level"),
        "selected_strategy": record.get("decision", {}).get("selected_strategy"),
        "executed_strategy": record.get("execution", {}).get("executed_strategy"),
        "actual_normal_ms": record.get("execution", {}).get("actual_normal_ms"),
        "actual_graph_e2e_ms": record.get("execution", {}).get("actual_graph_e2e_ms"),
        "speedup": record.get("execution", {}).get("speedup"),
        "peak_vram_mb": record.get("execution", {}).get("peak_vram_mb"),
        "output_validated": record.get("execution", {}).get("output_validated"),
        "status": record.get("execution", {}).get("status"),
    }
    if index_csv.exists():
        existing_df = pd.read_csv(index_csv)
        for col in flat.keys():
            if col not in existing_df.columns:
                existing_df[col] = None
        existing_df = pd.concat([existing_df, pd.DataFrame([flat])], ignore_index=True)
        existing_df.to_csv(index_csv, index=False)
    else:
        with open(index_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat.keys()))
            writer.writeheader()
            writer.writerow(flat)

    return json_path


def load_recent_dashboard_runs(runs_dir: Path = DASHBOARD_RUNS_DIR, limit: int = 20) -> pd.DataFrame:
    index_csv = runs_dir / "dashboard_runs_index.csv"
    if not index_csv.exists():
        return pd.DataFrame()
    df = pd.read_csv(index_csv)
    if df.empty:
        return df
    return df.tail(limit).iloc[::-1].reset_index(drop=True)
