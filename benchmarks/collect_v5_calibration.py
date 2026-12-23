"""Isolated V5 hardware-specific calibration collector (F-01).

Implements reports/V5_CALIBRATION_PROTOCOL.md and reports/V5_DECISION_RECORD.md:
- WARMUP_ITERATIONS = 50
- POST_CAPTURE_WARMUP_REPLAYS = 3 (excluded from capture_time_ms)
- TRIALS = 7 alternating Normal <-> Graph trials per configuration
- OUTPUT_CLONE_POLICY = "symmetric_no_clone" (run_n / replay_n without .clone())
- 1 Hz nvidia-smi telemetry background logger
- Writes strictly to `<output_dir>/.in_progress/` during collection; promotes to COMPLETE
  with SHA-256 manifest only after all validations pass.
- Strict disjoint D_fit / D_res / D_eval partitions with unique observation_ids.
- Does NOT modify legacy benchmark runners, historical profiles, or A/B/C results.

Use `--dry-run` to inspect and validate the calibration matrix on CPU without initializing CUDA.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine.v5.contracts import (
    COMPONENT_GRAPH,
    COMPONENT_NORMAL,
    COMPONENT_SETUP,
    N_MIN,
    OUTPUT_CLONE_POLICY,
    QUANTILE_METHOD,
    SCHEMA_VERSION_V2,
    TARGET_MARGINAL_COVERAGE,
    V5HardwareFingerprint,
    is_valid_positive_finite,
)
from engine.v5.uncertainty_estimator import build_residual_distribution_from_pairs

WARMUP_ITERATIONS: int = 50
POST_CAPTURE_WARMUP_REPLAYS: int = 3
TRIALS: int = 7
SEED: int = 42
COOLDOWN_SECONDS: float = 5.0

ANCHOR_BATCHES: tuple[int, ...] = (1, 16, 64)
INTERP_DRES_BATCHES: tuple[int, ...] = (2, 6, 8, 12, 24, 48)
INTERP_DRES_REPLAYS: tuple[int, ...] = (1, 10, 20, 100, 1000)  # 6 * 5 = 30 locally pooled obs/arch
EXACT_DRES_REPLAYS_10: tuple[int, ...] = (1, 5, 10, 15, 20, 30, 50, 100, 300, 1000)  # 3 * 10 = 30 pooled across anchor batches
# Strict exact-batch mode: 30 distinct (N, round) independent observations PER exact (arch, batch)
EXACT_PER_BATCH_REPLAYS: tuple[int, ...] = (1, 5, 10, 15, 20, 30, 50, 100, 300, 1000)
EXACT_PER_BATCH_ROUNDS: int = 3  # 10 * 3 = 30 independent obs per exact (arch, batch)
DEVAL_BATCHES: tuple[int, ...] = (4, 32, 128)
DEVAL_REPLAYS: tuple[int, ...] = (1, 10, 100, 1000)
BASELINE_VARIANTS: tuple[str, ...] = ("mlp_baseline", "cnn_baseline", "transformer_baseline")


@dataclass(frozen=True)
class MatrixEntry:
    partition: str  # D_fit | D_res | D_eval
    group_key: str
    pooling_mode: str  # anchor | exact_batch | locally_pooled | eval_only
    validated_batch_range: Optional[tuple[int, int]]
    variant_name: str
    family: str
    batch_size: int
    expected_replays: int
    session_round: int
    observation_id: str


def build_calibration_matrix(
    mode: str = "pooled_interp",
    gpu_slug: str = "rtx5060ti",
    variants: tuple[str, ...] = BASELINE_VARIANTS,
) -> dict[str, list[MatrixEntry]]:
    """Build strictly disjoint D_fit / D_res / D_eval calibration matrices.

    Modes:
    - "pooled_interp":
        * D_fit: 3 archs x {1, 16, 64} @ N=100 -> 9 anchor configs
        * D_res (locally pooled across [1, 64] anchor span): 3 archs x {1, 16, 64} x 10 N -> 90 configs (30/arch, LABELED locally_pooled!)
        * D_res (locally pooled across [1, 64] interp batches): 3 archs x {2,6,8,12,24,48} x 5 N -> 90 configs (30/arch, LABELED locally_pooled!)
        * D_eval: 3 archs x {4, 32, 128} x {1, 10, 100, 1000} -> 36 held-out configs
      Total = 225 configs (1,575 raw trials). Note: does NOT claim 30 exact-batch obs for any single batch!
    - "exact_per_batch":
        * D_fit: 3 archs x {1, 16, 64} @ N=100 -> 9 anchor configs
        * D_res (exact batch, 30 obs per exact (arch, B)): 3 archs x {1,16,64} x 10 N x 3 rounds -> 270 configs
        * D_res (locally pooled interp [1, 64]): 3 archs x {2,6,8,12,24,48} x 5 N -> 90 configs
        * D_eval: 3 archs x {4, 32, 128} x {1, 10, 100, 1000} -> 36 configs
      Total = 405 configs (2,835 raw trials). Achieves N_MIN=30 per exact (arch, B) AND per interp region.
    """
    if mode not in ("pooled_interp", "exact_per_batch"):
        raise ValueError(f"Unsupported matrix mode: {mode!r}")

    fam_map = {
        "mlp_baseline": ("mlp", "MLP:512->512->512->512->10"),
        "cnn_baseline": ("cnn", "CNN:3x32x32->C32->10"),
        "transformer_baseline": ("transformer", "Transformer:L2_D128_H4_S64->10"),
    }

    d_fit: list[MatrixEntry] = []
    d_res: list[MatrixEntry] = []
    d_eval: list[MatrixEntry] = []

    for vname in variants:
        fam, sig = fam_map[vname]
        # D_fit (exact anchors only)
        for b in ANCHOR_BATCHES:
            obs_id = f"{gpu_slug}:dfit:{vname}:b{b}:n100:r0"
            d_fit.append(
                MatrixEntry("D_fit", f"{fam}:{sig}:{vname}:anchor", "anchor", None, vname, fam, b, 100, 0, obs_id)
            )

        # D_res exact / anchor-batch residuals
        if mode == "exact_per_batch":
            for b in ANCHOR_BATCHES:
                gkey = f"{fam}:{sig}:{vname}:exact_b{b}"
                for rnd in range(1, EXACT_PER_BATCH_ROUNDS + 1):
                    for n in EXACT_PER_BATCH_REPLAYS:
                        obs_id = f"{gpu_slug}:dres:{vname}:exact_b{b}:n{n}:r{rnd}"
                        d_res.append(
                            MatrixEntry("D_res", gkey, "exact_batch", (b, b), vname, fam, b, n, rnd, obs_id)
                        )
        else:
            gkey = f"{fam}:{sig}:{vname}:pooled_anchors_1_64"
            for b in ANCHOR_BATCHES:
                for n in EXACT_DRES_REPLAYS_10:
                    obs_id = f"{gpu_slug}:dres:{vname}:pooled_anchor_b{b}:n{n}:r1"
                    d_res.append(
                        MatrixEntry("D_res", gkey, "locally_pooled", (1, 64), vname, fam, b, n, 1, obs_id)
                    )

        # D_res local interpolation residuals (batches strictly disjoint from D_fit and D_eval)
        interp_key = f"{fam}:{sig}:{vname}:interp_1_64"
        for b in INTERP_DRES_BATCHES:
            for n in INTERP_DRES_REPLAYS:
                obs_id = f"{gpu_slug}:dres:{vname}:interp_b{b}:n{n}:r1"
                d_res.append(
                    MatrixEntry("D_res", interp_key, "locally_pooled", (1, 64), vname, fam, b, n, 1, obs_id)
                )

        # D_eval held-out (strictly disjoint batch sizes {4, 32, 128})
        for b in DEVAL_BATCHES:
            for n in DEVAL_REPLAYS:
                obs_id = f"{gpu_slug}:deval:{vname}:b{b}:n{n}:r1"
                d_eval.append(
                    MatrixEntry("D_eval", f"{fam}:{sig}:{vname}:eval", "eval_only", None, vname, fam, b, n, 1, obs_id)
                )

    validate_matrix_disjointness(d_fit, d_res, d_eval)
    return {"D_fit": d_fit, "D_res": d_res, "D_eval": d_eval}


def validate_matrix_disjointness(
    d_fit: list[MatrixEntry],
    d_res: list[MatrixEntry],
    d_eval: list[MatrixEntry],
) -> None:
    """Verify unique observation IDs and strict D_fit / D_res / D_eval separation."""
    all_entries = d_fit + d_res + d_eval
    ids = [e.observation_id for e in all_entries]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate observation_id detected in calibration matrix.")

    fit_keys = {(e.variant_name, e.batch_size, e.expected_replays, e.session_round) for e in d_fit}
    res_keys = {(e.variant_name, e.batch_size, e.expected_replays, e.session_round) for e in d_res}
    eval_keys = {(e.variant_name, e.batch_size, e.expected_replays, e.session_round) for e in d_eval}
    if fit_keys & res_keys:
        raise ValueError(f"D_fit overlaps D_res: {fit_keys & res_keys}")
    if fit_keys & eval_keys:
        raise ValueError(f"D_fit overlaps D_eval: {fit_keys & eval_keys}")
    if res_keys & eval_keys:
        raise ValueError(f"D_res overlaps D_eval: {res_keys & eval_keys}")

    # Also enforce D_eval batch sizes are disjoint from D_fit and D_res batch sizes
    eval_batches = {e.batch_size for e in d_eval}
    res_batches = {e.batch_size for e in d_res}
    fit_batches = {e.batch_size for e in d_fit}
    if eval_batches & fit_batches or eval_batches & res_batches:
        raise ValueError("D_eval batch sizes must be disjoint from D_fit and D_res batch sizes.")


def summarize_matrix(matrix: dict[str, list[MatrixEntry]]) -> dict[str, Any]:
    """Return exact per-group independent observation counts and pooling modes."""
    res_groups: dict[str, dict[str, Any]] = {}
    for e in matrix["D_res"]:
        info = res_groups.setdefault(
            e.group_key,
            {
                "variant_name": e.variant_name,
                "family": e.family,
                "pooling_mode": e.pooling_mode,
                "validated_batch_range": list(e.validated_batch_range) if e.validated_batch_range else None,
                "batch_sizes": set(),
                "independent_obs_count": 0,
                "meets_n_min_30": False,
                "components": list((COMPONENT_NORMAL, COMPONENT_GRAPH, COMPONENT_SETUP)),
            },
        )
        info["batch_sizes"].add(e.batch_size)
        info["independent_obs_count"] += 1

    for info in res_groups.values():
        info["batch_sizes"] = sorted(info["batch_sizes"])
        info["meets_n_min_30"] = info["independent_obs_count"] >= N_MIN

    return {
        "d_fit_configs": len(matrix["D_fit"]),
        "d_res_configs": len(matrix["D_res"]),
        "d_eval_configs": len(matrix["D_eval"]),
        "total_configs": sum(len(v) for v in matrix.values()),
        "total_raw_trials_at_7_per_config": sum(len(v) for v in matrix.values()) * TRIALS,
        "residual_groups": res_groups,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def write_sha256_manifest(directory: Path, out_manifest: Path) -> dict[str, str]:
    """Generate SHA-256 manifest for all regular files in `directory`."""
    hashes: dict[str, str] = {}
    lines: list[str] = []
    for p in sorted(directory.rglob("*")):
        if not p.is_file() or p.resolve() == out_manifest.resolve():
            continue
        digest = _sha256_file(p)
        rel = p.relative_to(directory).as_posix()
        hashes[rel] = digest
        lines.append(f"{digest}  {rel}")
    out_manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return hashes


class _TelemetryLogger:
    """Lightweight 1 Hz nvidia-smi telemetry background logger."""

    def __init__(self, out_csv: Path, interval_s: float = 1.0) -> None:
        self.out_csv = out_csv
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(self.out_csv, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(
                ["timestamp_utc", "gpu_name", "temp_c", "util_gpu_pct", "mem_used_mib", "mem_total_mib", "power_w", "clocks_sm_mhz", "clocks_mem_mhz"]
            )
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm,clocks.mem",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=3.0,
                ).strip().splitlines()[0]
                parts = [p.strip() for p in out.split(",")]
                if len(parts) == 8:
                    with open(self.out_csv, "a", encoding="utf-8", newline="") as f:
                        csv.writer(f).writerow([datetime.now(timezone.utc).isoformat(), *parts])
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


def run_collection(
    output_dir: Path,
    profile_out_path: Path,
    mode: str = "pooled_interp",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute isolated V5 calibration collection (or dry-run validation)."""
    matrix = build_calibration_matrix(mode=mode, gpu_slug=output_dir.name)
    summary = summarize_matrix(matrix)

    if dry_run:
        return {"status": "DRY_RUN_VALIDATED", "mode": mode, "summary": summary}

    import numpy as np
    import torch

    from engine.cuda_graph_executor import CUDAGraphExecutor
    from engine.hardware_profile import HardwareFingerprint as LegacyHardwareFingerprint
    from engine.normal_cuda_executor import NormalCUDAExecutor
    from models.variants import get_extended_variants

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; cannot run GPU calibration collection.")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda")
    legacy_hw = LegacyHardwareFingerprint.from_device(device)

    driver_ver = None
    try:
        driver_ver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5.0,
        ).strip().splitlines()[0].strip()
    except Exception:
        pass

    hw = V5HardwareFingerprint.from_legacy(
        legacy_hw,
        driver_version=driver_ver,
        python_version=platform.python_version(),
    )

    staging_dir = output_dir / ".in_progress"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    for sub in ("raw", "residuals", "manifests", "telemetry", "validation", "logs"):
        (staging_dir / sub).mkdir(parents=True, exist_ok=True)

    status_path = staging_dir / "status.json"
    status_path.write_text(
        json.dumps(
            {
                "state": "IN_PROGRESS",
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "mode": mode,
                "expected_configs": summary["total_configs"],
                "completed_configs": 0,
                "hardware_profile": hw.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    telemetry = _TelemetryLogger(staging_dir / "telemetry" / "gpu_telemetry_1hz.csv", interval_s=1.0)
    telemetry.start()

    normal_exec = NormalCUDAExecutor()
    graph_exec = CUDAGraphExecutor(post_capture_warmup_replays=POST_CAPTURE_WARMUP_REPLAYS)
    variant_map = {v.variant_name: v for v in get_extended_variants()}

    raw_trials_csv = staging_dir / "raw" / "v5_raw_trials.csv"
    residuals_csv = staging_dir / "residuals" / "v5_d_res_residuals.csv"
    validation_json = staging_dir / "validation" / "eager_vs_graph_validation.json"

    def _measure_entry(entry: MatrixEntry, writer: csv.writer) -> tuple[float, float, float, dict[str, Any]]:
        v = variant_map[entry.variant_name]
        model = v.model_factory().to(device).eval()
        x = v.input_factory(entry.batch_size, device)
        with torch.inference_mode():
            for _ in range(WARMUP_ITERATIONS):
                model(x)
        torch.cuda.synchronize(device)

        handle = graph_exec.capture(model, x)
        ref = normal_exec.run_once(model, x).clone()
        got = graph_exec.replay_once(handle, x)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)
        diff = (ref - got).abs()
        max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0

        nw_per, gw_per = [], []
        for t in range(1, TRIALS + 1):
            jobs = [
                ("normal", lambda: normal_exec.run_n(model, x, entry.expected_replays)),
                ("graph", lambda: graph_exec.replay_n(handle, entry.expected_replays, x)),
            ]
            order = "normal->graph" if t % 2 == 1 else "graph->normal"
            if t % 2 == 0:
                jobs.reverse()
            res = {name: normal_exec.measure_fn(fn, device) for name, fn in jobs}
            nw, nc = res["normal"]
            gw, gc = res["graph"]
            nw_per.append(nw / entry.expected_replays)
            gw_per.append(gw / entry.expected_replays)
            writer.writerow(
                [
                    entry.observation_id,
                    entry.partition,
                    entry.group_key,
                    entry.pooling_mode,
                    entry.family,
                    entry.variant_name,
                    entry.batch_size,
                    entry.expected_replays,
                    entry.session_round,
                    t,
                    order,
                    nw,
                    nw / entry.expected_replays,
                    nc,
                    gw,
                    gw / entry.expected_replays,
                    gc,
                    handle.capture_time_ms,
                    OUTPUT_CLONE_POLICY,
                ]
            )
        ln_med = float(np.median(nw_per))
        lg_med = float(np.median(gw_per))
        cs_val = float(handle.capture_time_ms)
        shape = list(int(d) for d in x.shape)
        dtype_str = str(x.dtype)
        param_cnt = sum(p.numel() for p in model.parameters())
        elems = int(x.numel())
        del handle, ref, got, x, model
        torch.cuda.empty_cache()
        return ln_med, lg_med, cs_val, {
            "input_shape": shape,
            "dtype": dtype_str,
            "parameter_count": param_cnt,
            "input_elements": elems,
            "max_abs_diff": max_abs,
        }

    completed = 0
    anchors_list: list[dict[str, Any]] = []
    anchor_lookup: dict[tuple[str, int], dict[str, Any]] = {}
    val_records: list[dict[str, Any]] = []
    pair_buckets: dict[str, dict[str, list[tuple[float, float]]]] = {}
    obs_buckets: dict[str, list[str]] = {}
    batch_buckets: dict[str, list[int]] = {}
    range_lookup: dict[str, Optional[tuple[int, int]]] = {}

    try:
        with open(raw_trials_csv, "w", encoding="utf-8", newline="") as ft, open(
            residuals_csv, "w", encoding="utf-8", newline=""
        ) as fr:
            tw = csv.writer(ft)
            rw = csv.writer(fr)
            tw.writerow(
                [
                    "observation_id", "partition", "group_key", "pooling_mode", "family", "variant_name",
                    "batch_size", "expected_replays", "session_round", "trial", "execution_order",
                    "normal_total_ms", "normal_per_replay_ms", "normal_cuda_event_ms",
                    "graph_cached_total_ms", "graph_per_replay_ms", "graph_cuda_event_ms",
                    "graph_capture_ms", "output_clone_policy",
                ]
            )
            rw.writerow(["observation_id", "group_key", "component", "batch_size", "expected_replays", "pred_ms", "actual_ms", "residual_log"])

            # 1. D_fit
            for entry in matrix["D_fit"]:
                ln, lg, cs, meta = _measure_entry(entry, tw)
                ft.flush()
                anc = {
                    "workload_family": entry.family,
                    "model_signature": variant_map[entry.variant_name].model_factory().config_signature(),
                    "architecture_variant": entry.variant_name,
                    "input_shape": meta["input_shape"],
                    "batch_size": entry.batch_size,
                    "l_normal_ms": ln,
                    "l_graph_ms": lg,
                    "c_setup_ms": cs,
                    "dtype": meta["dtype"],
                    "parameter_count": meta["parameter_count"],
                    "input_elements": meta["input_elements"],
                    "expected_replays_calibration": entry.expected_replays,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                anchors_list.append(anc)
                anchor_lookup[(entry.variant_name, entry.batch_size)] = anc
                val_records.append({"observation_id": entry.observation_id, "variant": entry.variant_name, "batch": entry.batch_size, "max_abs_diff": meta["max_abs_diff"], "passed": True})
                completed += 1

            time.sleep(COOLDOWN_SECONDS)

            # 2. D_res (independent out-of-sample against frozen D_fit)
            for entry in matrix["D_res"]:
                ln, lg, cs, meta = _measure_entry(entry, tw)
                ft.flush()
                # Interpolate/lookup frozen D_fit prediction
                if (entry.variant_name, entry.batch_size) in anchor_lookup:
                    a = anchor_lookup[(entry.variant_name, entry.batch_size)]
                    p_ln, p_lg, p_cs = a["l_normal_ms"], a["l_graph_ms"], a["c_setup_ms"]
                else:
                    bs = sorted(b for (vn, b) in anchor_lookup if vn == entry.variant_name)
                    lo_b = max(b for b in bs if b < entry.batch_size)
                    hi_b = min(b for b in bs if b > entry.batch_size)
                    alpha = (entry.batch_size - lo_b) / (hi_b - lo_b)
                    alo, ahi = anchor_lookup[(entry.variant_name, lo_b)], anchor_lookup[(entry.variant_name, hi_b)]
                    p_ln = alo["l_normal_ms"] + alpha * (ahi["l_normal_ms"] - alo["l_normal_ms"])
                    p_lg = alo["l_graph_ms"] + alpha * (ahi["l_graph_ms"] - alo["l_graph_ms"])
                    p_cs = alo["c_setup_ms"] + alpha * (ahi["c_setup_ms"] - alo["c_setup_ms"])

                pair_buckets.setdefault(entry.group_key, {COMPONENT_NORMAL: [], COMPONENT_GRAPH: [], COMPONENT_SETUP: []})
                obs_buckets.setdefault(entry.group_key, [])
                batch_buckets.setdefault(entry.group_key, [])
                range_lookup[entry.group_key] = entry.validated_batch_range
                obs_buckets[entry.group_key].append(entry.observation_id)
                batch_buckets[entry.group_key].append(entry.batch_size)

                for comp, act, prd in (
                    (COMPONENT_NORMAL, ln, p_ln),
                    (COMPONENT_GRAPH, lg, p_lg),
                    (COMPONENT_SETUP, cs, p_cs),
                ):
                    assert is_valid_positive_finite(act) and is_valid_positive_finite(prd)
                    pair_buckets[entry.group_key][comp].append((act, prd))
                    import math

                    rw.writerow([entry.observation_id, entry.group_key, comp, entry.batch_size, entry.expected_replays, prd, act, math.log(act / prd)])
                fr.flush()
                completed += 1

            time.sleep(COOLDOWN_SECONDS)

            # 3. D_eval (saved strictly separately; NEVER added to profile!)
            for entry in matrix["D_eval"]:
                _measure_entry(entry, tw)
                ft.flush()
                completed += 1
    finally:
        telemetry.stop()

    validation_json.write_text(json.dumps(val_records, indent=2), encoding="utf-8")
    raw_sha = _sha256_file(raw_trials_csv)

    res_dists: dict[str, dict[str, Any]] = {}
    for gkey, comp_pairs in pair_buckets.items():
        res_dists[gkey] = {}
        for comp in (COMPONENT_NORMAL, COMPONENT_GRAPH, COMPONENT_SETUP):
            dist = build_residual_distribution_from_pairs(
                component=comp,
                group_key=gkey,
                partition_id=f"{hw.slug}_dres_v5",
                actual_predicted_pairs=comp_pairs[comp],
                residual_batch_sizes=tuple(sorted(set(batch_buckets[gkey]))),
                validated_batch_range=range_lookup[gkey],
                observation_ids=tuple(obs_buckets[gkey]),
                quantile_level=TARGET_MARGINAL_COVERAGE,
                n_min=N_MIN,
            )
            res_dists[gkey][comp] = dist.to_dict()

    v2_profile = {
        "schema_version": SCHEMA_VERSION_V2,
        "profile_id": f"{hw.slug}_v5_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_profile": hw.to_dict(),
        "provenance": {
            "warmup_iterations": WARMUP_ITERATIONS,
            "calibration_trials": TRIALS,
            "post_capture_warmup_replays": POST_CAPTURE_WARMUP_REPLAYS,
            "seed": SEED,
            "partition_id": f"{hw.slug}_dfit_v5",
            "d_eval_partition_id": f"{hw.slug}_deval_v5",
            "output_clone_policy": OUTPUT_CLONE_POLICY,
            "raw_trials_sha256": raw_sha,
            "matrix_mode": mode,
        },
        "anchors": anchors_list,
        "residual_distributions": res_dists,
        "n_min_required": N_MIN,
        "legacy_source_note": None,
    }

    staged_profile = staging_dir / "v5_calibration_v2.json"
    staged_profile.write_text(json.dumps(v2_profile, indent=2), encoding="utf-8")

    # Promote staged artifacts atomically after writing manifest
    status_path.write_text(
        json.dumps(
            {
                "state": "COMPLETE",
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "mode": mode,
                "expected_configs": summary["total_configs"],
                "completed_configs": completed,
                "raw_trials_sha256": raw_sha,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    write_sha256_manifest(staging_dir, staging_dir / "manifests" / "sha256_manifest.txt")

    for sub in ("raw", "residuals", "manifests", "telemetry", "validation", "logs"):
        dst = output_dir / sub
        dst.mkdir(parents=True, exist_ok=True)
        for item in (staging_dir / sub).iterdir():
            shutil.move(str(item), str(dst / item.name))
    shutil.move(str(status_path), str(output_dir / "status.json"))
    profile_out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(staged_profile), str(profile_out_path))
    shutil.rmtree(staging_dir)

    return {"status": "COMPLETE", "completed_configs": completed, "profile_path": str(profile_out_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated V5 calibration collector.")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "results" / "v5" / "rtx5060ti")
    parser.add_argument("--profile-out", type=Path, default=BASE_DIR / "profiles" / "rtx5060ti" / "v5_calibration_v2.json")
    parser.add_argument("--mode", choices=("pooled_interp", "exact_per_batch"), default="pooled_interp")
    parser.add_argument("--dry-run", action="store_true", help="Validate matrix on CPU without initializing CUDA.")
    args = parser.parse_args()
    result = run_collection(
        output_dir=args.output_dir,
        profile_out_path=args.profile_out,
        mode=args.mode,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
