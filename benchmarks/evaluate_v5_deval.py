"""V5 Stage 4C-3 Held-Out D_eval Evaluation Runner.

Executes the 36 held-out D_eval configurations (3 architectures x {4, 32, 128} x {1, 10, 100, 1000})
using a frozen V5 calibration profile in strict read-only mode:
- Verifies frozen profile SHA-256 before and after evaluation
- Verifies native hardware match (EXACT_NATIVE)
- Locks all 36 decisions via V5AdaptiveExecutor.plan() BEFORE any D_eval GPU timing
- Runs controlled one-time eager-vs-Graph output validation per (variant, batch)
- Collects 7 alternating trials per configuration with warmup=50, post_capture_warmup=3,
  and symmetric_no_clone semantics
- Records 1 Hz GPU telemetry, raw trials, per-config results, summary, failures, and SHA-256 manifest
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine.v5.calibration_manager import CalibrationManager
from engine.v5.contracts import (
    COMPONENT_GRAPH,
    COMPONENT_NORMAL,
    COMPONENT_SETUP,
    OUTPUT_CLONE_POLICY,
    V5HardwareFingerprint,
    WorkloadDescriptor,
)
from engine.v5.v5_executor import V5AdaptiveExecutor

WARMUP_ITERATIONS: int = 50
POST_CAPTURE_WARMUP_REPLAYS: int = 3
TRIALS: int = 7
SEED: int = 42
DEVAL_VARIANTS: tuple[str, ...] = ("mlp_baseline", "cnn_baseline", "transformer_baseline")
DEVAL_BATCHES: tuple[int, ...] = (4, 32, 128)
DEVAL_REPLAYS: tuple[int, ...] = (1, 10, 100, 1000)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


class _TelemetryLogger:
    """Lightweight 1 Hz nvidia-smi telemetry logger."""

    def __init__(self, out_csv: Path, interval_s: float = 1.0) -> None:
        self.out_csv = out_csv
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(self.out_csv, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(
                [
                    "timestamp_utc",
                    "gpu_name",
                    "temp_c",
                    "util_gpu_pct",
                    "mem_used_mib",
                    "mem_total_mib",
                    "power_w",
                    "clocks_sm_mhz",
                    "clocks_mem_mhz",
                ]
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


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"configs": 0}
    correct = sum(1 for r in rows if r["decision_correct"])
    cg = sum(1 for r in rows if r["classification"] == "correct_graph")
    cn = sum(1 for r in rows if r["classification"] == "correct_normal")
    hg = sum(1 for r in rows if r["classification"] == "harmful_graph")
    conv_n = sum(1 for r in rows if r["classification"] == "conservative_normal")
    conf_hg = sum(1 for r in rows if r["classification"] == "harmful_graph" and r["confidence"] == "HIGH")
    tied = sum(1 for r in rows if r["effectively_tied"])
    graph_sel = sum(1 for r in rows if r["executed_strategy"] == "CUDA Graph")
    actual_g_win = sum(1 for r in rows if r["actual_faster"] == "CUDA Graph")
    regrets = [float(r["regret_ms"]) for r in rows]
    conf_dist = dict(Counter(r["confidence"] for r in rows))
    n_hit = sum(1 for r in rows if r["pred_normal_interval_hit"])
    g_hit = sum(1 for r in rows if r["pred_graph_interval_hit"])
    j_hit = sum(1 for r in rows if r["pred_normal_interval_hit"] and r["pred_graph_interval_hit"])
    return {
        "configs": n,
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / n, 2),
        "correct_graph": cg,
        "correct_normal": cn,
        "harmful_graph": hg,
        "conservative_normal": conv_n,
        "confident_graph_harmful": conf_hg,
        "effectively_tied_lt1pct": tied,
        "graph_selection_rate_pct": round(100.0 * graph_sel / n, 2),
        "actual_graph_win_rate_pct": round(100.0 * actual_g_win / n, 2),
        "normal_fallback_rate_pct": round(100.0 * (n - graph_sel) / n, 2),
        "total_regret_ms": round(sum(regrets), 4),
        "mean_regret_ms": round(sum(regrets) / n, 4),
        "max_regret_ms": round(max(regrets), 4),
        "normal_interval_hits": n_hit,
        "normal_interval_coverage_pct": round(100.0 * n_hit / n, 2),
        "graph_e2e_interval_hits": g_hit,
        "graph_e2e_interval_coverage_pct": round(100.0 * g_hit / n, 2),
        "joint_interval_hits": j_hit,
        "joint_interval_coverage_pct": round(100.0 * j_hit / n, 2),
        "confidence_distribution": conf_dist,
    }


def _summarize_telemetry(csv_path: Path) -> dict[str, Any]:
    if not csv_path.exists():
        return {"samples": 0}
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {"samples": 0}

    def _col_stats(col: str) -> Optional[dict[str, float]]:
        vals = []
        for r in rows:
            v = r.get(col, "")
            if v not in ("", "None", "N/A", "[N/A]", None):
                try:
                    vals.append(float(v))
                except ValueError:
                    pass
        if not vals:
            return None
        return {
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
            "mean": round(sum(vals) / len(vals), 2),
        }

    return {
        "samples": len(rows),
        "temp_c": _col_stats("temp_c"),
        "util_gpu_pct": _col_stats("util_gpu_pct"),
        "mem_used_mib": _col_stats("mem_used_mib"),
        "power_w": _col_stats("power_w"),
        "clocks_sm_mhz": _col_stats("clocks_sm_mhz"),
        "clocks_mem_mhz": _col_stats("clocks_mem_mhz"),
    }


def run_evaluation(
    profile_path: Path,
    output_dir: Path,
    expected_sha256: Optional[str] = None,
) -> dict[str, Any]:
    import numpy as np
    import torch

    from engine.cuda_graph_executor import CUDAGraphExecutor
    from engine.hardware_profile import HardwareFingerprint as LegacyHardwareFingerprint
    from engine.normal_cuda_executor import NormalCUDAExecutor
    from models.variants import get_extended_variants

    if not profile_path.exists():
        raise FileNotFoundError(f"Frozen profile not found: {profile_path}")

    profile_sha_before = _sha256_file(profile_path)
    if expected_sha256 and profile_sha_before != expected_sha256.strip().upper():
        raise RuntimeError(
            f"Frozen profile SHA-256 mismatch: expected {expected_sha256.upper()}, got {profile_sha_before}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; cannot run D_eval GPU evaluation.")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda")
    legacy_hw = LegacyHardwareFingerprint.from_device(device)

    driver_ver = None
    try:
        driver_ver = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                timeout=5.0,
            )
            .strip()
            .splitlines()[0]
            .strip()
        )
    except Exception:
        pass

    hw = V5HardwareFingerprint.from_legacy(
        legacy_hw,
        driver_version=driver_ver,
        python_version=platform.python_version(),
    )

    loaded = CalibrationManager().load_profile(str(profile_path), target_hardware=hw)
    if loaded.error_code is not None or loaded.match_result.status != "EXACT_NATIVE":
        raise RuntimeError(
            f"Hardware/profile mismatch: error={loaded.error_code}, match={loaded.match_result.status}"
        )

    normal_exec = NormalCUDAExecutor()
    graph_exec = CUDAGraphExecutor(post_capture_warmup_replays=POST_CAPTURE_WARMUP_REPLAYS)
    v5_exec = V5AdaptiveExecutor(
        target_hardware=hw,
        normal_executor=normal_exec,
        graph_executor=graph_exec,
    )

    eval_dir = output_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    gpu_slug = output_dir.name

    variant_map = {v.variant_name: v for v in get_extended_variants()}
    fam_map = {
        "mlp_baseline": ("mlp", "MLP:512->512->512->512->10"),
        "cnn_baseline": ("cnn", "CNN:3x32x32->C32->10"),
        "transformer_baseline": ("transformer", "Transformer:L2_D128_H4_S64->10"),
    }

    # Build exact 36-config D_eval matrix & lock decisions BEFORE any GPU timing
    configs: list[dict[str, Any]] = []
    locked_records: list[dict[str, Any]] = []
    for vname in DEVAL_VARIANTS:
        fam, sig = fam_map[vname]
        vspec = variant_map[vname]
        tmp_model = vspec.model_factory()
        param_cnt = sum(p.numel() for p in tmp_model.parameters())
        del tmp_model
        for b in DEVAL_BATCHES:
            sample_x = vspec.input_factory(b, torch.device("cpu"))
            ishape = tuple(int(d) for d in sample_x.shape)
            ielements = int(sample_x.numel())
            dtype_str = str(sample_x.dtype)
            del sample_x
            for n in DEVAL_REPLAYS:
                obs_id = f"{gpu_slug}:deval:{vname}:b{b}:n{n}:r1"
                desc = WorkloadDescriptor(
                    workload_family=fam,
                    model_signature=sig,
                    architecture_variant=vname,
                    input_shape=ishape,
                    batch_size=b,
                    dtype=dtype_str,
                    parameter_count=param_cnt,
                    input_elements=ielements,
                    expected_replays=n,
                )
                plan_rec = v5_exec.plan(desc, profile_path=profile_path)
                configs.append(
                    {
                        "observation_id": obs_id,
                        "family": fam,
                        "variant_name": vname,
                        "batch_size": b,
                        "expected_replays": n,
                        "descriptor": desc,
                        "plan": plan_rec,
                    }
                )
                locked_records.append(plan_rec.to_dict())

    locked_json = eval_dir / "v5_deval_decisions_locked.json"
    locked_json.write_text(json.dumps(locked_records, indent=2), encoding="utf-8")

    start_utc = datetime.now(timezone.utc).isoformat()
    telemetry = _TelemetryLogger(eval_dir / "gpu_telemetry_1hz.csv", interval_s=1.0)
    telemetry.start()

    raw_trials_csv = eval_dir / "v5_deval_raw_trials.csv"
    results_csv = eval_dir / "v5_deval_results.csv"
    validation_json = eval_dir / "validation_evidence.json"
    failures_json = eval_dir / "failures.json"
    summary_json = eval_dir / "evaluation_summary.json"
    manifest_txt = eval_dir / "sha256_manifest.txt"

    val_evidence_map: dict[str, dict[str, Any]] = {}
    result_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    try:
        with open(raw_trials_csv, "w", encoding="utf-8", newline="") as ft:
            tw = csv.writer(ft)
            tw.writerow(
                [
                    "observation_id",
                    "variant_name",
                    "batch_size",
                    "expected_replays",
                    "trial",
                    "execution_order",
                    "normal_wall_ms",
                    "graph_cached_wall_ms",
                    "graph_capture_ms",
                    "graph_e2e_wall_ms",
                    "normal_cuda_event_ms",
                    "graph_cuda_event_ms",
                    "output_clone_policy",
                ]
            )

            for vname in DEVAL_VARIANTS:
                vspec = variant_map[vname]
                for b in DEVAL_BATCHES:
                    val_key = f"{vname}:b{b}"
                    model = vspec.model_factory().to(device).eval()
                    x = vspec.input_factory(b, device)
                    with torch.inference_mode():
                        for _ in range(WARMUP_ITERATIONS):
                            model(x)
                    torch.cuda.synchronize(device)

                    # Controlled one-time output validation via V5AdaptiveExecutor
                    desc_for_val = next(
                        c["descriptor"] for c in configs if c["variant_name"] == vname and c["batch_size"] == b
                    )
                    ev = v5_exec.validate_graph_output(model, x, desc_for_val)
                    val_evidence_map[val_key] = ev.to_dict()

                    # Capture graph once for timing this (variant, batch) across N in {1, 10, 100, 1000}
                    handle = graph_exec.capture(model, x)
                    capture_ms = float(handle.capture_time_ms)

                    for cfg in [c for c in configs if c["variant_name"] == vname and c["batch_size"] == b]:
                        n = cfg["expected_replays"]
                        obs_id = cfg["observation_id"]
                        plan_rec = cfg["plan"]
                        dec = plan_rec.decision
                        conf = dec.confidence
                        pred = plan_rec.prediction

                        nw_list, gw_list, ge2e_list = [], [], []
                        for t in range(1, TRIALS + 1):
                            jobs = [
                                ("normal", lambda: normal_exec.run_n(model, x, n)),
                                ("graph", lambda: graph_exec.replay_n(handle, n, x)),
                            ]
                            order = "normal->graph" if t % 2 == 1 else "graph->normal"
                            if t % 2 == 0:
                                jobs.reverse()
                            res = {name: normal_exec.measure_fn(fn, device) for name, fn in jobs}
                            nw, nc = res["normal"]
                            gw, gc = res["graph"]
                            ge2e = capture_ms + gw
                            nw_list.append(nw)
                            gw_list.append(gw)
                            ge2e_list.append(ge2e)
                            tw.writerow(
                                [
                                    obs_id,
                                    vname,
                                    b,
                                    n,
                                    t,
                                    order,
                                    nw,
                                    gw,
                                    capture_ms,
                                    ge2e,
                                    nc,
                                    gc,
                                    OUTPUT_CLONE_POLICY,
                                ]
                            )
                        ft.flush()

                        actual_normal_ms = float(np.median(nw_list))
                        actual_graph_cached_ms = float(np.median(gw_list))
                        actual_graph_e2e_ms = capture_ms + actual_graph_cached_ms
                        actual_speedup = actual_normal_ms / actual_graph_e2e_ms if actual_graph_e2e_ms > 0 else 0.0
                        actual_faster = "CUDA Graph" if actual_graph_e2e_ms < actual_normal_ms else "Normal CUDA"
                        rel_diff_pct = (
                            100.0 * abs(actual_normal_ms - actual_graph_e2e_ms) / actual_normal_ms
                            if actual_normal_ms > 0
                            else 0.0
                        )
                        effectively_tied = rel_diff_pct < 1.0

                        selected = dec.selected_strategy
                        executed = selected
                        runtime_fallback = False
                        fallback_code = ""
                        if selected == "CUDA Graph" and not ev.passed:
                            executed = "Normal CUDA"
                            runtime_fallback = True
                            fallback_code = "GRAPH_OUTPUT_MISMATCH"

                        oracle_ms = min(actual_normal_ms, actual_graph_e2e_ms)
                        executed_cost_ms = actual_graph_e2e_ms if executed == "CUDA Graph" else actual_normal_ms
                        regret_ms = max(0.0, executed_cost_ms - oracle_ms)

                        decision_correct = executed == actual_faster
                        if executed == "CUDA Graph" and actual_faster == "CUDA Graph":
                            classification = "correct_graph"
                        elif executed == "Normal CUDA" and actual_faster == "Normal CUDA":
                            classification = "correct_normal"
                        elif executed == "CUDA Graph" and actual_faster == "Normal CUDA":
                            classification = "harmful_graph"
                        else:
                            classification = "conservative_normal"

                        iv_n = plan_rec.intervals[COMPONENT_NORMAL]
                        iv_g = plan_rec.intervals[COMPONENT_GRAPH]
                        iv_s = plan_rec.intervals[COMPONENT_SETUP]
                        pred_n_lo = dec.t_normal_lower_ms
                        pred_n_hi = dec.t_normal_upper_ms
                        pred_g_lo = dec.t_graph_lower_ms
                        pred_g_hi = dec.t_graph_upper_ms

                        n_hit = bool(
                            iv_n.valid
                            and pred_n_lo is not None
                            and pred_n_hi is not None
                            and pred_n_lo <= actual_normal_ms <= pred_n_hi
                        )
                        g_hit = bool(
                            iv_g.valid
                            and iv_s.valid
                            and pred_g_lo is not None
                            and pred_g_hi is not None
                            and pred_g_lo <= actual_graph_e2e_ms <= pred_g_hi
                        )

                        result_rows.append(
                            {
                                "observation_id": obs_id,
                                "family": cfg["family"],
                                "variant_name": vname,
                                "batch_size": b,
                                "expected_replays": n,
                                "match_level": pred.match_level if pred else "none",
                                "confidence": conf.level,
                                "selected_strategy": selected,
                                "executed_strategy": executed,
                                "runtime_fallback_occurred": runtime_fallback,
                                "fallback_reason_code": fallback_code,
                                "decision_category": dec.decision_category,
                                "reason_code": dec.reason_code,
                                "blocking_reasons": ";".join(conf.blocking_reasons),
                                "output_val_available": True,
                                "output_val_passed": ev.passed,
                                "output_val_max_abs_diff": ev.max_abs_diff,
                                "pred_normal_lower_ms": pred_n_lo,
                                "pred_normal_upper_ms": pred_n_hi,
                                "pred_graph_lower_ms": pred_g_lo,
                                "pred_graph_upper_ms": pred_g_hi,
                                "safety_margin_ms": dec.safety_margin_ms,
                                "conservative_inequality_passed": dec.conservative_inequality_passed,
                                "actual_normal_ms": actual_normal_ms,
                                "actual_graph_cached_ms": actual_graph_cached_ms,
                                "actual_capture_ms": capture_ms,
                                "actual_graph_e2e_ms": actual_graph_e2e_ms,
                                "actual_speedup": actual_speedup,
                                "actual_faster": actual_faster,
                                "effectively_tied": effectively_tied,
                                "rel_diff_pct": rel_diff_pct,
                                "decision_correct": decision_correct,
                                "classification": classification,
                                "regret_ms": regret_ms,
                                "pred_normal_interval_hit": n_hit,
                                "pred_graph_interval_hit": g_hit,
                            }
                        )

                    del handle, x, model
                    torch.cuda.empty_cache()
    finally:
        telemetry.stop()

    end_utc = datetime.now(timezone.utc).isoformat()

    if result_rows:
        with open(results_csv, "w", encoding="utf-8", newline="") as fr:
            writer = csv.DictWriter(fr, fieldnames=list(result_rows[0].keys()))
            writer.writeheader()
            writer.writerows(result_rows)

    validation_json.write_text(json.dumps(val_evidence_map, indent=2), encoding="utf-8")
    failures_json.write_text(json.dumps(failures, indent=2), encoding="utf-8")

    profile_sha_after = _sha256_file(profile_path)
    summary = {
        "start_utc": start_utc,
        "end_utc": end_utc,
        "frozen_profile_path": str(profile_path),
        "frozen_profile_sha256": profile_sha_before,
        "frozen_profile_unchanged_after": profile_sha_before == profile_sha_after,
        "completed_configs": len(result_rows),
        "failed_configs": len(failures),
        "overall": _summarize_group(result_rows),
        "by_architecture": {
            v: _summarize_group([r for r in result_rows if r["variant_name"] == v]) for v in DEVAL_VARIANTS
        },
        "by_batch_size": {
            str(b): _summarize_group([r for r in result_rows if r["batch_size"] == b]) for b in DEVAL_BATCHES
        },
        "by_replay_count": {
            str(n): _summarize_group([r for r in result_rows if r["expected_replays"] == n]) for n in DEVAL_REPLAYS
        },
        "by_confidence": {
            lvl: _summarize_group([r for r in result_rows if r["confidence"] == lvl])
            for lvl in ("HIGH", "MEDIUM", "LOW")
            if any(r["confidence"] == lvl for r in result_rows)
        },
        "telemetry_summary": _summarize_telemetry(eval_dir / "gpu_telemetry_1hz.csv"),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write SHA-256 manifest for all files in evaluation/
    manifest_lines = []
    for p in sorted(eval_dir.rglob("*")):
        if not p.is_file() or p.resolve() == manifest_txt.resolve():
            continue
        rel = p.relative_to(eval_dir).as_posix()
        manifest_lines.append(f"{_sha256_file(p)}  {rel}")
    manifest_txt.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    return {
        "status": "COMPLETE",
        "completed_configs": len(result_rows),
        "failed_configs": len(failures),
        "frozen_profile_unchanged_after": profile_sha_before == profile_sha_after,
        "output_dir": str(eval_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="V5 Stage 4C-3 Held-Out D_eval Evaluation Runner.")
    parser.add_argument("--profile", type=Path, required=True, help="Path to frozen v5_calibration_v2.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="Base V5 GPU result directory (writes to <output-dir>/evaluation/)")
    parser.add_argument("--expected-sha256", type=str, default=None, help="Optional expected SHA-256 of frozen profile")
    args = parser.parse_args()
    res = run_evaluation(
        profile_path=args.profile,
        output_dir=args.output_dir,
        expected_sha256=args.expected_sha256,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
