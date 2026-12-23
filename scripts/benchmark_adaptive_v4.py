"""Adaptive CUDA Execution Benchmark — Version 4.

Preserves V3 as baseline; writes all V4 outputs to results/version_4/.
Implements:
  - Consistent persistent capture stream & documented post-capture warmup replays
  - Symmetric output cloning across Normal CUDA and CUDA Graph
  - Separate First-Use (includes C_setup) and Cached (excludes C_setup) scenarios
  - Full numeric schema for prediction audit, confidence, and error analysis

Run from project root:
    python scripts/benchmark_adaptive_v4.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from models.mlp import InferenceMLP
from scripts.adaptive_executor_v4 import AdaptiveCUDAExecutorV4, compute_break_even_v4
from scripts.gpu_monitor import GPUMonitor

RESULTS_DIR = BASE_DIR / "results" / "version_4"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZES = [1, 16, 64, 256, 1024]
REPETITION_COUNTS = [1, 10, 100, 1000]
WARMUP_ITERATIONS = 50
POST_CAPTURE_WARMUP_REPLAYS = 3
CALIBRATION_TRIALS = 10
BENCHMARK_TRIALS = 15
SETUP_TRIALS = 15
INPUT_POOL_SIZE = 8
MIN_IMPROVEMENT_PCT = 5.0
NOISE_SIGMA_FACTOR = 1.0
CLONE_OUTPUTS = True
SEED = 42


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "p95": float(np.percentile(arr, 95)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("benchmark_adaptive_v4")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the CUDA-enabled PyTorch installation.")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda")

    logger = setup_logger(RESULTS_DIR / "adaptive_v4_benchmark.log")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_props = torch.cuda.get_device_properties(0)
    pytorch_ver = str(torch.__version__)
    cuda_ver = str(torch.version.cuda)

    logger.info("=" * 84)
    logger.info("ADAPTIVE CUDA EXECUTION SELECTION — VERSION 4")
    logger.info("GPU: %s (%.2f GB VRAM)", gpu_name, gpu_props.total_memory / 1024**3)
    logger.info("PyTorch: %s | CUDA: %s", pytorch_ver, cuda_ver)
    logger.info(
        "Warmup: %d | Post-capture warmup: %d | Cal trials: %d | Bench trials: %d | Clone outputs: %s",
        WARMUP_ITERATIONS,
        POST_CAPTURE_WARMUP_REPLAYS,
        CALIBRATION_TRIALS,
        BENCHMARK_TRIALS,
        CLONE_OUTPUTS,
    )
    logger.info("=" * 84)

    model = InferenceMLP().to(device).eval()
    model_name = model.config_signature()
    executor = AdaptiveCUDAExecutorV4(
        min_improvement_pct=MIN_IMPROVEMENT_PCT,
        noise_sigma_factor=NOISE_SIGMA_FACTOR,
        warmup_iterations=WARMUP_ITERATIONS,
        post_capture_warmup_replays=POST_CAPTURE_WARMUP_REPLAYS,
        calibration_trials=CALIBRATION_TRIALS,
        setup_trials=SETUP_TRIALS,
        clone_outputs=CLONE_OUTPUTS,
    )

    gpu_monitor = GPUMonitor(interval_s=0.5)
    gpu_monitor.start(initial_phase="startup")

    trial_rows: list[dict] = []
    result_rows: list[dict] = []
    audit_rows: list[dict] = []

    try:
        for batch in BATCH_SIZES:
            logger.info("--- Batch size: %d ---", batch)
            x_pool = [torch.randn(batch, 512, device=device) for _ in range(INPUT_POOL_SIZE)]

            # Warmup
            with torch.inference_mode():
                for i in range(WARMUP_ITERATIONS):
                    model(x_pool[i % INPUT_POOL_SIZE])
            torch.cuda.synchronize()

            # Independent benchmark graph setup using the same _capture_graph method
            gpu_monitor.set_phase(f"graph_setup_b{batch}")
            setup_times: list[float] = []
            graph = static_input = static_output = None
            for trial_idx in range(SETUP_TRIALS):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                cg, ci, co = executor._capture_graph(model, x_pool[0])
                setup_times.append((time.perf_counter() - t0) * 1000.0)
                if trial_idx == SETUP_TRIALS - 1:
                    graph, static_input, static_output = cg, ci, co
                else:
                    del cg, ci, co

            # Post-capture warmup replays (documented exclusion)
            with torch.inference_mode():
                for _ in range(POST_CAPTURE_WARMUP_REPLAYS):
                    static_input.copy_(x_pool[1])
                    graph.replay()
            torch.cuda.synchronize()

            # Numerical equivalence check
            with torch.inference_mode():
                normal_ref = model(x_pool[1]).clone()
            static_input.copy_(x_pool[1])
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(normal_ref, static_output.clone(), rtol=1e-4, atol=1e-5)

            bench_setup_med = float(np.median(setup_times))

            for n in REPETITION_COUNTS:
                # Calibrate for BOTH first_use and cached scenarios
                gpu_monitor.set_phase(f"calibrate_b{batch}_n{n}")
                cal_fu = executor.calibrate(model, x_pool[0], expected_repetitions=n, scenario="first_use")
                cal_ca = executor.calibrate(model, x_pool[0], expected_repetitions=n, scenario="cached")

                def run_normal(reps: int = n) -> None:
                    with torch.inference_mode():
                        for idx in range(reps):
                            out = model(x_pool[idx % INPUT_POOL_SIZE])
                            if CLONE_OUTPUTS:
                                _ = out.clone()

                def run_graph_cached(reps: int = n) -> None:
                    with torch.inference_mode():
                        for idx in range(reps):
                            static_input.copy_(x_pool[idx % INPUT_POOL_SIZE])
                            graph.replay()
                            if CLONE_OUTPUTS:
                                _ = static_output.clone()

                def run_update_only(reps: int = n) -> None:
                    with torch.inference_mode():
                        for idx in range(reps):
                            static_input.copy_(x_pool[idx % INPUT_POOL_SIZE])

                def run_copy_only(reps: int = n) -> None:
                    with torch.inference_mode():
                        for _ in range(reps):
                            if CLONE_OUTPUTS:
                                _ = static_output.clone()

                def run_replay_only(reps: int = n) -> None:
                    with torch.inference_mode():
                        for _ in range(reps):
                            graph.replay()

                normal_walls, graph_cached_walls = [], []
                update_walls, copy_walls, replay_walls = [], [], []

                for trial in range(1, BENCHMARK_TRIALS + 1):
                    order = ("normal", "graph") if trial % 2 == 1 else ("graph", "normal")
                    measured = {}
                    for strat in order:
                        gpu_monitor.set_phase(f"bench_{strat}")
                        fn = run_normal if strat == "normal" else run_graph_cached
                        measured[strat] = executor._measure_wall_and_cuda(fn, device)[0]

                    uw = executor._measure_wall_and_cuda(run_update_only, device)[0]
                    cw = executor._measure_wall_and_cuda(run_copy_only, device)[0]
                    rw = executor._measure_wall_and_cuda(run_replay_only, device)[0]

                    nw = measured["normal"]
                    gw_cached = measured["graph"]
                    gw_first_use = bench_setup_med + gw_cached

                    normal_walls.append(nw)
                    graph_cached_walls.append(gw_cached)
                    update_walls.append(uw)
                    copy_walls.append(cw)
                    replay_walls.append(rw)

                    trial_rows.append({
                        "batch_size": batch,
                        "expected_repetitions": n,
                        "trial": trial,
                        "execution_order": "->".join(order),
                        "normal_wall_ms": nw,
                        "graph_cached_wall_ms": gw_cached,
                        "graph_first_use_wall_ms": gw_first_use,
                        "graph_setup_median_ms": bench_setup_med,
                        "input_update_wall_ms": uw,
                        "output_copy_wall_ms": cw,
                        "graph_replay_only_wall_ms": rw,
                    })

                nw_stats = summarize(normal_walls)
                gc_stats = summarize(graph_cached_walls)
                uw_med = float(np.median(update_walls))
                cw_med = float(np.median(copy_walls))
                rw_med = float(np.median(replay_walls))

                for scenario_name, cal_obj, actual_graph_med in [
                    ("first_use", cal_fu, bench_setup_med + gc_stats["median"]),
                    ("cached", cal_ca, gc_stats["median"]),
                ]:
                    pred_normal = cal_obj.first_use_normal_total_ms if scenario_name == "first_use" else cal_obj.cached_normal_total_ms
                    pred_graph = cal_obj.first_use_graph_total_ms if scenario_name == "first_use" else cal_obj.cached_graph_total_ms
                    pred_speedup = cal_obj.first_use_speedup if scenario_name == "first_use" else cal_obj.cached_speedup

                    actual_normal = nw_stats["median"]
                    actual_speedup = actual_normal / actual_graph_med if actual_graph_med > 0 else float("nan")
                    actual_faster = "CUDA Graph" if actual_graph_med < actual_normal else "Normal CUDA"

                    adaptive_actual = (
                        actual_graph_med if cal_obj.selected_method == "CUDA Graph" else actual_normal
                    )
                    adaptive_std = (
                        gc_stats["std"] if cal_obj.selected_method == "CUDA Graph" else nw_stats["std"]
                    )

                    correct = bool(cal_obj.selected_method == actual_faster)
                    if correct:
                        miss_type = "correct"
                    elif cal_obj.selected_method == "Normal CUDA":
                        miss_type = "conservative_miss"
                    else:
                        miss_type = "harmful_miss"

                    pred_err_graph_pct = (
                        (pred_graph - actual_graph_med) / actual_graph_med * 100.0
                        if actual_graph_med > 0
                        else 0.0
                    )
                    speedup_err_pct = (
                        (pred_speedup - actual_speedup) / actual_speedup * 100.0
                        if actual_speedup > 0
                        else 0.0
                    )

                    be_n, _ = compute_break_even_v4(
                        bench_setup_med,
                        actual_normal / n,
                        rw_med / n,
                        uw_med / n,
                        cw_med / n,
                    )

                    row = {
                        "gpu_name": gpu_name,
                        "pytorch_version": pytorch_ver,
                        "cuda_version": cuda_ver,
                        "model_name": model_name,
                        "batch_size": batch,
                        "expected_repetitions": n,
                        "execution_scenario": scenario_name,
                        "calibration_trial_count": CALIBRATION_TRIALS,
                        "benchmark_trial_count": BENCHMARK_TRIALS,
                        "normal_predicted_latency_ms": pred_normal,
                        "graph_predicted_latency_ms": pred_graph,
                        "normal_actual_latency_ms": actual_normal,
                        "graph_actual_latency_ms": actual_graph_med,
                        "adaptive_actual_latency_ms": adaptive_actual,
                        "normal_actual_std_ms": nw_stats["std"],
                        "graph_actual_std_ms": gc_stats["std"],
                        "adaptive_actual_std_ms": adaptive_std,
                        "graph_setup_latency_ms": bench_setup_med,
                        "graph_replay_latency_ms": rw_med,
                        "dynamic_input_update_latency_ms": uw_med,
                        "output_handling_latency_ms": cw_med,
                        "predicted_speedup": pred_speedup,
                        "actual_speedup": actual_speedup,
                        "selected_execution_method": cal_obj.selected_method,
                        "actual_faster_execution_method": actual_faster,
                        "prediction_correctness": correct,
                        "miss_type": miss_type,
                        "prediction_confidence": cal_obj.prediction_confidence,
                        "selection_reason": cal_obj.selection_reason,
                        "break_even_repetition_count": be_n,
                        "min_improvement_threshold_pct": MIN_IMPROVEMENT_PCT,
                        "noise_sigma_factor": NOISE_SIGMA_FACTOR,
                        "prediction_error_graph_pct": pred_err_graph_pct,
                        "speedup_error_pct": speedup_err_pct,
                    }
                    result_rows.append(row)
                    audit_rows.append({
                        "batch_size": batch,
                        "expected_repetitions": n,
                        "execution_scenario": scenario_name,
                        "normal_predicted_latency_ms": pred_normal,
                        "normal_actual_latency_ms": actual_normal,
                        "graph_predicted_latency_ms": pred_graph,
                        "graph_actual_latency_ms": actual_graph_med,
                        "predicted_speedup": pred_speedup,
                        "actual_speedup": actual_speedup,
                        "prediction_error_graph_pct": pred_err_graph_pct,
                        "speedup_error_pct": speedup_err_pct,
                        "selected_execution_method": cal_obj.selected_method,
                        "actual_faster_execution_method": actual_faster,
                        "prediction_correctness": correct,
                        "miss_type": miss_type,
                        "prediction_confidence": cal_obj.prediction_confidence,
                    })

                logger.info(
                    "  N=%4d | FirstUse: sel=%-11s act=%-11s (pred=%.2fx act=%.2fx) | Cached: sel=%-11s act=%.2fx",
                    n,
                    cal_fu.selected_method,
                    "CUDA Graph" if (bench_setup_med + gc_stats["median"]) < nw_stats["median"] else "Normal CUDA",
                    cal_fu.first_use_speedup,
                    nw_stats["median"] / (bench_setup_med + gc_stats["median"]),
                    cal_ca.selected_method,
                    nw_stats["median"] / gc_stats["median"],
                )

            del graph, static_input, static_output, x_pool
            torch.cuda.synchronize()
    finally:
        gpu_monitor.stop()

    results_df = pd.DataFrame(result_rows)
    trials_df = pd.DataFrame(trial_rows)
    audit_df = pd.DataFrame(audit_rows)

    summary_rows = []
    for sc in ("first_use", "cached"):
        sub = results_df[results_df["execution_scenario"] == sc]
        summary_rows.append({
            "execution_scenario": sc,
            "total_configs": int(len(sub)),
            "correct_decisions": int(sub["prediction_correctness"].sum()),
            "accuracy_pct": float(sub["prediction_correctness"].mean() * 100.0),
            "conservative_misses": int((sub["miss_type"] == "conservative_miss").sum()),
            "harmful_misses": int((sub["miss_type"] == "harmful_miss").sum()),
            "mean_abs_speedup_error_pct": float(sub["speedup_error_pct"].abs().mean()),
            "best_actual_speedup": float(sub["actual_speedup"].max()),
        })
    summary_df = pd.DataFrame(summary_rows)

    results_df.to_csv(RESULTS_DIR / "adaptive_v4_results.csv", index=False)
    trials_df.to_csv(RESULTS_DIR / "adaptive_v4_trials.csv", index=False)
    audit_df.to_csv(RESULTS_DIR / "adaptive_v4_prediction_audit.csv", index=False)
    summary_df.to_csv(RESULTS_DIR / "adaptive_v4_summary.csv", index=False)
    gpu_monitor.save_csv(RESULTS_DIR / "adaptive_v4_gpu_monitor.csv")

    config = {
        "experiment": "Adaptive CUDA execution selection — Version 4",
        "gpu": gpu_name,
        "gpu_vram_gb": round(gpu_props.total_memory / 1024**3, 2),
        "pytorch": pytorch_ver,
        "cuda_runtime": cuda_ver,
        "model": model_name,
        "batch_sizes": BATCH_SIZES,
        "expected_repetitions": REPETITION_COUNTS,
        "warmup_iterations": WARMUP_ITERATIONS,
        "post_capture_warmup_replays": POST_CAPTURE_WARMUP_REPLAYS,
        "calibration_trials": CALIBRATION_TRIALS,
        "benchmark_trials": BENCHMARK_TRIALS,
        "setup_trials": SETUP_TRIALS,
        "clone_outputs": CLONE_OUTPUTS,
        "min_improvement_pct": MIN_IMPROVEMENT_PCT,
        "noise_sigma_factor": NOISE_SIGMA_FACTOR,
        "seed": SEED,
    }
    with open(RESULTS_DIR / "adaptive_v4_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    logger.info("Saved Version 4 outputs to %s", RESULTS_DIR)


if __name__ == "__main__":
    main()
