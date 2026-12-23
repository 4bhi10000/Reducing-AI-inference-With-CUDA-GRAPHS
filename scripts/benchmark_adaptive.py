"""Adaptive CUDA Execution Benchmark — Version 3.

Compares three execution strategies across batch sizes and expected repetition
counts with dynamic input updates via persistent static input buffers:
  1. Always Normal CUDA (eager execution)
  2. Always CUDA Graph (capture + static buffer input copy + replay)
  3. Adaptive CUDA Selection (AdaptiveCUDAExecutor cost-model decision)

Preserves Version 1 and Version 2 results; writes outputs to results/version_3/.

Run from project root:
    python scripts/benchmark_adaptive.py
"""

from __future__ import annotations

import gc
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
from scripts.adaptive_executor import AdaptiveCUDAExecutor, compute_break_even
from scripts.gpu_monitor import GPUMonitor

RESULTS_DIR = BASE_DIR / "results" / "version_3"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZES = [1, 16, 64, 256, 1024]
REPETITION_COUNTS = [1, 10, 100, 1000]
WARMUP_ITERATIONS = 50
TIMED_TRIALS = 15
SETUP_TRIALS = 15
INPUT_POOL_SIZE = 8
MIN_IMPROVEMENT_PCT = 5.0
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


def measure_wall_and_cuda_ms(fn) -> tuple[float, float]:
    torch.cuda.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    t0 = time.perf_counter()
    fn()
    end_event.record()
    end_event.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    cuda_ms = float(start_event.elapsed_time(end_event))
    return wall_ms, cuda_ms


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("benchmark_adaptive_v3")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(formatter)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the CUDA-enabled PyTorch installation.")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda")

    logger = setup_logger(RESULTS_DIR / "adaptive_v3_benchmark.log")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_props = torch.cuda.get_device_properties(0)

    logger.info("=" * 84)
    logger.info("ADAPTIVE CUDA EXECUTION SELECTION — VERSION 3 (DYNAMIC INPUTS)")
    logger.info("GPU: %s (%.2f GB VRAM)", gpu_name, gpu_props.total_memory / 1024**3)
    logger.info("PyTorch: %s | CUDA runtime: %s", torch.__version__, torch.version.cuda)
    logger.info("Batch sizes: %s | Repetitions: %s", BATCH_SIZES, REPETITION_COUNTS)
    logger.info(
        "Trials: %d timing, %d setup | Min improvement threshold: %.1f%%",
        TIMED_TRIALS,
        SETUP_TRIALS,
        MIN_IMPROVEMENT_PCT,
    )
    logger.info("=" * 84)

    model = InferenceMLP().to(device).eval()
    executor = AdaptiveCUDAExecutor(
        min_improvement_pct=MIN_IMPROVEMENT_PCT,
        noise_sigma_factor=1.0,
        warmup_iterations=WARMUP_ITERATIONS,
        calibration_trials=10,
        setup_trials=SETUP_TRIALS,
    )

    gpu_monitor = GPUMonitor(interval_s=0.5)
    gpu_monitor.start(initial_phase="startup")

    trial_rows: list[dict] = []
    setup_rows: list[dict] = []
    result_rows: list[dict] = []
    break_even_rows: list[dict] = []

    try:
        for batch in BATCH_SIZES:
            logger.info("--- Batch size: %d ---", batch)
            x_pool = [torch.randn(batch, 512, device=device) for _ in range(INPUT_POOL_SIZE)]

            # Warmup
            with torch.inference_mode():
                for i in range(WARMUP_ITERATIONS):
                    model(x_pool[i % INPUT_POOL_SIZE])
            torch.cuda.synchronize()

            # Measure graph preparation cost independently (SETUP_TRIALS)
            gpu_monitor.set_phase(f"graph_setup_b{batch}")
            graph = static_input = static_output = None
            for setup_trial in range(1, SETUP_TRIALS + 1):
                gc.collect()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                cand_in = torch.empty_like(x_pool[0])
                cand_in.copy_(x_pool[0])
                cand_graph = torch.cuda.CUDAGraph()
                with torch.inference_mode():
                    with torch.cuda.graph(cand_graph):
                        cand_out = model(cand_in)
                cand_graph.replay()
                torch.cuda.synchronize()
                prep_ms = (time.perf_counter() - t0) * 1000.0
                setup_rows.append({
                    "batch_size": batch,
                    "setup_trial": setup_trial,
                    "graph_preparation_wall_ms": prep_ms,
                })
                if setup_trial == SETUP_TRIALS:
                    graph, static_input, static_output = cand_graph, cand_in, cand_out
                else:
                    del cand_graph, cand_in, cand_out

            setup_values = [
                r["graph_preparation_wall_ms"] for r in setup_rows if r["batch_size"] == batch
            ]
            setup_stats = summarize(setup_values)
            setup_median_ms = setup_stats["median"]

            # Validate output equivalence across all 3 paths using a fresh input
            test_in = x_pool[1]
            with torch.inference_mode():
                normal_ref = model(test_in)
            static_input.copy_(test_in)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(normal_ref, static_output, rtol=1e-4, atol=1e-5)

            for n in REPETITION_COUNTS:
                # Calibrate AdaptiveCUDAExecutor once per (batch, n) workload profile
                gpu_monitor.set_phase(f"calibrate_b{batch}_n{n}")
                cal_t0 = time.perf_counter()
                cal = executor.calibrate(model, x_pool[0], expected_repetitions=n)
                calibration_wall_ms = (time.perf_counter() - cal_t0) * 1000.0

                # Validate adaptive execution equivalence
                adaptive_out, _ = executor.execute_single(model, test_in, expected_repetitions=n)
                torch.testing.assert_close(normal_ref, adaptive_out, rtol=1e-4, atol=1e-5)

                def run_always_normal(reps: int = n) -> None:
                    with torch.inference_mode():
                        for idx in range(reps):
                            model(x_pool[idx % INPUT_POOL_SIZE])

                def run_always_graph(reps: int = n) -> None:
                    with torch.inference_mode():
                        for idx in range(reps):
                            static_input.copy_(x_pool[idx % INPUT_POOL_SIZE])
                            graph.replay()

                def run_input_update_only(reps: int = n) -> None:
                    with torch.inference_mode():
                        for idx in range(reps):
                            static_input.copy_(x_pool[idx % INPUT_POOL_SIZE])

                def run_adaptive(reps: int = n) -> None:
                    if cal.selected_method == "CUDA Graph" and cal._graph is not None:
                        with torch.inference_mode():
                            for idx in range(reps):
                                cal._static_input.copy_(x_pool[idx % INPUT_POOL_SIZE])
                                cal._graph.replay()
                    else:
                        with torch.inference_mode():
                            for idx in range(reps):
                                model(x_pool[idx % INPUT_POOL_SIZE])

                normal_walls, normal_cudas = [], []
                graph_walls, graph_cudas = [], []
                adaptive_walls, adaptive_cudas = [], []
                update_walls, update_cudas = [], []

                strategy_names = ["always_normal", "always_graph", "adaptive"]
                strategy_fns = {
                    "always_normal": run_always_normal,
                    "always_graph": run_always_graph,
                    "adaptive": run_adaptive,
                }

                for trial in range(1, TIMED_TRIALS + 1):
                    # Rotate execution order across trials to minimize ordering bias
                    shift = (trial - 1) % 3
                    order = strategy_names[shift:] + strategy_names[:shift]
                    measured: dict[str, tuple[float, float]] = {}

                    for strat in order:
                        gpu_monitor.set_phase(strat)
                        measured[strat] = measure_wall_and_cuda_ms(strategy_fns[strat])

                    uw, uc = measure_wall_and_cuda_ms(run_input_update_only)

                    nw, nc = measured["always_normal"]
                    gw, gc_ms = measured["always_graph"]
                    aw, ac = measured["adaptive"]

                    normal_walls.append(nw)
                    normal_cudas.append(nc)
                    graph_walls.append(gw)
                    graph_cudas.append(gc_ms)
                    adaptive_walls.append(aw)
                    adaptive_cudas.append(ac)
                    update_walls.append(uw)
                    update_cudas.append(uc)

                    adaptive_setup_ms = (
                        setup_median_ms if cal.selected_method == "CUDA Graph" else 0.0
                    )

                    trial_rows.append({
                        "batch_size": batch,
                        "expected_repetitions": n,
                        "trial": trial,
                        "execution_order": "->".join(order),
                        "selected_method": cal.selected_method,
                        "normal_wall_ms": nw,
                        "graph_replay_with_update_wall_ms": gw,
                        "graph_e2e_wall_ms": setup_median_ms + gw,
                        "adaptive_exec_wall_ms": aw,
                        "adaptive_e2e_wall_ms": adaptive_setup_ms + aw,
                        "input_update_wall_ms": uw,
                        "normal_cuda_event_ms": nc,
                        "graph_cuda_event_ms": gc_ms,
                        "adaptive_cuda_event_ms": ac,
                        "input_update_cuda_event_ms": uc,
                    })

                nw_stats = summarize(normal_walls)
                gw_stats = summarize(graph_walls)
                aw_stats = summarize(adaptive_walls)
                uw_stats = summarize(update_walls)
                nc_stats = summarize(normal_cudas)
                gc_stats = summarize(graph_cudas)
                ac_stats = summarize(adaptive_cudas)

                graph_e2e_med = setup_median_ms + gw_stats["median"]
                adaptive_setup_ms = (
                    setup_median_ms if cal.selected_method == "CUDA Graph" else 0.0
                )
                adaptive_e2e_med = adaptive_setup_ms + aw_stats["median"]

                graph_speedup = (
                    nw_stats["median"] / graph_e2e_med if graph_e2e_med > 0 else float("nan")
                )
                adaptive_speedup = (
                    nw_stats["median"] / adaptive_e2e_med if adaptive_e2e_med > 0 else float("nan")
                )
                adaptive_latency_reduction_pct = (
                    (nw_stats["median"] - adaptive_e2e_med) / nw_stats["median"] * 100.0
                    if nw_stats["median"] > 0
                    else 0.0
                )

                l_normal = nw_stats["median"] / n
                l_update = uw_stats["median"] / n
                l_graph_only = max(0.0, (gw_stats["median"] - uw_stats["median"]) / n)
                be_n = compute_break_even(setup_median_ms, l_normal, l_graph_only, l_update)

                result_rows.append({
                    "batch_size": batch,
                    "expected_repetitions": n,
                    "selected_method": cal.selected_method,
                    "selection_reason": cal.selection_reason,
                    "output_validated": True,
                    "calibration_wall_ms": calibration_wall_ms,
                    "graph_preparation_median_ms": setup_median_ms,
                    "graph_preparation_std_ms": setup_stats["std"],
                    "input_update_total_median_ms": uw_stats["median"],
                    "input_update_per_inf_ms": l_update,
                    # Always Normal CUDA stats
                    "normal_wall_median_ms": nw_stats["median"],
                    "normal_wall_mean_ms": nw_stats["mean"],
                    "normal_wall_std_ms": nw_stats["std"],
                    "normal_wall_p95_ms": nw_stats["p95"],
                    "normal_wall_min_ms": nw_stats["min"],
                    "normal_wall_max_ms": nw_stats["max"],
                    "normal_cuda_event_median_ms": nc_stats["median"],
                    # Always CUDA Graph stats
                    "graph_replay_wall_median_ms": gw_stats["median"],
                    "graph_replay_wall_mean_ms": gw_stats["mean"],
                    "graph_replay_wall_std_ms": gw_stats["std"],
                    "graph_replay_wall_p95_ms": gw_stats["p95"],
                    "graph_replay_wall_min_ms": gw_stats["min"],
                    "graph_replay_wall_max_ms": gw_stats["max"],
                    "graph_e2e_median_ms": graph_e2e_med,
                    "graph_cuda_event_median_ms": gc_stats["median"],
                    "graph_e2e_speedup": graph_speedup,
                    # Adaptive CUDA stats
                    "adaptive_exec_wall_median_ms": aw_stats["median"],
                    "adaptive_exec_wall_mean_ms": aw_stats["mean"],
                    "adaptive_exec_wall_std_ms": aw_stats["std"],
                    "adaptive_exec_wall_p95_ms": aw_stats["p95"],
                    "adaptive_exec_wall_min_ms": aw_stats["min"],
                    "adaptive_exec_wall_max_ms": aw_stats["max"],
                    "adaptive_e2e_median_ms": adaptive_e2e_med,
                    "adaptive_cuda_event_median_ms": ac_stats["median"],
                    "adaptive_speedup": adaptive_speedup,
                    "adaptive_latency_reduction_pct": adaptive_latency_reduction_pct,
                    "estimated_break_even_n": be_n,
                })

                logger.info(
                    "  N=%4d | Normal=%8.3f ms | Graph(e2e)=%8.3f ms | Adaptive=%8.3f ms (%s, %.2fx)",
                    n,
                    nw_stats["median"],
                    graph_e2e_med,
                    adaptive_e2e_med,
                    cal.selected_method,
                    adaptive_speedup,
                )

            # Break-even regression summary for this batch size
            subset = [r for r in result_rows if r["batch_size"] == batch]
            ns = np.asarray([r["expected_repetitions"] for r in subset], dtype=float)
            normal_totals = np.asarray([r["normal_wall_median_ms"] for r in subset], dtype=float)
            graph_totals = np.asarray([r["graph_replay_wall_median_ms"] for r in subset], dtype=float)
            update_totals = np.asarray([r["input_update_total_median_ms"] for r in subset], dtype=float)

            normal_slope, normal_intercept = np.polyfit(ns, normal_totals, 1)
            graph_slope, _ = np.polyfit(ns, graph_totals, 1)
            update_slope, _ = np.polyfit(ns, update_totals, 1)

            if normal_slope > graph_slope:
                est_n = max(0.0, float((setup_median_ms + normal_intercept) / (normal_slope - graph_slope)))
                note = "Estimated from linear fit to measured wall-clock totals (includes input update)"
            else:
                est_n = None
                note = "No graph break-even predicted by fitted slopes"

            break_even_rows.append({
                "batch_size": batch,
                "normal_fitted_ms_per_rep": float(normal_slope),
                "graph_with_update_fitted_ms_per_rep": float(graph_slope),
                "input_update_fitted_ms_per_rep": float(update_slope),
                "graph_preparation_median_ms": setup_median_ms,
                "estimated_break_even_repetitions": est_n,
                "interpretation": note,
            })

            del graph, static_input, static_output, x_pool
            torch.cuda.synchronize()
            gc.collect()
    finally:
        gpu_monitor.stop()

    results_df = pd.DataFrame(result_rows)
    trials_df = pd.DataFrame(trial_rows)
    setup_df = pd.DataFrame(setup_rows)
    break_even_df = pd.DataFrame(break_even_rows)

    results_df.to_csv(RESULTS_DIR / "adaptive_v3_results.csv", index=False)
    trials_df.to_csv(RESULTS_DIR / "adaptive_v3_trials.csv", index=False)
    setup_df.to_csv(RESULTS_DIR / "adaptive_v3_setup.csv", index=False)
    break_even_df.to_csv(RESULTS_DIR / "adaptive_v3_break_even.csv", index=False)
    gpu_monitor.save_csv(RESULTS_DIR / "adaptive_v3_gpu_monitor.csv")

    config = {
        "experiment": "Adaptive CUDA execution selection — Version 3 (Dynamic Inputs, 3 Strategies)",
        "gpu": gpu_name,
        "gpu_vram_gb": round(gpu_props.total_memory / 1024**3, 2),
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "model": model.config_signature(),
        "batch_sizes": BATCH_SIZES,
        "expected_repetitions": REPETITION_COUNTS,
        "warmup_iterations": WARMUP_ITERATIONS,
        "timing_trials": TIMED_TRIALS,
        "graph_preparation_trials": SETUP_TRIALS,
        "input_pool_size": INPUT_POOL_SIZE,
        "min_improvement_pct": MIN_IMPROVEMENT_PCT,
        "input_transfer_included": False,
        "dynamic_input_update_included": True,
        "strategies": ["Always Normal CUDA", "Always CUDA Graph", "Adaptive CUDA Selection"],
        "statistics": ["median", "mean", "sample standard deviation", "P95", "min", "max"],
        "seed": SEED,
    }
    with open(RESULTS_DIR / "adaptive_v3_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    logger.info("Saved Version 3 outputs to %s", RESULTS_DIR)


if __name__ == "__main__":
    main()
