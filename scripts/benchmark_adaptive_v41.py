"""Adaptive CUDA Execution Benchmark — Version 4.1 (Shared Calibration & B=256 N=1000 Study).

Preserves all V1-V4 files and results; writes outputs to results/version_4_1/.

Run from project root:
    python scripts/benchmark_adaptive_v41.py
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
from scripts.adaptive_executor_v41 import AdaptiveCUDAExecutorV41, compute_break_even_v41
from scripts.gpu_monitor_v41 import GPUMonitorV41, query_nvidia_smi_v41

RESULTS_DIR = BASE_DIR / "results" / "version_4_1"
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
B256_STUDY_SESSIONS = 5
B256_STUDY_TRIALS = 10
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
    logger = logging.getLogger("benchmark_adaptive_v41")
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


def run_b256_n1000_investigation(
    model: InferenceMLP,
    device: torch.device,
    gpu_monitor: GPUMonitorV41,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Task 3: Repeat B=256, N=1000 across multiple independent calibration+benchmark sessions."""
    logger.info("=" * 84)
    logger.info("TASK 3: B=256, N=1000 REPEATED VARIABILITY INVESTIGATION (%d sessions)", B256_STUDY_SESSIONS)
    logger.info("=" * 84)

    rows: list[dict] = []
    x_pool = [torch.randn(256, 512, device=device) for _ in range(INPUT_POOL_SIZE)]

    for session in range(1, B256_STUDY_SESSIONS + 1):
        exec_sess = AdaptiveCUDAExecutorV41(
            min_improvement_pct=MIN_IMPROVEMENT_PCT,
            noise_sigma_factor=NOISE_SIGMA_FACTOR,
            warmup_iterations=WARMUP_ITERATIONS,
            post_capture_warmup_replays=POST_CAPTURE_WARMUP_REPLAYS,
            calibration_trials=CALIBRATION_TRIALS,
            setup_trials=SETUP_TRIALS,
            clone_outputs=CLONE_OUTPUTS,
        )
        gpu_monitor.set_phase(f"b256_n1000_cal_s{session}")
        cal = exec_sess.calibrate_shared(model, x_pool[0], expected_repetitions=1000, force_recalibrate=True)
        smi_cal = query_nvidia_smi_v41(phase=f"b256_s{session}_post_cal")

        def run_normal() -> None:
            with torch.inference_mode():
                for idx in range(1000):
                    out = model(x_pool[idx % INPUT_POOL_SIZE])
                    _ = out.clone()

        def run_graph() -> None:
            with torch.inference_mode():
                for idx in range(1000):
                    cal._static_input.copy_(x_pool[idx % INPUT_POOL_SIZE])
                    cal._graph.replay()
                    _ = cal._static_output.clone()

        for trial in range(1, B256_STUDY_TRIALS + 1):
            order = ("normal", "graph") if trial % 2 == 1 else ("graph", "normal")
            measured = {}
            for strat in order:
                gpu_monitor.set_phase(f"b256_s{session}_{strat}")
                measured[strat] = exec_sess._measure_wall_and_cuda(
                    run_normal if strat == "normal" else run_graph, device
                )[0]
            smi_trial = query_nvidia_smi_v41(phase=f"b256_s{session}_t{trial}")
            nw = measured["normal"]
            gw_cached = measured["graph"]
            gw_first_use = cal.graph_setup_wall_ms + gw_cached
            rows.append({
                "session": session,
                "trial": trial,
                "execution_order": "->".join(order),
                "cal_first_use_pred_speedup": cal.first_use_speedup,
                "cal_cached_pred_speedup": cal.cached_speedup,
                "cal_first_use_selected": cal.first_use_selected_method,
                "cal_cached_selected": cal.cached_selected_method,
                "cal_setup_ms": cal.graph_setup_wall_ms,
                "cal_normal_ms": cal.first_use_normal_total_ms,
                "cal_graph_cached_ms": cal.cached_graph_total_ms,
                "trial_normal_ms": nw,
                "trial_graph_cached_ms": gw_cached,
                "trial_graph_first_use_ms": gw_first_use,
                "trial_first_use_speedup": nw / gw_first_use,
                "trial_cached_speedup": nw / gw_cached,
                "sm_clock_mhz": smi_trial.sm_clock_mhz if smi_trial else (smi_cal.sm_clock_mhz if smi_cal else None),
                "mem_clock_mhz": smi_trial.mem_clock_mhz if smi_trial else None,
                "power_draw_w": smi_trial.power_draw_w if smi_trial else None,
                "temperature_c": smi_trial.temperature_c if smi_trial else None,
                "pstate": smi_trial.pstate if smi_trial else None,
            })
        logger.info(
            "  Session %d | Cal Pred: FirstUse=%.2fx (%s), Cached=%.2fx (%s) | Trial Med: Normal=%.1f ms, GraphCached=%.1f ms",
            session,
            cal.first_use_speedup,
            cal.first_use_selected_method,
            cal.cached_speedup,
            cal.cached_selected_method,
            float(np.median([r["trial_normal_ms"] for r in rows if r["session"] == session])),
            float(np.median([r["trial_graph_cached_ms"] for r in rows if r["session"] == session])),
        )
        exec_sess.clear_cache()

    return pd.DataFrame(rows)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda")

    logger = setup_logger(RESULTS_DIR / "adaptive_v41_benchmark.log")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_props = torch.cuda.get_device_properties(0)
    pytorch_ver = str(torch.__version__)
    cuda_ver = str(torch.version.cuda)

    logger.info("=" * 84)
    logger.info("ADAPTIVE CUDA EXECUTION SELECTION — VERSION 4.1 (SHARED CALIBRATION)")
    logger.info("GPU: %s (%.2f GB VRAM) | PyTorch: %s | CUDA: %s", gpu_name, gpu_props.total_memory / 1024**3, pytorch_ver, cuda_ver)
    logger.info("=" * 84)

    model = InferenceMLP().to(device).eval()
    model_name = model.config_signature()
    executor = AdaptiveCUDAExecutorV41(
        min_improvement_pct=MIN_IMPROVEMENT_PCT,
        noise_sigma_factor=NOISE_SIGMA_FACTOR,
        warmup_iterations=WARMUP_ITERATIONS,
        post_capture_warmup_replays=POST_CAPTURE_WARMUP_REPLAYS,
        calibration_trials=CALIBRATION_TRIALS,
        setup_trials=SETUP_TRIALS,
        clone_outputs=CLONE_OUTPUTS,
    )

    gpu_monitor = GPUMonitorV41(interval_s=0.5)
    gpu_monitor.start(initial_phase="startup")

    trial_rows: list[dict] = []
    result_rows: list[dict] = []

    try:
        for batch in BATCH_SIZES:
            logger.info("--- Batch size: %d ---", batch)
            x_pool = [torch.randn(batch, 512, device=device) for _ in range(INPUT_POOL_SIZE)]

            with torch.inference_mode():
                for i in range(WARMUP_ITERATIONS):
                    model(x_pool[i % INPUT_POOL_SIZE])
            torch.cuda.synchronize()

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

            with torch.inference_mode():
                for _ in range(POST_CAPTURE_WARMUP_REPLAYS):
                    static_input.copy_(x_pool[1])
                    graph.replay()
            torch.cuda.synchronize()

            with torch.inference_mode():
                normal_ref = model(x_pool[1]).clone()
            static_input.copy_(x_pool[1])
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(normal_ref, static_output.clone(), rtol=1e-4, atol=1e-5)

            bench_setup_med = float(np.median(setup_times))

            for n in REPETITION_COUNTS:
                # ONE shared calibration pass per (batch, n)
                gpu_monitor.set_phase(f"shared_cal_b{batch}_n{n}")
                cal = executor.calibrate_shared(model, x_pool[0], expected_repetitions=n)

                def run_normal(reps: int = n) -> None:
                    with torch.inference_mode():
                        for idx in range(reps):
                            out = model(x_pool[idx % INPUT_POOL_SIZE])
                            _ = out.clone()

                def run_graph_cached(reps: int = n) -> None:
                    with torch.inference_mode():
                        for idx in range(reps):
                            static_input.copy_(x_pool[idx % INPUT_POOL_SIZE])
                            graph.replay()
                            _ = static_output.clone()

                def run_update_only(reps: int = n) -> None:
                    with torch.inference_mode():
                        for idx in range(reps):
                            static_input.copy_(x_pool[idx % INPUT_POOL_SIZE])

                def run_copy_only(reps: int = n) -> None:
                    with torch.inference_mode():
                        for _ in range(reps):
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
                        "graph_first_use_wall_ms": bench_setup_med + gw_cached,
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

                for scenario_name, pred_n, pred_g, pred_sp, sel_m, conf, reason, act_g in [
                    (
                        "first_use",
                        cal.first_use_normal_total_ms,
                        cal.first_use_graph_total_ms,
                        cal.first_use_speedup,
                        cal.first_use_selected_method,
                        cal.first_use_confidence,
                        cal.first_use_reason,
                        bench_setup_med + gc_stats["median"],
                    ),
                    (
                        "cached",
                        cal.cached_normal_total_ms,
                        cal.cached_graph_total_ms,
                        cal.cached_speedup,
                        cal.cached_selected_method,
                        cal.cached_confidence,
                        cal.cached_reason,
                        gc_stats["median"],
                    ),
                ]:
                    act_n = nw_stats["median"]
                    act_sp = act_n / act_g if act_g > 0 else float("nan")
                    act_faster = "CUDA Graph" if act_g < act_n else "Normal CUDA"
                    correct = bool(sel_m == act_faster)
                    miss_type = "correct" if correct else ("conservative_miss" if sel_m == "Normal CUDA" else "harmful_miss")
                    be_n, _ = compute_break_even_v41(bench_setup_med, act_n / n, rw_med / n, uw_med / n, cw_med / n)

                    result_rows.append({
                        "gpu_name": gpu_name,
                        "pytorch_version": pytorch_ver,
                        "cuda_version": cuda_ver,
                        "model_name": model_name,
                        "batch_size": batch,
                        "expected_repetitions": n,
                        "execution_scenario": scenario_name,
                        "calibration_calls_total": executor.calibration_call_count,
                        "calibration_trial_count": CALIBRATION_TRIALS,
                        "benchmark_trial_count": BENCHMARK_TRIALS,
                        "normal_predicted_latency_ms": pred_n,
                        "graph_predicted_latency_ms": pred_g,
                        "normal_actual_latency_ms": act_n,
                        "graph_actual_latency_ms": act_g,
                        "adaptive_actual_latency_ms": act_g if sel_m == "CUDA Graph" else act_n,
                        "normal_actual_std_ms": nw_stats["std"],
                        "graph_actual_std_ms": gc_stats["std"],
                        "graph_setup_latency_ms": bench_setup_med,
                        "graph_replay_latency_ms": rw_med,
                        "dynamic_input_update_latency_ms": uw_med,
                        "output_handling_latency_ms": cw_med,
                        "predicted_speedup": pred_sp,
                        "actual_speedup": act_sp,
                        "selected_execution_method": sel_m,
                        "actual_faster_execution_method": act_faster,
                        "prediction_correctness": correct,
                        "miss_type": miss_type,
                        "prediction_confidence": conf,
                        "selection_reason": reason,
                        "break_even_repetition_count": be_n,
                        "min_improvement_threshold_pct": MIN_IMPROVEMENT_PCT,
                        "noise_sigma_factor": NOISE_SIGMA_FACTOR,
                        "speedup_error_pct": ((pred_sp - act_sp) / act_sp * 100.0) if act_sp > 0 else 0.0,
                    })

                logger.info(
                    "  N=%4d | SharedCal(calls=%d) | FirstUse: sel=%-11s act=%-11s (pred=%.2fx act=%.2fx) | Cached: sel=%-11s act=%.2fx",
                    n,
                    executor.calibration_call_count,
                    cal.first_use_selected_method,
                    "CUDA Graph" if (bench_setup_med + gc_stats["median"]) < nw_stats["median"] else "Normal CUDA",
                    cal.first_use_speedup,
                    nw_stats["median"] / (bench_setup_med + gc_stats["median"]),
                    cal.cached_selected_method,
                    nw_stats["median"] / gc_stats["median"],
                )

            del graph, static_input, static_output, x_pool
            torch.cuda.synchronize()

        b256_df = run_b256_n1000_investigation(model, device, gpu_monitor, logger)
    finally:
        gpu_monitor.stop()

    results_df = pd.DataFrame(result_rows)
    trials_df = pd.DataFrame(trial_rows)
    summary_rows = []
    for sc in ("first_use", "cached"):
        sub = results_df[results_df["execution_scenario"] == sc]
        abs_err = sub["speedup_error_pct"].abs()
        summary_rows.append({
            "execution_scenario": sc,
            "total_configs": int(len(sub)),
            "correct_decisions": int(sub["prediction_correctness"].sum()),
            "accuracy_pct": float(sub["prediction_correctness"].mean() * 100.0),
            "conservative_misses": int((sub["miss_type"] == "conservative_miss").sum()),
            "harmful_misses": int((sub["miss_type"] == "harmful_miss").sum()),
            "mean_abs_speedup_error_pct": float(abs_err.mean()),
            "median_abs_speedup_error_pct": float(abs_err.median()),
            "best_actual_speedup": float(sub["actual_speedup"].max()),
        })
    summary_df = pd.DataFrame(summary_rows)

    results_df.to_csv(RESULTS_DIR / "adaptive_v41_results.csv", index=False)
    trials_df.to_csv(RESULTS_DIR / "adaptive_v41_trials.csv", index=False)
    summary_df.to_csv(RESULTS_DIR / "adaptive_v41_summary.csv", index=False)
    b256_df.to_csv(RESULTS_DIR / "adaptive_v41_b256_n1000_investigation.csv", index=False)
    gpu_monitor.save_csv(RESULTS_DIR / "adaptive_v41_gpu_monitor.csv")

    config = {
        "experiment": "Adaptive CUDA execution selection — Version 4.1 (Shared Calibration)",
        "gpu": gpu_name,
        "pytorch": pytorch_ver,
        "cuda_runtime": cuda_ver,
        "shared_calibration_calls": executor.calibration_call_count,
        "batch_sizes": BATCH_SIZES,
        "expected_repetitions": REPETITION_COUNTS,
        "b256_study_sessions": B256_STUDY_SESSIONS,
        "b256_study_trials_per_session": B256_STUDY_TRIALS,
        "seed": SEED,
    }
    with open(RESULTS_DIR / "adaptive_v41_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    logger.info("Saved Version 4.1 outputs to %s", RESULTS_DIR)


if __name__ == "__main__":
    main()
