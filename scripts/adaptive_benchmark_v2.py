"""Adaptive CUDA execution benchmark, Version 2.

Compares eager CUDA inference with CUDA Graph replay across batch sizes and
expected repetition counts. Reports host wall-clock and CUDA-event timings,
retains trial-level measurements, and includes graph preparation cost in the
end-to-end selection decision.

Run from the project root:
    python scripts/adaptive_benchmark_v2.py

Inputs are fixed GPU-resident tensors. Host-to-device transfer and dynamic
input updates are intentionally excluded in this experiment.
"""
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Keep these identical to Version 1 for a fair comparison.
BATCH_SIZES = [1, 16, 64, 256, 1024]
REPETITION_COUNTS = [1, 10, 100, 1000]
WARMUP_ITERATIONS = 50
TIMED_TRIALS = 15
SETUP_TRIALS = 15
SEED = 42

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable. Check the CUDA-enabled PyTorch installation.")

DEVICE = torch.device("cuda")
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


class InferenceMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.network(x)


def synchronize():
    torch.cuda.synchronize()


def measure_wall_and_cuda_ms(fn):
    """Return host wall time and CUDA event interval for one invocation."""
    synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    wall_start = time.perf_counter()
    fn()
    end_event.record()
    end_event.synchronize()
    wall_ms = (time.perf_counter() - wall_start) * 1000.0
    cuda_ms = start_event.elapsed_time(end_event)
    return wall_ms, float(cuda_ms)


def prepare_graph(model, static_input):
    """Build/capture a graph, execute it once, and synchronize before return."""
    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode():
        with torch.cuda.graph(graph):
            output = model(static_input)
    graph.replay()
    synchronize()
    return graph, output


def summarize(values):
    values = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "p95": float(np.percentile(values, 95)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def main():
    model = InferenceMLP().to(DEVICE).eval()
    gpu_name = torch.cuda.get_device_name(0)
    print("=" * 84)
    print("ADAPTIVE CUDA EXECUTION SELECTION — VERSION 2")
    print(f"GPU: {gpu_name}")
    print(f"PyTorch: {torch.__version__} | CUDA runtime: {torch.version.cuda}")
    print(f"Trials: {TIMED_TRIALS} timing, {SETUP_TRIALS} graph preparation")
    print("=" * 84)

    trial_rows, setup_rows, selection_rows, break_even_rows = [], [], [], []

    for batch in BATCH_SIZES:
        print(f"\nBatch size: {batch}")
        x = torch.randn(batch, 512, device=DEVICE)

        with torch.inference_mode():
            for _ in range(WARMUP_ITERATIONS):
                model(x)
        synchronize()

        # Measure complete host-observed graph preparation cost. This includes
        # graph object creation, capture, one replay, and synchronization.
        graph = graph_output = None
        for setup_trial in range(1, SETUP_TRIALS + 1):
            gc.collect()
            synchronize()
            started = time.perf_counter()
            candidate_graph, candidate_output = prepare_graph(model, x)
            setup_ms = (time.perf_counter() - started) * 1000.0
            setup_rows.append({
                "batch_size": batch,
                "setup_trial": setup_trial,
                "graph_preparation_wall_ms": setup_ms,
            })
            if setup_trial == SETUP_TRIALS:
                graph, graph_output = candidate_graph, candidate_output
            else:
                del candidate_graph, candidate_output

        with torch.inference_mode():
            normal_output = model(x)
        synchronize()
        torch.testing.assert_close(normal_output, graph_output, rtol=1e-4, atol=1e-5)
        print("Output validation: PASSED")

        def run_normal(n):
            with torch.inference_mode():
                for _ in range(n):
                    model(x)

        def run_graph(n):
            with torch.inference_mode():
                for _ in range(n):
                    graph.replay()

        setup_values = [r["graph_preparation_wall_ms"] for r in setup_rows
                        if r["batch_size"] == batch]
        setup_stats = summarize(setup_values)
        setup_median = setup_stats["median"]

        for n in REPETITION_COUNTS:
            normal_wall, graph_wall, normal_cuda, graph_cuda = [], [], [], []
            for trial in range(1, TIMED_TRIALS + 1):
                jobs = [("normal", lambda: run_normal(n)),
                        ("graph", lambda: run_graph(n))]
                if trial % 2 == 0:
                    jobs.reverse()
                measured = {}
                for method, fn in jobs:
                    measured[method] = measure_wall_and_cuda_ms(fn)
                nw, nc = measured["normal"]
                gw, gcuda = measured["graph"]
                normal_wall.append(nw)
                graph_wall.append(gw)
                normal_cuda.append(nc)
                graph_cuda.append(gcuda)
                trial_rows.append({
                    "batch_size": batch,
                    "expected_repetitions": n,
                    "trial": trial,
                    "execution_order": "graph_first" if trial % 2 == 0 else "normal_first",
                    "normal_wall_ms": nw,
                    "graph_replay_wall_ms": gw,
                    "normal_cuda_event_ms": nc,
                    "graph_replay_cuda_event_ms": gcuda,
                })

            nw_stats = summarize(normal_wall)
            gw_stats = summarize(graph_wall)
            nc_stats = summarize(normal_cuda)
            gc_stats = summarize(graph_cuda)
            graph_e2e = setup_median + gw_stats["median"]
            selected = "CUDA Graph" if graph_e2e < nw_stats["median"] else "Normal CUDA"
            speedup = nw_stats["median"] / graph_e2e if graph_e2e > 0 else float("nan")

            selection_rows.append({
                "batch_size": batch,
                "expected_repetitions": n,
                "normal_wall_median_ms": nw_stats["median"],
                "normal_wall_std_ms": nw_stats["std"],
                "normal_wall_p95_ms": nw_stats["p95"],
                "graph_replay_wall_median_ms": gw_stats["median"],
                "graph_replay_wall_std_ms": gw_stats["std"],
                "graph_replay_wall_p95_ms": gw_stats["p95"],
                "graph_preparation_median_ms": setup_median,
                "graph_end_to_end_median_ms": graph_e2e,
                "normal_cuda_event_median_ms": nc_stats["median"],
                "graph_cuda_event_median_ms": gc_stats["median"],
                "selected_method": selected,
                "graph_end_to_end_speedup": speedup,
                "time_saved_ms": nw_stats["median"] - graph_e2e,
            })
            print(f"  N={n:4d} | normal={nw_stats['median']:9.3f} ms | "
                  f"graph setup+replay={graph_e2e:9.3f} ms | {selected}")

        # Estimate a model-based break-even count from robust per-call slopes.
        # This is an estimate; empirical selection above uses measured N values.
        # Fit total wall time against N using all measured repetition counts.
        subset = [r for r in selection_rows if r["batch_size"] == batch]
        ns = np.asarray([r["expected_repetitions"] for r in subset], dtype=float)
        normal_totals = np.asarray([r["normal_wall_median_ms"] for r in subset])
        graph_totals = np.asarray([r["graph_replay_wall_median_ms"] for r in subset])
        normal_slope, normal_intercept = np.polyfit(ns, normal_totals, 1)
        graph_slope, _ = np.polyfit(ns, graph_totals, 1)
        if normal_slope > graph_slope:
            estimated_n = (setup_median + normal_intercept) / (normal_slope - graph_slope)
            estimated_n = max(0.0, float(estimated_n))
            note = "Estimated from linear fit to measured wall-clock totals"
        else:
            estimated_n = None
            note = "No graph break-even predicted by fitted slopes"
        break_even_rows.append({
            "batch_size": batch,
            "normal_fitted_ms_per_repetition": float(normal_slope),
            "graph_fitted_ms_per_repetition": float(graph_slope),
            "graph_preparation_median_ms": setup_median,
            "estimated_break_even_repetitions": estimated_n,
            "interpretation": note,
        })

        del graph, graph_output, normal_output, x
        synchronize()
        gc.collect()

    selection_df = pd.DataFrame(selection_rows)
    setup_df = pd.DataFrame(setup_rows)
    trials_df = pd.DataFrame(trial_rows)
    break_even_df = pd.DataFrame(break_even_rows)

    outputs = {
        "adaptive_selection_results_v2.csv": selection_df,
        "graph_preparation_measurements_v2.csv": setup_df,
        "adaptive_trial_results_v2.csv": trials_df,
        "break_even_analysis_v2.csv": break_even_df,
    }
    for filename, frame in outputs.items():
        frame.to_csv(RESULTS_DIR / filename, index=False)

    config = {
        "experiment": "Adaptive CUDA execution selection — Version 2",
        "gpu": gpu_name,
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "model": "MLP: 512 -> 512 -> 512 -> 512 -> 10",
        "batch_sizes": BATCH_SIZES,
        "expected_repetitions": REPETITION_COUNTS,
        "warmup_iterations": WARMUP_ITERATIONS,
        "timing_trials": TIMED_TRIALS,
        "graph_preparation_trials": SETUP_TRIALS,
        "statistics": ["median", "mean", "sample standard deviation", "P95", "min", "max"],
        "timing_methods": {
            "wall_clock": "Host-observed end-to-end duration with CUDA synchronization",
            "cuda_events": "GPU event interval; excludes full Python dispatch overhead",
            "graph_preparation": "Host-observed graph object creation, capture, one replay, and synchronization",
        },
        "selection_rule": "Compare median normal wall time with median graph replay wall time plus median graph preparation time",
        "input_transfer_included": False,
        "dynamic_input_update_included": False,
        "seed": SEED,
    }
    with open(RESULTS_DIR / "adaptive_experiment_config_v2.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    print("\nSaved Version 2 outputs in:", RESULTS_DIR)
    for filename in [*outputs.keys(), "adaptive_experiment_config_v2.json"]:
        print(" -", filename)
    print("\nSelection summary:")
    print(selection_df[["batch_size", "expected_repetitions",
                        "normal_wall_median_ms", "graph_end_to_end_median_ms",
                        "selected_method"]].to_string(index=False))
    print("\nEstimated break-even repetitions:")
    print(break_even_df[["batch_size", "estimated_break_even_repetitions",
                         "interpretation"]].to_string(index=False))


if __name__ == "__main__":
    main()
