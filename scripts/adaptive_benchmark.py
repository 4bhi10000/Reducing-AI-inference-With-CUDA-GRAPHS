"""
Workload-dependent CUDA execution selector.

Compares end-to-end cost for N executions:
  Normal CUDA: N eager model calls
  CUDA Graph: graph capture cost + N graph replays

Run from the project root:
    python scripts/adaptive_benchmark.py

This experiment uses fixed, GPU-resident inputs. It does not include host-to-device
input transfer in either path. Graph warm-up is performed before capture timing
and is treated as common model warm-up, not graph-specific capture overhead.
"""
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

BATCH_SIZES = [1, 16, 64, 256, 1024]
REPETITION_COUNTS = [1, 10, 100, 1000]
WARMUP_ITERATIONS = 50
TIMED_TRIALS = 7
CAPTURE_TRIALS = 5
SEED = 42

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable. Verify the PyTorch CUDA installation.")

DEVICE = torch.device("cuda")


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


def sync():
    torch.cuda.synchronize()


def timed_wall_ms(fn):
    sync()
    start = time.perf_counter()
    fn()
    sync()
    return (time.perf_counter() - start) * 1000.0


def build_graph(model, static_input):
    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode():
        with torch.cuda.graph(graph):
            output = model(static_input)
    graph.replay()
    sync()
    return graph, output


def main():
    model = InferenceMLP().to(DEVICE).eval()
    print("=" * 76)
    print("WORKLOAD-DEPENDENT CUDA EXECUTION SELECTION")
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA runtime:", torch.version.cuda)
    print("=" * 76)

    rows = []
    capture_rows = []

    for batch in BATCH_SIZES:
        print(f"\nBatch size: {batch}")
        x = torch.randn(batch, 512, device=DEVICE)

        # Common warm-up before measuring either path.
        with torch.inference_mode():
            for _ in range(WARMUP_ITERATIONS):
                model(x)
        sync()

        # Capture several fresh graphs to estimate setup cost robustly.
        graph = graph_output = None
        for capture_trial in range(1, CAPTURE_TRIALS + 1):
            g, out = None, None
            start = time.perf_counter()
            g, out = build_graph(model, x)
            capture_ms = (time.perf_counter() - start) * 1000.0
            capture_rows.append({
                "batch_size": batch,
                "capture_trial": capture_trial,
                "graph_setup_ms": capture_ms,
            })
            if capture_trial == CAPTURE_TRIALS:
                graph, graph_output = g, out
            else:
                del g, out

        with torch.inference_mode():
            normal_output = model(x)
        sync()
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

        # Collect paired trial measurements for each expected repetition count.
        for n in REPETITION_COUNTS:
            normal_times, replay_times = [], []
            for trial in range(1, TIMED_TRIALS + 1):
                # Alternate order to reduce systematic order bias.
                funcs = [("normal", lambda: run_normal(n)),
                         ("graph", lambda: run_graph(n))]
                if trial % 2 == 0:
                    funcs.reverse()
                measured = {}
                for label, fn in funcs:
                    measured[label] = timed_wall_ms(fn)
                normal_times.append(measured["normal"])
                replay_times.append(measured["graph"])

            normal_total = float(np.median(normal_times))
            graph_replay_total = float(np.median(replay_times))
            setup_values = [
                r["graph_setup_ms"] for r in capture_rows
                if r["batch_size"] == batch
            ]
            capture_cost = float(np.median(setup_values))
            graph_total = capture_cost + graph_replay_total
            selected = "CUDA Graph" if graph_total < normal_total else "Normal CUDA"
            savings = normal_total - graph_total
            rows.append({
                "batch_size": batch,
                "expected_repetitions": n,
                "normal_execution_total_ms": normal_total,
                "graph_capture_setup_ms": capture_cost,
                "graph_replay_total_ms": graph_replay_total,
                "graph_end_to_end_total_ms": graph_total,
                "normal_per_inference_ms": normal_total / n,
                "graph_replay_per_inference_ms": graph_replay_total / n,
                "selected_method": selected,
                "estimated_time_saved_ms": savings,
                "graph_end_to_end_speedup": (
                    normal_total / graph_total if graph_total > 0 else float("nan")
                ),
            })
            print(
                f"  N={n:4d} | normal={normal_total:9.4f} ms | "
                f"graph setup+replay={graph_total:9.4f} ms | choose {selected}"
            )

        del graph, graph_output, normal_output, x
        sync()

    results = pd.DataFrame(rows)
    captures = pd.DataFrame(capture_rows)
    results.to_csv(RESULTS_DIR / "adaptive_selection_results.csv", index=False)
    captures.to_csv(RESULTS_DIR / "graph_capture_measurements.csv", index=False)

    config = {
        "experiment": "Workload-dependent CUDA execution selection",
        "gpu": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "model": "MLP: 512 -> 512 -> 512 -> 512 -> 10",
        "batch_sizes": BATCH_SIZES,
        "expected_repetitions": REPETITION_COUNTS,
        "warmup_iterations": WARMUP_ITERATIONS,
        "timed_trials": TIMED_TRIALS,
        "capture_trials": CAPTURE_TRIALS,
        "selection_basis": "Median end-to-end wall time: normal execution vs capture setup + graph replay",
        "input_transfer_included": False,
    }
    with open(RESULTS_DIR / "adaptive_experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    print("\nSaved:")
    print(RESULTS_DIR / "adaptive_selection_results.csv")
    print(RESULTS_DIR / "graph_capture_measurements.csv")
    print(RESULTS_DIR / "adaptive_experiment_config.json")
    print("\nSelection summary:")
    print(results[[
        "batch_size", "expected_repetitions", "normal_execution_total_ms",
        "graph_end_to_end_total_ms", "selected_method"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
