
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZES = [1, 16, 64, 256, 1024]

WARMUP_ITERATIONS = 50
BENCHMARK_ITERATIONS = 500
TRIALS = 7

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


# ============================================================
# 2. GPU VERIFICATION
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available. Check your PyTorch installation."
    )

DEVICE = torch.device("cuda")

print("=" * 70)
print("REDUCING AI INFERENCE OVERHEAD WITH CUDA GRAPHS")
print("=" * 70)

print("PyTorch version:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))

GPU_PROPERTIES = torch.cuda.get_device_properties(0)

print(
    "GPU memory:",
    round(GPU_PROPERTIES.total_memory / 1024**3, 2),
    "GB"
)


# ============================================================
# 3. MODEL DEFINITION
# ============================================================

class InferenceMLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),

            nn.Linear(512, 512),
            nn.ReLU(),

            nn.Linear(512, 512),
            nn.ReLU(),

            nn.Linear(512, 10)
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# 4. MODEL INITIALIZATION
# ============================================================

model = InferenceMLP().to(DEVICE)
model.eval()

print("\nMODEL ARCHITECTURE")
print("-" * 70)
print(model)


# ============================================================
# 5. NORMAL CUDA INFERENCE
# ============================================================

def normal_inference(static_input, iterations):

    output = None

    with torch.inference_mode():

        for _ in range(iterations):
            output = model(static_input)

    return output


# ============================================================
# 6. CUDA GRAPH CAPTURE AND INITIAL REPLAY
# ============================================================

def create_cuda_graph(static_input):

    graph = torch.cuda.CUDAGraph()

    # Create a separate warm-up stream.
    warmup_stream = torch.cuda.Stream()

    warmup_stream.wait_stream(torch.cuda.current_stream())

    # Warm up model operations before capture.
    with torch.cuda.stream(warmup_stream):

        with torch.inference_mode():

            for _ in range(WARMUP_ITERATIONS):
                model(static_input)

    # Synchronize streams before capturing.
    torch.cuda.current_stream().wait_stream(warmup_stream)

    torch.cuda.synchronize()

    # Capture model forward operations.
    with torch.inference_mode():

        with torch.cuda.graph(graph):
            graph_output = model(static_input)

    # IMPORTANT:
    # Replay once after capture so graph_output contains
    # a valid computed result before output validation.
    graph.replay()

    torch.cuda.synchronize()

    return graph, graph_output


# ============================================================
# 7. CUDA GRAPH REPLAY
# ============================================================

def graph_inference(graph, iterations):

    with torch.inference_mode():

        for _ in range(iterations):
            graph.replay()


# ============================================================
# 8. PERFORMANCE MEASUREMENT
# ============================================================

def measure_execution(method, iterations):

    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_wall = time.perf_counter()

    start_event.record()

    method(iterations)

    end_event.record()

    torch.cuda.synchronize()

    end_wall = time.perf_counter()

    gpu_total_ms = start_event.elapsed_time(end_event)

    wall_total_ms = (end_wall - start_wall) * 1000

    return {

        "gpu_total_ms": gpu_total_ms,

        "gpu_latency_ms":
            gpu_total_ms / iterations,

        "wall_total_ms":
            wall_total_ms,

        "wall_latency_ms":
            wall_total_ms / iterations

    }


# ============================================================
# 9. BENCHMARK EXECUTION
# ============================================================

raw_results = []

print("\nSTARTING BENCHMARK")
print("=" * 70)

for batch_size in BATCH_SIZES:

    print("\n" + "=" * 70)
    print("BATCH SIZE:", batch_size)
    print("=" * 70)

    # Fixed input tensor for both execution methods.
    static_input = torch.randn(
        batch_size,
        512,
        device=DEVICE
    )

    # Capture CUDA Graph.
    graph, graph_output = create_cuda_graph(static_input)

    # Generate normal CUDA output.
    normal_output = normal_inference(static_input, 1)

    torch.cuda.synchronize()

    # Validate numerical equivalence.
    torch.testing.assert_close(
        normal_output,
        graph_output,
        rtol=1e-4,
        atol=1e-5
    )

    print("Output validation: PASSED")

    # Warm up both execution paths.
    normal_inference(
        static_input,
        WARMUP_ITERATIONS
    )

    graph_inference(
        graph,
        WARMUP_ITERATIONS
    )

    torch.cuda.synchronize()

    # Execution methods.
    methods = {

        "Normal CUDA": lambda n:
            normal_inference(static_input, n),

        "CUDA Graph": lambda n:
            graph_inference(graph, n)

    }

    # Seven independent measurement trials.
    for trial in range(1, TRIALS + 1):

        method_names = list(methods.keys())

        # Alternate execution order between trials.
        if trial % 2 == 0:
            method_names.reverse()

        for method_name in method_names:

            measurements = measure_execution(
                methods[method_name],
                BENCHMARK_ITERATIONS
            )

            total_inputs = (
                batch_size * BENCHMARK_ITERATIONS
            )

            gpu_throughput = (
                total_inputs /
                (measurements["gpu_total_ms"] / 1000)
            )

            wall_throughput = (
                total_inputs /
                (measurements["wall_total_ms"] / 1000)
            )

            row = {

                "batch_size": batch_size,

                "method": method_name,

                "trial": trial,

                "iterations": BENCHMARK_ITERATIONS,

                **measurements,

                "gpu_throughput_inputs_per_second":
                    gpu_throughput,

                "wall_throughput_inputs_per_second":
                    wall_throughput

            }

            raw_results.append(row)

            print(
                f"Trial {trial} | "
                f"{method_name:12s} | "
                f"GPU: {measurements['gpu_latency_ms']:.6f} ms | "
                f"Wall: {measurements['wall_latency_ms']:.6f} ms"
            )

    # Release resources for the current batch size.
    del graph
    del graph_output
    del normal_output
    del static_input

    torch.cuda.synchronize()


# ============================================================
# 10. SAVE RAW BENCHMARK RESULTS
# ============================================================

raw_df = pd.DataFrame(raw_results)

raw_file = RESULTS_DIR / "raw_results.csv"

raw_df.to_csv(raw_file, index=False)

print("\nRaw benchmark results saved:", raw_file)


# ============================================================
# 11. SUMMARY STATISTICS
# ============================================================

def calculate_statistics(series):

    values = series.to_numpy()

    return {

        "median": float(np.median(values)),

        "mean": float(np.mean(values)),

        "std": float(np.std(values, ddof=1)),

        "p95": float(np.percentile(values, 95))

    }


summary_results = []

for batch_size in BATCH_SIZES:

    batch_df = raw_df[
        raw_df["batch_size"] == batch_size
    ]

    normal = batch_df[
        batch_df["method"] == "Normal CUDA"
    ]

    graph = batch_df[
        batch_df["method"] == "CUDA Graph"
    ]

    normal_gpu = calculate_statistics(
        normal["gpu_latency_ms"]
    )

    graph_gpu = calculate_statistics(
        graph["gpu_latency_ms"]
    )

    normal_wall = calculate_statistics(
        normal["wall_latency_ms"]
    )

    graph_wall = calculate_statistics(
        graph["wall_latency_ms"]
    )

    normal_throughput = calculate_statistics(
        normal["wall_throughput_inputs_per_second"]
    )

    graph_throughput = calculate_statistics(
        graph["wall_throughput_inputs_per_second"]
    )

    summary_results.append({

        "batch_size": batch_size,

        "normal_gpu_median_ms":
            normal_gpu["median"],

        "graph_gpu_median_ms":
            graph_gpu["median"],

        "normal_gpu_mean_ms":
            normal_gpu["mean"],

        "graph_gpu_mean_ms":
            graph_gpu["mean"],

        "normal_gpu_std_ms":
            normal_gpu["std"],

        "graph_gpu_std_ms":
            graph_gpu["std"],

        "normal_gpu_p95_ms":
            normal_gpu["p95"],

        "graph_gpu_p95_ms":
            graph_gpu["p95"],

        "normal_wall_median_ms":
            normal_wall["median"],

        "graph_wall_median_ms":
            graph_wall["median"],

        "normal_wall_mean_ms":
            normal_wall["mean"],

        "graph_wall_mean_ms":
            graph_wall["mean"],

        "normal_wall_std_ms":
            normal_wall["std"],

        "graph_wall_std_ms":
            graph_wall["std"],

        "normal_wall_p95_ms":
            normal_wall["p95"],

        "graph_wall_p95_ms":
            graph_wall["p95"],

        "normal_throughput_inputs_per_second":
            normal_throughput["median"],

        "graph_throughput_inputs_per_second":
            graph_throughput["median"],

        "gpu_speedup":
            normal_gpu["median"] / graph_gpu["median"],

        "wall_speedup":
            normal_wall["median"] / graph_wall["median"],

        "wall_latency_reduction_percent":
            (
                (
                    normal_wall["median"] -
                    graph_wall["median"]
                ) / normal_wall["median"]
            ) * 100

    })


summary_df = pd.DataFrame(summary_results)

summary_file = RESULTS_DIR / "summary_results.csv"

summary_df.to_csv(summary_file, index=False)


# ============================================================
# 12. SAVE EXPERIMENT CONFIGURATION
# ============================================================

configuration = {

    "project":
        "Reducing AI Inference Overhead with CUDA Graphs",

    "gpu":
        torch.cuda.get_device_name(0),

    "pytorch":
        torch.__version__,

    "cuda_runtime":
        torch.version.cuda,

    "model":
        "MLP: 512 -> 512 -> 512 -> 512 -> 10",

    "batch_sizes":
        BATCH_SIZES,

    "warmup_iterations":
        WARMUP_ITERATIONS,

    "benchmark_iterations":
        BENCHMARK_ITERATIONS,

    "trials":
        TRIALS,

    "measurement_methods": [
        "CUDA Events",
        "Wall Clock"
    ]

}

config_file = RESULTS_DIR / "experiment_config.json"

with open(config_file, "w") as file:

    json.dump(
        configuration,
        file,
        indent=4
    )


# ============================================================
# 13. FINAL RESULTS
# ============================================================

print("\n")

print("=" * 90)
print("FINAL CUDA GRAPHS BENCHMARK RESULTS")
print("=" * 90)

display_columns = [

    "batch_size",

    "normal_gpu_median_ms",

    "graph_gpu_median_ms",

    "normal_wall_median_ms",

    "graph_wall_median_ms",

    "wall_speedup",

    "wall_latency_reduction_percent"

]

print(
    summary_df[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\n" + "=" * 70)

print("ALL OUTPUT VALIDATION CHECKS PASSED")

print("\nFILES GENERATED:")

print("1.", raw_file)
print("2.", summary_file)
print("3.", config_file)

print("\nBENCHMARK COMPLETED SUCCESSFULLY!")

print("=" * 70)
