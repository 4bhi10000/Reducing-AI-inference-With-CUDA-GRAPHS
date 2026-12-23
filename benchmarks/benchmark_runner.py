"""Shared multi-workload benchmark runner for MLP, CNN, Transformer, and custom models."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine.adaptive_executor import AdaptiveExecutor
from engine.hardware_profile import HardwareFingerprint, ensure_output_matches_hardware
from engine.workload_registry import create_default_registry

DEFAULT_BATCH_SIZES = [1, 16, 64, 256]
DEFAULT_REPETITIONS = [1, 10, 100, 1000]
WARMUP_ITERATIONS = 50
TIMED_TRIALS = 7
SEED = 42


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "p95": float(np.percentile(arr, 95)),
    }


def run_workload_benchmark(
    workload_name: str,
    batch_sizes: Sequence[int] = DEFAULT_BATCH_SIZES,
    repetitions: Sequence[int] = DEFAULT_REPETITIONS,
    trials: int = TIMED_TRIALS,
    output_root: Path | None = None,
    raw_dir: Path | None = None,
    allow_overwrite: bool = False,
) -> Path:
    import pandas as pd

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Cannot run GPU workload benchmark.")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda")
    hw = HardwareFingerprint.from_device(device)

    registry = create_default_registry()
    entry = registry.get(workload_name)

    base_out = Path(output_root) if output_root is not None else (BASE_DIR / "results" / "generalized")
    out_dir = base_out / entry.name
    ensure_output_matches_hardware(out_dir / f"{entry.name}_config.json", hw, allow_overwrite=allow_overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)
    if raw_dir is not None:
        Path(raw_dir).mkdir(parents=True, exist_ok=True)

    model = entry.model_factory().to(device).eval()

    executor = AdaptiveExecutor(
        model=model,
        input_factory=entry.input_factory,
        device=device,
        warmup_iterations=WARMUP_ITERATIONS,
        calibration_trials=7,
        hardware_profile=hw,
    )

    gpu_name = torch.cuda.get_device_name(0)
    print("=" * 80)
    print(f"GENERALIZED BENCHMARK — WORKLOAD: {entry.name.upper()} | GPU: {gpu_name}")
    print("=" * 80)

    summary_rows: list[dict] = []
    trial_rows: list[dict] = []

    for batch in batch_sizes:
        x = entry.input_factory(batch, device)

        # Warmup
        with torch.inference_mode():
            for _ in range(WARMUP_ITERATIONS):
                model(x)
        torch.cuda.synchronize(device)

        # Capture once per batch size for benchmark measurement
        handle = executor._graph_exec.capture(model, x)
        ref_out = executor._normal.run_once(model, x).clone()
        graph_out = executor._graph_exec.replay_once(handle, x)
        torch.testing.assert_close(ref_out, graph_out, rtol=1e-4, atol=1e-5)

        for n in repetitions:
            dec = executor.select_execution(expected_replays=n, batch_size=batch, sample_input=x)

            normal_walls, normal_events = [], []
            graph_walls, graph_events = [], []

            for t in range(1, trials + 1):
                jobs = [
                    ("normal", lambda: executor._normal.run_n(model, x, n)),
                    ("graph", lambda: executor._graph_exec.replay_n(handle, n, x)),
                ]
                if t % 2 == 0:
                    jobs.reverse()
                res = {name: executor._normal.measure_fn(fn, device) for name, fn in jobs}

                nw, nc = res["normal"]
                gw_cached, gc = res["graph"]
                gw_e2e = handle.capture_time_ms + gw_cached

                normal_walls.append(nw)
                normal_events.append(nc)
                graph_walls.append(gw_e2e)
                graph_events.append(gc)

                trial_rows.append({
                    "workload": entry.name,
                    "batch_size": batch,
                    "expected_replays": n,
                    "trial": t,
                    "execution_order": "normal->graph" if t % 2 == 1 else "graph->normal",
                    "normal_wall_ms": nw,
                    "graph_e2e_wall_ms": gw_e2e,
                    "graph_cached_wall_ms": gw_cached,
                    "normal_cuda_event_ms": nc,
                    "graph_cuda_event_ms": gc,
                })

            nw_s = summarize(normal_walls)
            gw_s = summarize(graph_walls)
            nc_s = summarize(normal_events)
            gc_s = summarize(graph_events)

            actual_faster = "CUDA Graph" if gw_s["median"] < nw_s["median"] else "Normal CUDA"
            actual_speedup = nw_s["median"] / gw_s["median"] if gw_s["median"] > 0 else 1.0
            normal_throughput = (batch * n) / (nw_s["median"] / 1000.0)
            graph_throughput = (batch * n) / (gw_s["median"] / 1000.0)

            summary_rows.append({
                "workload": entry.name,
                "model_name": dec.profile.model_name,
                "model_type": dec.profile.model_type,
                "parameter_count": dec.profile.parameter_count,
                "input_dimensions": str(list(dec.profile.input_dimensions)),
                "sequence_length": dec.profile.sequence_length,
                "dtype": dec.profile.dtype,
                "batch_size": batch,
                "expected_replays": n,
                "graph_capture_ms": handle.capture_time_ms,
                "normal_wall_median_ms": nw_s["median"],
                "normal_wall_mean_ms": nw_s["mean"],
                "normal_wall_std_ms": nw_s["std"],
                "normal_wall_p95_ms": nw_s["p95"],
                "normal_cuda_event_median_ms": nc_s["median"],
                "graph_e2e_wall_median_ms": gw_s["median"],
                "graph_e2e_wall_mean_ms": gw_s["mean"],
                "graph_e2e_wall_std_ms": gw_s["std"],
                "graph_e2e_wall_p95_ms": gw_s["p95"],
                "graph_cuda_event_median_ms": gc_s["median"],
                "normal_throughput_samples_s": normal_throughput,
                "graph_e2e_throughput_samples_s": graph_throughput,
                "predicted_speedup": dec.predicted_speedup,
                "actual_speedup": actual_speedup,
                "selected_strategy": dec.selected_strategy,
                "actual_faster_strategy": actual_faster,
                "decision_correct": bool(dec.selected_strategy == actual_faster),
                "decision_confidence": dec.confidence,
                "decision_type": dec.profile.decision_type,
                "selection_reason": dec.reason,
                "output_validated": True,
            })

            print(
                f"  B={batch:3d} N={n:4d} | Normal={nw_s['median']:8.3f} ms | "
                f"Graph(e2e)={gw_s['median']:8.3f} ms | Sel={dec.selected_strategy:11s} | "
                f"Act={actual_faster:11s} ({actual_speedup:.2f}x)"
            )

        del handle, x, ref_out, graph_out
        torch.cuda.synchronize(device)

    summary_df = pd.DataFrame(summary_rows)
    trials_df = pd.DataFrame(trial_rows)
    summary_df.to_csv(out_dir / f"{entry.name}_results.csv", index=False)
    trials_df.to_csv(out_dir / f"{entry.name}_trials.csv", index=False)
    if raw_dir is not None:
        trials_df.to_csv(Path(raw_dir) / f"generalized_{entry.name}_trials.csv", index=False)

    meta = {
        "workload": entry.name,
        "gpu": gpu_name,
        "hardware_profile": hw.to_dict(),
        "python_version": platform.python_version(),
        "pytorch": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda),
        "batch_sizes": list(batch_sizes),
        "repetitions": list(repetitions),
        "warmup_iterations": WARMUP_ITERATIONS,
        "trials": trials,
        "decision_accuracy_pct": float(summary_df["decision_correct"].mean() * 100.0),
    }
    with open(out_dir / f"{entry.name}_config.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4)

    print(f"Saved {entry.name} results to {out_dir} (Decision Accuracy: {meta['decision_accuracy_pct']:.1f}%)")
    return out_dir
