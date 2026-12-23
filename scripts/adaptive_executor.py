"""Adaptive CUDA Execution Engine.

Implements workload-aware selection between Normal CUDA (eager) execution and
CUDA Graph capture/replay with persistent static input buffers for dynamic
inputs.
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from models.mlp import describe_mlp


@dataclass(frozen=True)
class WorkloadProfile:
    """Unique identifier for a calibrated inference workload."""

    model_signature: str
    model_id: int
    input_shape: tuple[int, ...]
    batch_size: int
    dtype: str
    device: str
    expected_repetitions: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_signature": self.model_signature,
            "model_id": self.model_id,
            "input_shape": list(self.input_shape),
            "batch_size": self.batch_size,
            "dtype": self.dtype,
            "device": self.device,
            "expected_repetitions": self.expected_repetitions,
        }


@dataclass
class CalibrationResult:
    """Stores calibration measurements, cost model estimates, and cached graph."""

    profile: WorkloadProfile
    selected_method: str  # "Normal CUDA" or "CUDA Graph"
    selection_reason: str
    graph_capture_succeeded: bool
    fallback_reason: Optional[str]

    # Per-inference and setup costs (wall-clock, ms)
    normal_per_inf_wall_ms: float
    graph_replay_per_inf_wall_ms: float
    input_update_per_inf_wall_ms: float
    graph_prep_wall_ms: float

    # Per-inference and setup costs (CUDA events, ms)
    normal_per_inf_cuda_ms: float
    graph_replay_per_inf_cuda_ms: float
    input_update_per_inf_cuda_ms: float

    # End-to-end totals for expected_repetitions N (wall-clock, ms)
    normal_total_wall_ms: float
    normal_total_std_ms: float
    graph_total_wall_ms: float  # C_graph + N * (L_graph + L_update)
    graph_total_std_ms: float

    # Cost model metrics
    estimated_break_even_n: Optional[float]
    improvement_pct: float
    speedup: float
    noise_margin_ms: float
    output_validated: bool

    # Cached CUDA Graph resources (not serialized)
    _graph: Optional[Any] = field(default=None, repr=False)
    _static_input: Optional[torch.Tensor] = field(default=None, repr=False)
    _static_output: Optional[torch.Tensor] = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.profile.to_dict(),
            "selected_method": self.selected_method,
            "selection_reason": self.selection_reason,
            "graph_capture_succeeded": self.graph_capture_succeeded,
            "fallback_reason": self.fallback_reason,
            "normal_per_inf_wall_ms": self.normal_per_inf_wall_ms,
            "graph_replay_per_inf_wall_ms": self.graph_replay_per_inf_wall_ms,
            "input_update_per_inf_wall_ms": self.input_update_per_inf_wall_ms,
            "graph_prep_wall_ms": self.graph_prep_wall_ms,
            "normal_per_inf_cuda_ms": self.normal_per_inf_cuda_ms,
            "graph_replay_per_inf_cuda_ms": self.graph_replay_per_inf_cuda_ms,
            "input_update_per_inf_cuda_ms": self.input_update_per_inf_cuda_ms,
            "normal_total_wall_ms": self.normal_total_wall_ms,
            "normal_total_std_ms": self.normal_total_std_ms,
            "graph_total_wall_ms": self.graph_total_wall_ms,
            "graph_total_std_ms": self.graph_total_std_ms,
            "estimated_break_even_n": self.estimated_break_even_n,
            "improvement_pct": self.improvement_pct,
            "speedup": self.speedup,
            "noise_margin_ms": self.noise_margin_ms,
            "output_validated": self.output_validated,
        }


def build_workload_profile(
    model: nn.Module,
    sample_input: torch.Tensor,
    expected_repetitions: int,
) -> WorkloadProfile:
    """Create a hashable WorkloadProfile from model, tensor, and repetition count."""
    if expected_repetitions < 1:
        raise ValueError(f"expected_repetitions must be >= 1, got {expected_repetitions}")
    shape = tuple(int(dim) for dim in sample_input.shape)
    batch_size = shape[0] if len(shape) >= 1 else 1
    return WorkloadProfile(
        model_signature=describe_mlp(model),
        model_id=id(model),
        input_shape=shape,
        batch_size=batch_size,
        dtype=str(sample_input.dtype),
        device=str(sample_input.device),
        expected_repetitions=int(expected_repetitions),
    )


def compute_break_even(
    c_graph: float,
    l_normal: float,
    l_graph: float,
    l_update: float,
) -> Optional[float]:
    """Compute N* = C_graph / (L_normal - L_graph - L_update) when denominator > 0."""
    denominator = l_normal - l_graph - l_update
    if denominator <= 0.0:
        return None
    if c_graph <= 0.0:
        return 0.0
    return float(c_graph / denominator)


class AdaptiveCUDAExecutor:
    """Workload-aware executor selecting between Normal CUDA and CUDA Graphs."""

    def __init__(
        self,
        min_improvement_pct: float = 5.0,
        noise_sigma_factor: float = 1.0,
        warmup_iterations: int = 20,
        calibration_trials: int = 7,
        setup_trials: int = 5,
        rtol: float = 1e-4,
        atol: float = 1e-5,
    ) -> None:
        if min_improvement_pct < 0.0:
            raise ValueError("min_improvement_pct must be non-negative")
        self.min_improvement_pct = float(min_improvement_pct)
        self.noise_sigma_factor = float(noise_sigma_factor)
        self.warmup_iterations = int(warmup_iterations)
        self.calibration_trials = int(calibration_trials)
        self.setup_trials = int(setup_trials)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self._cache: dict[WorkloadProfile, CalibrationResult] = {}

    def get_cached_profiles(self) -> list[WorkloadProfile]:
        return list(self._cache.keys())

    def get_cached_result(self, profile: WorkloadProfile) -> Optional[CalibrationResult]:
        return self._cache.get(profile)

    def clear_cache(self) -> None:
        for res in self._cache.values():
            res._graph = None
            res._static_input = None
            res._static_output = None
        self._cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _sync(device: torch.device) -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    @staticmethod
    def _measure_wall_and_cuda(fn, device: torch.device) -> tuple[float, float]:
        if device.type != "cuda":
            t0 = time.perf_counter()
            fn()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            return wall_ms, 0.0

        torch.cuda.synchronize(device)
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

    @staticmethod
    def _capture_graph(
        model: nn.Module,
        sample_input: torch.Tensor,
    ) -> tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]:
        static_input = torch.empty_like(sample_input)
        static_input.copy_(sample_input)

        capture_stream = torch.cuda.Stream(device=sample_input.device)
        capture_stream.wait_stream(torch.cuda.current_stream(sample_input.device))

        graph = torch.cuda.CUDAGraph()
        try:
            with torch.inference_mode():
                with torch.cuda.stream(capture_stream):
                    with torch.cuda.graph(graph, stream=capture_stream):
                        static_output = model(static_input)
        except Exception:
            try:
                graph.reset()
            except Exception:  # noqa: BLE001
                pass
            raise
        torch.cuda.current_stream(sample_input.device).wait_stream(capture_stream)
        graph.replay()
        torch.cuda.synchronize(sample_input.device)
        return graph, static_input, static_output

    def calibrate(
        self,
        model: nn.Module,
        sample_input: torch.Tensor,
        expected_repetitions: int = 1,
        force_recalibrate: bool = False,
    ) -> CalibrationResult:
        """Calibrate Normal CUDA vs CUDA Graph for a workload profile and cache decision."""
        profile = build_workload_profile(model, sample_input, expected_repetitions)
        if not force_recalibrate and profile in self._cache:
            return self._cache[profile]

        device = sample_input.device
        model_was_training = model.training
        model.eval()

        try:
            # Non-CUDA fallback (e.g. CPU unit tests)
            if device.type != "cuda" or not torch.cuda.is_available():
                def run_cpu():
                    with torch.inference_mode():
                        for _ in range(expected_repetitions):
                            model(sample_input)

                cpu_times = [self._measure_wall_and_cuda(run_cpu, device)[0] for _ in range(3)]
                total_med = float(np.median(cpu_times))
                total_std = float(np.std(cpu_times, ddof=1)) if len(cpu_times) > 1 else 0.0
                result = CalibrationResult(
                    profile=profile,
                    selected_method="Normal CUDA",
                    selection_reason="Fallback: CUDA device not used for this tensor.",
                    graph_capture_succeeded=False,
                    fallback_reason="Tensor device is not CUDA.",
                    normal_per_inf_wall_ms=total_med / expected_repetitions,
                    graph_replay_per_inf_wall_ms=0.0,
                    input_update_per_inf_wall_ms=0.0,
                    graph_prep_wall_ms=0.0,
                    normal_per_inf_cuda_ms=0.0,
                    graph_replay_per_inf_cuda_ms=0.0,
                    input_update_per_inf_cuda_ms=0.0,
                    normal_total_wall_ms=total_med,
                    normal_total_std_ms=total_std,
                    graph_total_wall_ms=float("inf"),
                    graph_total_std_ms=0.0,
                    estimated_break_even_n=None,
                    improvement_pct=0.0,
                    speedup=1.0,
                    noise_margin_ms=0.0,
                    output_validated=True,
                )
                self._cache[profile] = result
                return result

            # 1. Warmup
            with torch.inference_mode():
                for _ in range(self.warmup_iterations):
                    model(sample_input)
            self._sync(device)

            # Prepare a second input tensor for dynamic input update measurement
            alt_input = torch.randn_like(sample_input)

            # 2. Measure graph preparation cost (C_graph) with fallback handling
            graph: Optional[torch.cuda.CUDAGraph] = None
            static_input: Optional[torch.Tensor] = None
            static_output: Optional[torch.Tensor] = None
            prep_times: list[float] = []
            graph_capture_succeeded = True
            fallback_reason: Optional[str] = None

            try:
                for trial_idx in range(self.setup_trials):
                    gc.collect()
                    self._sync(device)
                    t0 = time.perf_counter()
                    cand_graph, cand_in, cand_out = self._capture_graph(model, sample_input)
                    prep_ms = (time.perf_counter() - t0) * 1000.0
                    prep_times.append(prep_ms)
                    if trial_idx == self.setup_trials - 1:
                        graph, static_input, static_output = cand_graph, cand_in, cand_out
                    else:
                        del cand_graph, cand_in, cand_out
            except Exception as exc:  # noqa: BLE001
                graph_capture_succeeded = False
                fallback_reason = f"{type(exc).__name__}: {exc}"
                graph = None
                static_input = None
                static_output = None
                gc.collect()
                try:
                    self._sync(device)
                except Exception:  # noqa: BLE001
                    pass

            # 3. Measure Normal CUDA execution across N repetitions
            def run_normal_n() -> None:
                with torch.inference_mode():
                    for idx in range(expected_repetitions):
                        inp = sample_input if idx % 2 == 0 else alt_input
                        model(inp)

            if not graph_capture_succeeded or graph is None or static_input is None or static_output is None:
                normal_walls = []
                normal_cudas = []
                for _ in range(self.calibration_trials):
                    nw, nc = self._measure_wall_and_cuda(run_normal_n, device)
                    normal_walls.append(nw)
                    normal_cudas.append(nc)

                n_med = float(np.median(normal_walls))
                n_std = float(np.std(normal_walls, ddof=1)) if len(normal_walls) > 1 else 0.0
                nc_med = float(np.median(normal_cudas))
                result = CalibrationResult(
                    profile=profile,
                    selected_method="Normal CUDA",
                    selection_reason=f"Fallback to Normal CUDA: graph capture failed ({fallback_reason}).",
                    graph_capture_succeeded=False,
                    fallback_reason=fallback_reason,
                    normal_per_inf_wall_ms=n_med / expected_repetitions,
                    graph_replay_per_inf_wall_ms=0.0,
                    input_update_per_inf_wall_ms=0.0,
                    graph_prep_wall_ms=0.0,
                    normal_per_inf_cuda_ms=nc_med / expected_repetitions,
                    graph_replay_per_inf_cuda_ms=0.0,
                    input_update_per_inf_cuda_ms=0.0,
                    normal_total_wall_ms=n_med,
                    normal_total_std_ms=n_std,
                    graph_total_wall_ms=float("inf"),
                    graph_total_std_ms=0.0,
                    estimated_break_even_n=None,
                    improvement_pct=0.0,
                    speedup=1.0,
                    noise_margin_ms=0.0,
                    output_validated=True,
                )
                self._cache[profile] = result
                return result

            # 4. Validate output equivalence with dynamic input update
            with torch.inference_mode():
                normal_ref = model(alt_input)
            static_input.copy_(alt_input)
            graph.replay()
            self._sync(device)

            output_validated = True
            try:
                torch.testing.assert_close(normal_ref, static_output, rtol=self.rtol, atol=self.atol)
            except AssertionError as exc:
                output_validated = False
                fallback_reason = f"Output mismatch: {exc}"

            # 5. Measure Normal CUDA vs Graph Replay (with input updates) in alternating order
            def run_graph_with_update_n() -> None:
                with torch.inference_mode():
                    for idx in range(expected_repetitions):
                        inp = sample_input if idx % 2 == 0 else alt_input
                        static_input.copy_(inp)
                        graph.replay()

            def run_input_update_only_n() -> None:
                with torch.inference_mode():
                    for idx in range(expected_repetitions):
                        inp = sample_input if idx % 2 == 0 else alt_input
                        static_input.copy_(inp)

            def run_replay_only_n() -> None:
                with torch.inference_mode():
                    for _ in range(expected_repetitions):
                        graph.replay()

            normal_walls, normal_cudas = [], []
            graph_walls, graph_cudas = [], []
            update_walls, update_cudas = [], []
            replay_walls, replay_cudas = [], []

            for trial in range(1, self.calibration_trials + 1):
                jobs = [
                    ("normal", run_normal_n),
                    ("graph", run_graph_with_update_n),
                ]
                if trial % 2 == 0:
                    jobs.reverse()
                measured = {}
                for name, fn in jobs:
                    measured[name] = self._measure_wall_and_cuda(fn, device)
                normal_walls.append(measured["normal"][0])
                normal_cudas.append(measured["normal"][1])
                graph_walls.append(measured["graph"][0])
                graph_cudas.append(measured["graph"][1])

                uw, uc = self._measure_wall_and_cuda(run_input_update_only_n, device)
                rw, rc = self._measure_wall_and_cuda(run_replay_only_n, device)
                update_walls.append(uw)
                update_cudas.append(uc)
                replay_walls.append(rw)
                replay_cudas.append(rc)

            c_graph = float(np.median(prep_times))
            n_total_med = float(np.median(normal_walls))
            n_total_std = float(np.std(normal_walls, ddof=1)) if len(normal_walls) > 1 else 0.0
            g_replay_update_med = float(np.median(graph_walls))
            g_replay_update_std = float(np.std(graph_walls, ddof=1)) if len(graph_walls) > 1 else 0.0

            prep_std = float(np.std(prep_times, ddof=1)) if len(prep_times) > 1 else 0.0
            graph_total_e2e = c_graph + g_replay_update_med
            graph_total_std = math.sqrt(prep_std**2 + g_replay_update_std**2)

            l_normal = n_total_med / expected_repetitions
            l_update = float(np.median(update_walls)) / expected_repetitions
            l_graph = float(np.median(replay_walls)) / expected_repetitions

            l_normal_cuda = float(np.median(normal_cudas)) / expected_repetitions
            l_update_cuda = float(np.median(update_cudas)) / expected_repetitions
            l_graph_cuda = float(np.median(replay_cudas)) / expected_repetitions

            break_even_n = compute_break_even(c_graph, l_normal, l_graph, l_update)
            time_saved = n_total_med - graph_total_e2e
            improvement_pct = (time_saved / n_total_med * 100.0) if n_total_med > 0 else 0.0
            speedup = (n_total_med / graph_total_e2e) if graph_total_e2e > 0 else 1.0
            combined_std = math.sqrt(n_total_std**2 + graph_total_std**2)
            noise_margin_ms = self.noise_sigma_factor * combined_std

            # 6. Adaptive decision with threshold and noise guard
            if not output_validated:
                selected_method = "Normal CUDA"
                selection_reason = f"Fallback to Normal CUDA due to output validation failure ({fallback_reason})."
            elif graph_total_e2e >= n_total_med:
                selected_method = "Normal CUDA"
                selection_reason = (
                    f"Normal CUDA is faster ({n_total_med:.3f} ms vs {graph_total_e2e:.3f} ms "
                    f"including {c_graph:.3f} ms graph setup)."
                )
            elif improvement_pct < self.min_improvement_pct:
                selected_method = "Normal CUDA"
                selection_reason = (
                    f"Measured improvement ({improvement_pct:.2f}%) is below the "
                    f"{self.min_improvement_pct:.1f}% threshold."
                )
            elif time_saved <= noise_margin_ms:
                selected_method = "Normal CUDA"
                selection_reason = (
                    f"Time saved ({time_saved:.3f} ms) is within measurement noise "
                    f"(margin {noise_margin_ms:.3f} ms)."
                )
            else:
                selected_method = "CUDA Graph"
                be_str = f"{break_even_n:.1f}" if break_even_n is not None else "N/A"
                selection_reason = (
                    f"CUDA Graph reduces end-to-end latency by {improvement_pct:.2f}% "
                    f"({speedup:.2f}x, break-even N*={be_str}) above noise margin."
                )

            result = CalibrationResult(
                profile=profile,
                selected_method=selected_method,
                selection_reason=selection_reason,
                graph_capture_succeeded=graph_capture_succeeded,
                fallback_reason=fallback_reason,
                normal_per_inf_wall_ms=l_normal,
                graph_replay_per_inf_wall_ms=l_graph,
                input_update_per_inf_wall_ms=l_update,
                graph_prep_wall_ms=c_graph,
                normal_per_inf_cuda_ms=l_normal_cuda,
                graph_replay_per_inf_cuda_ms=l_graph_cuda,
                input_update_per_inf_cuda_ms=l_update_cuda,
                normal_total_wall_ms=n_total_med,
                normal_total_std_ms=n_total_std,
                graph_total_wall_ms=graph_total_e2e,
                graph_total_std_ms=graph_total_std,
                estimated_break_even_n=break_even_n,
                improvement_pct=improvement_pct,
                speedup=speedup,
                noise_margin_ms=noise_margin_ms,
                output_validated=output_validated,
                _graph=graph,
                _static_input=static_input,
                _static_output=static_output,
            )
            self._cache[profile] = result
            return result
        finally:
            if model_was_training:
                model.train()

    def execute_single(
        self,
        model: nn.Module,
        input_tensor: torch.Tensor,
        expected_repetitions: int = 1,
        force_method: Optional[str] = None,
    ) -> tuple[torch.Tensor, CalibrationResult]:
        """Execute one inference using the calibrated (or forced) execution path."""
        cal = self.calibrate(model, input_tensor, expected_repetitions=expected_repetitions)
        method = force_method if force_method is not None else cal.selected_method

        with torch.inference_mode():
            if (
                method == "CUDA Graph"
                and cal.graph_capture_succeeded
                and cal._graph is not None
                and cal._static_input is not None
                and cal._static_output is not None
            ):
                cal._static_input.copy_(input_tensor)
                cal._graph.replay()
                return cal._static_output.clone(), cal
            return model(input_tensor), cal

    def execute_sequence(
        self,
        model: nn.Module,
        inputs: Sequence[torch.Tensor],
        expected_repetitions: Optional[int] = None,
        force_method: Optional[str] = None,
    ) -> tuple[list[torch.Tensor], CalibrationResult, float, float]:
        """Execute a sequence of dynamic inputs and return (outputs, calibration, wall_ms, cuda_ms)."""
        if len(inputs) == 0:
            raise ValueError("inputs sequence must not be empty")
        n_reps = int(expected_repetitions) if expected_repetitions is not None else len(inputs)
        cal = self.calibrate(model, inputs[0], expected_repetitions=n_reps)
        method = force_method if force_method is not None else cal.selected_method
        device = inputs[0].device
        outputs: list[torch.Tensor] = []

        def run_seq() -> None:
            with torch.inference_mode():
                if (
                    method == "CUDA Graph"
                    and cal.graph_capture_succeeded
                    and cal._graph is not None
                    and cal._static_input is not None
                    and cal._static_output is not None
                ):
                    for tensor in inputs:
                        cal._static_input.copy_(tensor)
                        cal._graph.replay()
                        outputs.append(cal._static_output.clone())
                else:
                    for tensor in inputs:
                        outputs.append(model(tensor))

        wall_ms, cuda_ms = self._measure_wall_and_cuda(run_seq, device)
        return outputs, cal, wall_ms, cuda_ms
