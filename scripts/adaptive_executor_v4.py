"""Adaptive CUDA Execution Engine — Version 4.

Addresses V3 audit findings while preserving V3 as baseline:
  1. Consistent CUDA stream reuse & post-capture warmup replays.
  2. Symmetric output ownership/cloning across Normal CUDA and CUDA Graph.
  3. Explicit separation of First-Use (includes C_setup) and Cached (excludes C_setup) cost models.
  4. Complete WorkloadProfileV4 cache key including min_improvement_pct, noise_sigma_factor,
     clone_outputs, and scenario so threshold changes invalidate stale cache entries.
  5. Three-state decision confidence: confident_graph, confident_normal, uncertain.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from models.mlp import describe_mlp

ExecutionScenario = Literal["first_use", "cached"]
ConfidenceState = Literal["confident_graph", "confident_normal", "uncertain"]


@dataclass(frozen=True)
class WorkloadProfileV4:
    """Hashable cache key including all workload and decision-policy parameters."""

    model_signature: str
    model_id: int
    input_shape: tuple[int, ...]
    batch_size: int
    dtype: str
    device: str
    expected_repetitions: int
    min_improvement_pct: float
    noise_sigma_factor: float
    clone_outputs: bool
    scenario: ExecutionScenario

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_signature": self.model_signature,
            "model_id": self.model_id,
            "input_shape": list(self.input_shape),
            "batch_size": self.batch_size,
            "dtype": self.dtype,
            "device": self.device,
            "expected_repetitions": self.expected_repetitions,
            "min_improvement_pct": self.min_improvement_pct,
            "noise_sigma_factor": self.noise_sigma_factor,
            "clone_outputs": self.clone_outputs,
            "scenario": self.scenario,
        }


@dataclass
class CalibrationResultV4:
    """Stores V4 calibration measurements, first-use & cached models, and cached graph."""

    profile: WorkloadProfileV4
    selected_method: str  # "Normal CUDA" or "CUDA Graph"
    prediction_confidence: ConfidenceState
    selection_reason: str
    graph_capture_succeeded: bool
    fallback_reason: Optional[str]

    # Per-inference and setup costs (wall-clock, ms)
    normal_per_inf_wall_ms: float
    graph_replay_per_inf_wall_ms: float
    input_update_per_inf_wall_ms: float
    output_copy_per_inf_wall_ms: float
    graph_setup_wall_ms: float

    # Per-inference CUDA event timings (ms)
    normal_per_inf_cuda_ms: float
    graph_replay_per_inf_cuda_ms: float
    input_update_per_inf_cuda_ms: float

    # First-use totals for N repetitions (includes C_setup)
    first_use_normal_total_ms: float
    first_use_graph_total_ms: float
    first_use_speedup: float
    first_use_improvement_pct: float
    first_use_noise_margin_ms: float

    # Cached-execution totals for N repetitions (excludes C_setup)
    cached_normal_total_ms: float
    cached_graph_total_ms: float
    cached_speedup: float
    cached_improvement_pct: float
    cached_noise_margin_ms: float

    # Variability
    normal_total_std_ms: float
    graph_setup_std_ms: float
    graph_replay_total_std_ms: float

    # Break-even & protocol metadata
    estimated_break_even_n: Optional[float]
    break_even_note: str
    output_validated: bool
    warmup_iterations: int
    post_capture_warmup_replays: int
    calibration_trials: int
    setup_trials: int

    # Cached CUDA Graph resources (not serialized)
    _graph: Optional[Any] = field(default=None, repr=False)
    _static_input: Optional[torch.Tensor] = field(default=None, repr=False)
    _static_output: Optional[torch.Tensor] = field(default=None, repr=False)


def build_workload_profile_v4(
    model: nn.Module,
    sample_input: torch.Tensor,
    expected_repetitions: int,
    min_improvement_pct: float = 5.0,
    noise_sigma_factor: float = 1.0,
    clone_outputs: bool = True,
    scenario: ExecutionScenario = "first_use",
) -> WorkloadProfileV4:
    """Create a complete WorkloadProfileV4 including all decision-affecting settings."""
    if expected_repetitions < 1:
        raise ValueError(f"expected_repetitions must be >= 1, got {expected_repetitions}")
    if scenario not in ("first_use", "cached"):
        raise ValueError(f"Invalid scenario: {scenario}")
    shape = tuple(int(dim) for dim in sample_input.shape)
    batch_size = shape[0] if len(shape) >= 1 else 1
    return WorkloadProfileV4(
        model_signature=describe_mlp(model),
        model_id=id(model),
        input_shape=shape,
        batch_size=batch_size,
        dtype=str(sample_input.dtype),
        device=str(sample_input.device),
        expected_repetitions=int(expected_repetitions),
        min_improvement_pct=float(min_improvement_pct),
        noise_sigma_factor=float(noise_sigma_factor),
        clone_outputs=bool(clone_outputs),
        scenario=scenario,
    )


def compute_break_even_v4(
    c_setup: float,
    l_normal: float,
    l_replay: float,
    l_update: float,
    l_copy: float = 0.0,
) -> tuple[Optional[float], str]:
    """Compute N* = C_setup / (L_normal - L_replay - L_update - L_copy) when denominator > 0."""
    denominator = l_normal - l_replay - l_update - l_copy
    if denominator <= 0.0:
        return None, "No break-even: CUDA Graph per-inference cost >= Normal CUDA."
    if c_setup <= 0.0:
        return 0.0, "Immediate break-even (zero setup cost)."
    return float(c_setup / denominator), "Valid positive break-even from measured per-inference costs."


def evaluate_decision_policy(
    normal_total_ms: float,
    graph_total_ms: float,
    noise_margin_ms: float,
    min_improvement_pct: float,
    graph_capture_succeeded: bool,
    output_validated: bool,
    fallback_reason: Optional[str] = None,
) -> tuple[str, ConfidenceState, str]:
    """Three-state decision policy: confident_graph, confident_normal, or uncertain."""
    if not graph_capture_succeeded:
        return (
            "Normal CUDA",
            "confident_normal",
            f"Fallback to Normal CUDA: graph capture failed ({fallback_reason}).",
        )
    if not output_validated:
        return (
            "Normal CUDA",
            "confident_normal",
            f"Fallback to Normal CUDA: output validation failed ({fallback_reason}).",
        )
    if graph_total_ms >= normal_total_ms:
        return (
            "Normal CUDA",
            "confident_normal",
            f"Normal CUDA is faster ({normal_total_ms:.3f} ms vs {graph_total_ms:.3f} ms).",
        )

    time_saved = normal_total_ms - graph_total_ms
    improvement_pct = (time_saved / normal_total_ms * 100.0) if normal_total_ms > 0.0 else 0.0
    speedup = (normal_total_ms / graph_total_ms) if graph_total_ms > 0.0 else 1.0

    if improvement_pct < min_improvement_pct:
        return (
            "Normal CUDA",
            "uncertain",
            f"Uncertain decision: improvement ({improvement_pct:.2f}%) is below "
            f"{min_improvement_pct:.1f}% threshold; conservatively using Normal CUDA.",
        )
    if time_saved <= noise_margin_ms:
        return (
            "Normal CUDA",
            "uncertain",
            f"Uncertain decision: time saved ({time_saved:.3f} ms) is within measurement "
            f"noise ({noise_margin_ms:.3f} ms); conservatively using Normal CUDA (consider more trials).",
        )

    return (
        "CUDA Graph",
        "confident_graph",
        f"CUDA Graph confidently faster by {improvement_pct:.2f}% ({speedup:.2f}x) above noise margin.",
    )


class AdaptiveCUDAExecutorV4:
    """V4 workload-aware CUDA execution selector with consistent stream & output handling."""

    def __init__(
        self,
        min_improvement_pct: float = 5.0,
        noise_sigma_factor: float = 1.0,
        warmup_iterations: int = 20,
        post_capture_warmup_replays: int = 3,
        calibration_trials: int = 10,
        setup_trials: int = 5,
        clone_outputs: bool = True,
        default_scenario: ExecutionScenario = "first_use",
        rtol: float = 1e-4,
        atol: float = 1e-5,
    ) -> None:
        if min_improvement_pct < 0.0:
            raise ValueError("min_improvement_pct must be non-negative")
        self.min_improvement_pct = float(min_improvement_pct)
        self.noise_sigma_factor = float(noise_sigma_factor)
        self.warmup_iterations = int(warmup_iterations)
        self.post_capture_warmup_replays = int(post_capture_warmup_replays)
        self.calibration_trials = int(calibration_trials)
        self.setup_trials = int(setup_trials)
        self.clone_outputs = bool(clone_outputs)
        self.default_scenario: ExecutionScenario = default_scenario
        self.rtol = float(rtol)
        self.atol = float(atol)
        self._cache: dict[WorkloadProfileV4, CalibrationResultV4] = {}
        self._capture_streams: dict[str, torch.cuda.Stream] = {}

    def get_cached_profiles(self) -> list[WorkloadProfileV4]:
        return list(self._cache.keys())

    def get_cached_result(self, profile: WorkloadProfileV4) -> Optional[CalibrationResultV4]:
        return self._cache.get(profile)

    def clear_cache(self) -> None:
        for res in self._cache.values():
            res._graph = None
            res._static_input = None
            res._static_output = None
        self._cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _get_capture_stream(self, device: torch.device) -> torch.cuda.Stream:
        key = str(device)
        if key not in self._capture_streams:
            self._capture_streams[key] = torch.cuda.Stream(device=device)
        return self._capture_streams[key]

    @staticmethod
    def _sync(device: torch.device) -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    @staticmethod
    def _measure_wall_and_cuda(fn, device: torch.device) -> tuple[float, float]:
        if device.type != "cuda":
            t0 = time.perf_counter()
            fn()
            return (time.perf_counter() - t0) * 1000.0, 0.0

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

    def _capture_graph(
        self,
        model: nn.Module,
        sample_input: torch.Tensor,
    ) -> tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]:
        static_input = torch.empty_like(sample_input)
        static_input.copy_(sample_input)

        capture_stream = self._get_capture_stream(sample_input.device)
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
        scenario: Optional[ExecutionScenario] = None,
        force_recalibrate: bool = False,
    ) -> CalibrationResultV4:
        """Calibrate Normal CUDA vs CUDA Graph with consistent stream, warmup, and output cloning."""
        active_scenario: ExecutionScenario = scenario if scenario is not None else self.default_scenario
        profile = build_workload_profile_v4(
            model=model,
            sample_input=sample_input,
            expected_repetitions=expected_repetitions,
            min_improvement_pct=self.min_improvement_pct,
            noise_sigma_factor=self.noise_sigma_factor,
            clone_outputs=self.clone_outputs,
            scenario=active_scenario,
        )
        if not force_recalibrate and profile in self._cache:
            return self._cache[profile]

        device = sample_input.device
        was_training = model.training
        model.eval()

        try:
            if device.type != "cuda" or not torch.cuda.is_available():
                def run_cpu() -> None:
                    with torch.inference_mode():
                        for _ in range(expected_repetitions):
                            out = model(sample_input)
                            if self.clone_outputs:
                                _ = out.clone()

                cpu_times = [self._measure_wall_and_cuda(run_cpu, device)[0] for _ in range(3)]
                n_med = float(np.median(cpu_times))
                n_std = float(np.std(cpu_times, ddof=1)) if len(cpu_times) > 1 else 0.0
                res = CalibrationResultV4(
                    profile=profile,
                    selected_method="Normal CUDA",
                    prediction_confidence="confident_normal",
                    selection_reason="Fallback: tensor device is not CUDA.",
                    graph_capture_succeeded=False,
                    fallback_reason="Tensor device is not CUDA.",
                    normal_per_inf_wall_ms=n_med / expected_repetitions,
                    graph_replay_per_inf_wall_ms=0.0,
                    input_update_per_inf_wall_ms=0.0,
                    output_copy_per_inf_wall_ms=0.0,
                    graph_setup_wall_ms=0.0,
                    normal_per_inf_cuda_ms=0.0,
                    graph_replay_per_inf_cuda_ms=0.0,
                    input_update_per_inf_cuda_ms=0.0,
                    first_use_normal_total_ms=n_med,
                    first_use_graph_total_ms=float("inf"),
                    first_use_speedup=1.0,
                    first_use_improvement_pct=0.0,
                    first_use_noise_margin_ms=0.0,
                    cached_normal_total_ms=n_med,
                    cached_graph_total_ms=float("inf"),
                    cached_speedup=1.0,
                    cached_improvement_pct=0.0,
                    cached_noise_margin_ms=0.0,
                    normal_total_std_ms=n_std,
                    graph_setup_std_ms=0.0,
                    graph_replay_total_std_ms=0.0,
                    estimated_break_even_n=None,
                    break_even_note="Unavailable on non-CUDA device.",
                    output_validated=True,
                    warmup_iterations=self.warmup_iterations,
                    post_capture_warmup_replays=0,
                    calibration_trials=3,
                    setup_trials=0,
                )
                self._cache[profile] = res
                return res

            # 1. Warmup eager execution
            with torch.inference_mode():
                for _ in range(self.warmup_iterations):
                    model(sample_input)
            self._sync(device)

            alt_input = torch.randn_like(sample_input)

            # 2. Measure graph setup/capture cost using persistent capture stream (no gc.collect inside loop)
            graph: Optional[torch.cuda.CUDAGraph] = None
            static_input: Optional[torch.Tensor] = None
            static_output: Optional[torch.Tensor] = None
            prep_times: list[float] = []
            graph_capture_succeeded = True
            fallback_reason: Optional[str] = None

            try:
                for trial_idx in range(self.setup_trials):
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
                graph = static_input = static_output = None
                try:
                    self._sync(device)
                except Exception:  # noqa: BLE001
                    pass

            def run_normal_n() -> None:
                with torch.inference_mode():
                    for idx in range(expected_repetitions):
                        inp = sample_input if idx % 2 == 0 else alt_input
                        out = model(inp)
                        if self.clone_outputs:
                            _ = out.clone()

            if not graph_capture_succeeded or graph is None or static_input is None or static_output is None:
                normal_walls, normal_cudas = [], []
                for _ in range(self.calibration_trials):
                    nw, nc = self._measure_wall_and_cuda(run_normal_n, device)
                    normal_walls.append(nw)
                    normal_cudas.append(nc)
                n_med = float(np.median(normal_walls))
                n_std = float(np.std(normal_walls, ddof=1)) if len(normal_walls) > 1 else 0.0
                nc_med = float(np.median(normal_cudas))
                sel, conf, reason = evaluate_decision_policy(
                    normal_total_ms=n_med,
                    graph_total_ms=float("inf"),
                    noise_margin_ms=0.0,
                    min_improvement_pct=self.min_improvement_pct,
                    graph_capture_succeeded=False,
                    output_validated=True,
                    fallback_reason=fallback_reason,
                )
                res = CalibrationResultV4(
                    profile=profile,
                    selected_method=sel,
                    prediction_confidence=conf,
                    selection_reason=reason,
                    graph_capture_succeeded=False,
                    fallback_reason=fallback_reason,
                    normal_per_inf_wall_ms=n_med / expected_repetitions,
                    graph_replay_per_inf_wall_ms=0.0,
                    input_update_per_inf_wall_ms=0.0,
                    output_copy_per_inf_wall_ms=0.0,
                    graph_setup_wall_ms=0.0,
                    normal_per_inf_cuda_ms=nc_med / expected_repetitions,
                    graph_replay_per_inf_cuda_ms=0.0,
                    input_update_per_inf_cuda_ms=0.0,
                    first_use_normal_total_ms=n_med,
                    first_use_graph_total_ms=float("inf"),
                    first_use_speedup=1.0,
                    first_use_improvement_pct=0.0,
                    first_use_noise_margin_ms=0.0,
                    cached_normal_total_ms=n_med,
                    cached_graph_total_ms=float("inf"),
                    cached_speedup=1.0,
                    cached_improvement_pct=0.0,
                    cached_noise_margin_ms=0.0,
                    normal_total_std_ms=n_std,
                    graph_setup_std_ms=0.0,
                    graph_replay_total_std_ms=0.0,
                    estimated_break_even_n=None,
                    break_even_note="Graph capture failed; no break-even.",
                    output_validated=True,
                    warmup_iterations=self.warmup_iterations,
                    post_capture_warmup_replays=0,
                    calibration_trials=self.calibration_trials,
                    setup_trials=self.setup_trials,
                )
                self._cache[profile] = res
                return res

            # 3. Post-capture warmup replays (explicitly documented, excluded from timed trials)
            with torch.inference_mode():
                for _ in range(self.post_capture_warmup_replays):
                    static_input.copy_(alt_input)
                    graph.replay()
            self._sync(device)

            # 4. Output equivalence validation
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

            # 5. Timed alternating trials with symmetric output handling
            def run_graph_cached_n() -> None:
                with torch.inference_mode():
                    for idx in range(expected_repetitions):
                        inp = sample_input if idx % 2 == 0 else alt_input
                        static_input.copy_(inp)
                        graph.replay()
                        if self.clone_outputs:
                            _ = static_output.clone()

            def run_input_update_only_n() -> None:
                with torch.inference_mode():
                    for idx in range(expected_repetitions):
                        inp = sample_input if idx % 2 == 0 else alt_input
                        static_input.copy_(inp)

            def run_replay_only_n() -> None:
                with torch.inference_mode():
                    for _ in range(expected_repetitions):
                        graph.replay()

            def run_output_copy_only_n() -> None:
                with torch.inference_mode():
                    for _ in range(expected_repetitions):
                        if self.clone_outputs:
                            _ = static_output.clone()

            normal_walls, normal_cudas = [], []
            graph_walls, graph_cudas = [], []
            update_walls, update_cudas = [], []
            replay_walls, replay_cudas = [], []
            copy_walls = []

            for trial in range(1, self.calibration_trials + 1):
                jobs = [("normal", run_normal_n), ("graph", run_graph_cached_n)]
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
                cw, _ = self._measure_wall_and_cuda(run_output_copy_only_n, device)
                update_walls.append(uw)
                update_cudas.append(uc)
                replay_walls.append(rw)
                replay_cudas.append(rc)
                copy_walls.append(cw)

            c_setup = float(np.median(prep_times))
            c_setup_std = float(np.std(prep_times, ddof=1)) if len(prep_times) > 1 else 0.0

            n_total_med = float(np.median(normal_walls))
            n_total_std = float(np.std(normal_walls, ddof=1)) if len(normal_walls) > 1 else 0.0

            cached_graph_med = float(np.median(graph_walls))
            cached_graph_std = float(np.std(graph_walls, ddof=1)) if len(graph_walls) > 1 else 0.0

            first_use_graph_med = c_setup + cached_graph_med
            first_use_graph_std = math.sqrt(c_setup_std**2 + cached_graph_std**2)

            l_normal = n_total_med / expected_repetitions
            l_update = float(np.median(update_walls)) / expected_repetitions
            l_replay = float(np.median(replay_walls)) / expected_repetitions
            l_copy = float(np.median(copy_walls)) / expected_repetitions

            l_normal_cuda = float(np.median(normal_cudas)) / expected_repetitions
            l_update_cuda = float(np.median(update_cudas)) / expected_repetitions
            l_replay_cuda = float(np.median(replay_cudas)) / expected_repetitions

            break_even_n, be_note = compute_break_even_v4(
                c_setup=c_setup,
                l_normal=l_normal,
                l_replay=l_replay,
                l_update=l_update,
                l_copy=l_copy,
            )

            fu_saved = n_total_med - first_use_graph_med
            fu_imp_pct = (fu_saved / n_total_med * 100.0) if n_total_med > 0.0 else 0.0
            fu_speedup = (n_total_med / first_use_graph_med) if first_use_graph_med > 0.0 else 1.0
            fu_noise_margin = self.noise_sigma_factor * math.sqrt(n_total_std**2 + first_use_graph_std**2)

            ca_saved = n_total_med - cached_graph_med
            ca_imp_pct = (ca_saved / n_total_med * 100.0) if n_total_med > 0.0 else 0.0
            ca_speedup = (n_total_med / cached_graph_med) if cached_graph_med > 0.0 else 1.0
            ca_noise_margin = self.noise_sigma_factor * math.sqrt(n_total_std**2 + cached_graph_std**2)

            if active_scenario == "first_use":
                target_graph_ms = first_use_graph_med
                target_noise_margin = fu_noise_margin
            else:
                target_graph_ms = cached_graph_med
                target_noise_margin = ca_noise_margin

            sel, conf, reason = evaluate_decision_policy(
                normal_total_ms=n_total_med,
                graph_total_ms=target_graph_ms,
                noise_margin_ms=target_noise_margin,
                min_improvement_pct=self.min_improvement_pct,
                graph_capture_succeeded=graph_capture_succeeded,
                output_validated=output_validated,
                fallback_reason=fallback_reason,
            )

            res = CalibrationResultV4(
                profile=profile,
                selected_method=sel,
                prediction_confidence=conf,
                selection_reason=f"[{active_scenario}] {reason}",
                graph_capture_succeeded=graph_capture_succeeded,
                fallback_reason=fallback_reason,
                normal_per_inf_wall_ms=l_normal,
                graph_replay_per_inf_wall_ms=l_replay,
                input_update_per_inf_wall_ms=l_update,
                output_copy_per_inf_wall_ms=l_copy,
                graph_setup_wall_ms=c_setup,
                normal_per_inf_cuda_ms=l_normal_cuda,
                graph_replay_per_inf_cuda_ms=l_replay_cuda,
                input_update_per_inf_cuda_ms=l_update_cuda,
                first_use_normal_total_ms=n_total_med,
                first_use_graph_total_ms=first_use_graph_med,
                first_use_speedup=fu_speedup,
                first_use_improvement_pct=fu_imp_pct,
                first_use_noise_margin_ms=fu_noise_margin,
                cached_normal_total_ms=n_total_med,
                cached_graph_total_ms=cached_graph_med,
                cached_speedup=ca_speedup,
                cached_improvement_pct=ca_imp_pct,
                cached_noise_margin_ms=ca_noise_margin,
                normal_total_std_ms=n_total_std,
                graph_setup_std_ms=c_setup_std,
                graph_replay_total_std_ms=cached_graph_std,
                estimated_break_even_n=break_even_n,
                break_even_note=be_note,
                output_validated=output_validated,
                warmup_iterations=self.warmup_iterations,
                post_capture_warmup_replays=self.post_capture_warmup_replays,
                calibration_trials=self.calibration_trials,
                setup_trials=self.setup_trials,
                _graph=graph,
                _static_input=static_input,
                _static_output=static_output,
            )
            self._cache[profile] = res
            return res
        finally:
            if was_training:
                model.train()

    def execute_sequence(
        self,
        model: nn.Module,
        inputs: Sequence[torch.Tensor],
        expected_repetitions: Optional[int] = None,
        scenario: Optional[ExecutionScenario] = None,
        force_method: Optional[str] = None,
    ) -> tuple[list[torch.Tensor], CalibrationResultV4, float, float]:
        """Execute a sequence of dynamic inputs with symmetric output handling."""
        if len(inputs) == 0:
            raise ValueError("inputs sequence must not be empty")
        n_reps = int(expected_repetitions) if expected_repetitions is not None else len(inputs)
        cal = self.calibrate(model, inputs[0], expected_repetitions=n_reps, scenario=scenario)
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
                        outputs.append(cal._static_output.clone() if self.clone_outputs else cal._static_output)
                else:
                    for tensor in inputs:
                        out = model(tensor)
                        outputs.append(out.clone() if self.clone_outputs else out)

        wall_ms, cuda_ms = self._measure_wall_and_cuda(run_seq, device)
        return outputs, cal, wall_ms, cuda_ms
