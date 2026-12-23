"""Generalized workload-aware AdaptiveExecutor for arbitrary PyTorch models."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional
import numpy as np
import torch
import torch.nn as nn

from engine.compatibility_checker import CompatibilityChecker
from engine.cuda_graph_executor import CUDAGraphExecutor, CapturedGraphHandle
from engine.hardware_profile import HardwareFingerprint
from engine.normal_cuda_executor import NormalCUDAExecutor
from engine.workload_profiler import WorkloadProfiler, WorkloadRecord


@dataclass(frozen=True)
class ExecutionProfileKey:
    input_shape: tuple[int, ...]
    dtype: str
    device: str
    expected_replays: int
    min_improvement_pct: float
    noise_sigma_factor: float
    hardware_fingerprint: str = ""


@dataclass
class ExecutionDecision:
    profile: WorkloadRecord
    selected_strategy: str  # "Normal CUDA" or "CUDA Graph"
    confidence: str  # "confident_graph", "confident_normal", or "uncertain"
    reason: str
    compatible: bool
    output_validated: bool
    estimated_break_even_n: Optional[float]
    predicted_speedup: float
    normal_cuda_event_ms: float
    graph_cuda_event_ms: float
    _graph_handle: Optional[CapturedGraphHandle] = field(default=None, repr=False)


class AdaptiveExecutor:
    """Workload-aware adaptive CUDA executor supporting MLP, CNN, Transformer, and custom models."""

    def __init__(
        self,
        model: nn.Module,
        input_factory: Optional[Callable[[int, torch.device], torch.Tensor]] = None,
        device: str | torch.device = "cuda",
        min_improvement_pct: float = 5.0,
        noise_sigma_factor: float = 1.0,
        warmup_iterations: int = 20,
        post_capture_warmup_replays: int = 3,
        calibration_trials: int = 7,
        rtol: float = 1e-4,
        atol: float = 1e-5,
        hardware_profile: Optional[HardwareFingerprint] = None,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            self.device = torch.device("cpu")
        self.hardware_profile = (
            hardware_profile if hardware_profile is not None else HardwareFingerprint.from_device(self.device)
        )
        self.model = model.to(self.device).eval()
        self.input_factory = input_factory
        self.min_improvement_pct = float(min_improvement_pct)
        self.noise_sigma_factor = float(noise_sigma_factor)
        self.warmup_iterations = int(warmup_iterations)
        self.calibration_trials = int(calibration_trials)
        self.rtol = float(rtol)
        self.atol = float(atol)

        self._compat = CompatibilityChecker()
        self._normal = NormalCUDAExecutor()
        self._graph_exec = CUDAGraphExecutor(post_capture_warmup_replays=post_capture_warmup_replays)
        self._cache: dict[ExecutionProfileKey, ExecutionDecision] = {}
        self._last_expected_replays: int = 100

    def clear_cache(self) -> None:
        self._cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _make_sample_input(self, batch_size: int) -> torch.Tensor:
        if self.input_factory is not None:
            return self.input_factory(batch_size, self.device)
        if hasattr(self.model, "make_input"):
            return self.model.make_input(batch_size, self.device)
        raise ValueError("Provide input_factory or a model implementing make_input(batch_size, device).")

    def select_execution(
        self,
        expected_replays: int = 100,
        batch_size: int = 1,
        sample_input: Optional[torch.Tensor] = None,
        force_recalibrate: bool = False,
    ) -> ExecutionDecision:
        """Profile, calibrate, and select Normal CUDA vs CUDA Graph for the given workload."""
        if expected_replays < 1:
            raise ValueError("expected_replays must be >= 1")
        self._last_expected_replays = int(expected_replays)
        x = sample_input.to(self.device) if sample_input is not None else self._make_sample_input(batch_size)
        key = ExecutionProfileKey(
            input_shape=tuple(int(d) for d in x.shape),
            dtype=str(x.dtype),
            device=str(x.device),
            expected_replays=int(expected_replays),
            min_improvement_pct=self.min_improvement_pct,
            noise_sigma_factor=self.noise_sigma_factor,
            hardware_fingerprint=self.hardware_profile.key(),
        )
        if not force_recalibrate and key in self._cache:
            return self._cache[key]

        # Non-CUDA fallback
        if self.device.type != "cuda" or not torch.cuda.is_available():
            t_ms, _ = self._normal.measure_fn(lambda: self._normal.run_n(self.model, x, 1), self.device)
            est_total = t_ms * expected_replays
            rec = WorkloadProfiler.create_record(
                self.model, x, expected_replays, t_ms, 0.0, 0.0, est_total, float("inf"),
                "Normal CUDA", "Fallback: CUDA unavailable or CPU device selected.",
            )
            dec = ExecutionDecision(
                profile=rec, selected_strategy="Normal CUDA", confidence="confident_normal",
                reason=rec.selection_reason, compatible=False, output_validated=True,
                estimated_break_even_n=None, predicted_speedup=1.0,
                normal_cuda_event_ms=0.0, graph_cuda_event_ms=0.0,
            )
            self._cache[key] = dec
            return dec

        # 1. Warmup
        with torch.inference_mode():
            for _ in range(self.warmup_iterations):
                self.model(x)
        torch.cuda.synchronize(self.device)

        # 2. Compatibility & graph capture
        compat = self._compat.check(self.model, x)
        handle: Optional[CapturedGraphHandle] = None
        output_validated = True
        fallback_reason = compat.reason

        if compat.compatible:
            try:
                handle = self._graph_exec.capture(self.model, x)
                ref = self._normal.run_once(self.model, x).clone()
                got = self._graph_exec.replay_once(handle, x)
                torch.cuda.synchronize(self.device)
                torch.testing.assert_close(ref, got, rtol=self.rtol, atol=self.atol)
            except Exception as exc:  # noqa: BLE001
                handle = None
                output_validated = False
                fallback_reason = f"{type(exc).__name__}: {exc}"

        # 3. Measure per-replay costs over calibration_trials (batching inner reps for stability)
        inner_reps = max(1, min(int(expected_replays), 50))
        normal_walls, normal_events = [], []
        graph_walls, graph_events = [], []

        for trial in range(1, self.calibration_trials + 1):
            if handle is None:
                nw, nc = self._normal.measure_fn(lambda: self._normal.run_n(self.model, x, inner_reps), self.device)
                normal_walls.append(nw / inner_reps)
                normal_events.append(nc / inner_reps)
            else:
                jobs = [
                    ("normal", lambda: self._normal.run_n(self.model, x, inner_reps)),
                    ("graph", lambda: self._graph_exec.replay_n(handle, inner_reps, x)),
                ]
                if trial % 2 == 0:
                    jobs.reverse()
                res_map = {name: self._normal.measure_fn(fn, self.device) for name, fn in jobs}
                normal_walls.append(res_map["normal"][0] / inner_reps)
                normal_events.append(res_map["normal"][1] / inner_reps)
                graph_walls.append(res_map["graph"][0] / inner_reps)
                graph_events.append(res_map["graph"][1] / inner_reps)

        l_normal = float(np.median(normal_walls))
        std_normal = float(np.std(normal_walls, ddof=1)) if len(normal_walls) > 1 else 0.0
        nc_med = float(np.median(normal_events))
        est_normal_total = expected_replays * l_normal

        if handle is None or not output_validated:
            reason = f"Fallback to Normal CUDA: {fallback_reason}"
            rec = WorkloadProfiler.create_record(
                self.model, x, expected_replays, l_normal, 0.0, 0.0,
                est_normal_total, float("inf"), "Normal CUDA", reason,
            )
            dec = ExecutionDecision(
                profile=rec, selected_strategy="Normal CUDA", confidence="confident_normal",
                reason=reason, compatible=False, output_validated=output_validated,
                estimated_break_even_n=None, predicted_speedup=1.0,
                normal_cuda_event_ms=nc_med, graph_cuda_event_ms=0.0,
            )
            self._cache[key] = dec
            return dec

        l_graph = float(np.median(graph_walls))
        std_graph = float(np.std(graph_walls, ddof=1)) if len(graph_walls) > 1 else 0.0
        gc_med = float(np.median(graph_events))
        c_setup = handle.capture_time_ms
        est_graph_total = c_setup + expected_replays * l_graph

        denom = l_normal - l_graph
        break_even_n = (c_setup / denom) if denom > 0.0 else None

        time_saved = est_normal_total - est_graph_total
        imp_pct = (time_saved / est_normal_total * 100.0) if est_normal_total > 0.0 else 0.0
        pred_speedup = (est_normal_total / est_graph_total) if est_graph_total > 0.0 else 1.0
        noise_margin = self.noise_sigma_factor * expected_replays * math.sqrt(std_normal**2 + std_graph**2)

        if est_graph_total >= est_normal_total:
            strategy, conf = "Normal CUDA", "confident_normal"
            reason = f"Normal CUDA is faster ({est_normal_total:.3f} ms vs {est_graph_total:.3f} ms incl. {c_setup:.2f} ms setup)."
        elif imp_pct < self.min_improvement_pct:
            strategy, conf = "Normal CUDA", "uncertain"
            reason = f"Uncertain: improvement ({imp_pct:.2f}%) < {self.min_improvement_pct:.1f}% threshold."
        elif time_saved <= noise_margin:
            strategy, conf = "Normal CUDA", "uncertain"
            reason = f"Uncertain: time saved ({time_saved:.3f} ms) <= noise margin ({noise_margin:.3f} ms)."
        else:
            strategy, conf = "CUDA Graph", "confident_graph"
            be_str = f"{break_even_n:.1f}" if break_even_n is not None else "N/A"
            reason = f"CUDA Graph reduces estimated total cost by {imp_pct:.2f}% ({pred_speedup:.2f}x, N*={be_str})."

        rec = WorkloadProfiler.create_record(
            self.model, x, expected_replays, l_normal, c_setup, l_graph,
            est_normal_total, est_graph_total, strategy, reason,
        )
        dec = ExecutionDecision(
            profile=rec, selected_strategy=strategy, confidence=conf, reason=reason,
            compatible=True, output_validated=True, estimated_break_even_n=break_even_n,
            predicted_speedup=pred_speedup, normal_cuda_event_ms=nc_med,
            graph_cuda_event_ms=gc_med, _graph_handle=handle,
        )
        self._cache[key] = dec
        return dec

    def execute(
        self,
        inputs: torch.Tensor,
        expected_replays: Optional[int] = None,
        force_strategy: Optional[str] = None,
    ) -> torch.Tensor:
        """Execute inference on `inputs` using the selected (or forced) strategy."""
        x = inputs.to(self.device)
        reps = int(expected_replays) if expected_replays is not None else self._last_expected_replays
        dec = self.select_execution(expected_replays=reps, sample_input=x)
        strategy = force_strategy if force_strategy is not None else dec.selected_strategy
        if strategy == "CUDA Graph" and dec._graph_handle is not None:
            return self._graph_exec.replay_once(dec._graph_handle, x)
        return self._normal.run_once(self.model, x).clone()
