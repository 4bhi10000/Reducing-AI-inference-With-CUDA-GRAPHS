"""Normal eager CUDA execution helper with wall-clock and CUDA-event timing."""

from __future__ import annotations

import time
import torch
import torch.nn as nn


class NormalCUDAExecutor:
    """Executes PyTorch models using standard eager CUDA (or CPU fallback)."""

    @staticmethod
    def measure_fn(fn, device: torch.device) -> tuple[float, float]:
        if device.type != "cuda" or not torch.cuda.is_available():
            t0 = time.perf_counter()
            fn()
            return (time.perf_counter() - t0) * 1000.0, 0.0

        torch.cuda.synchronize(device)
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        t0 = time.perf_counter()
        fn()
        end_ev.record()
        end_ev.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        cuda_ms = float(start_ev.elapsed_time(end_ev))
        return wall_ms, cuda_ms

    @staticmethod
    def run_once(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return model(inputs)

    @staticmethod
    def run_n(model: nn.Module, inputs: torch.Tensor, repetitions: int) -> None:
        with torch.inference_mode():
            for _ in range(repetitions):
                model(inputs)
