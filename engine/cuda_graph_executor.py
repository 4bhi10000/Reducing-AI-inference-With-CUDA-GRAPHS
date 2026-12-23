"""CUDA Graph capture and replay executor for fixed-shape CUDA-resident tensors."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn


@dataclass
class CapturedGraphHandle:
    graph: torch.cuda.CUDAGraph
    static_input: torch.Tensor
    static_output: torch.Tensor
    capture_time_ms: float


class CUDAGraphExecutor:
    """Captures and replays CUDA Graphs on a persistent side stream."""

    def __init__(self, post_capture_warmup_replays: int = 3) -> None:
        self.post_capture_warmup_replays = int(post_capture_warmup_replays)
        self._streams: dict[str, torch.cuda.Stream] = {}

    def _get_stream(self, device: torch.device) -> torch.cuda.Stream:
        key = str(device)
        if key not in self._streams:
            self._streams[key] = torch.cuda.Stream(device=device)
        return self._streams[key]

    def capture(self, model: nn.Module, sample_input: torch.Tensor) -> CapturedGraphHandle:
        if sample_input.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("CUDA Graph capture requires a CUDA device and CUDA tensor.")

        device = sample_input.device
        capture_stream = self._get_stream(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        static_input = torch.empty_like(sample_input)
        static_input.copy_(sample_input)
        graph = torch.cuda.CUDAGraph()

        try:
            capture_stream.wait_stream(torch.cuda.current_stream(device))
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

        torch.cuda.current_stream(device).wait_stream(capture_stream)
        graph.replay()
        torch.cuda.synchronize(device)
        capture_ms = (time.perf_counter() - t0) * 1000.0

        with torch.inference_mode():
            for _ in range(self.post_capture_warmup_replays):
                graph.replay()
        torch.cuda.synchronize(device)

        return CapturedGraphHandle(
            graph=graph,
            static_input=static_input,
            static_output=static_output,
            capture_time_ms=capture_ms,
        )

    @staticmethod
    def replay_once(handle: CapturedGraphHandle, new_input: Optional[torch.Tensor] = None) -> torch.Tensor:
        with torch.inference_mode():
            if new_input is not None:
                handle.static_input.copy_(new_input)
            handle.graph.replay()
            return handle.static_output.clone()

    @staticmethod
    def replay_n(
        handle: CapturedGraphHandle,
        repetitions: int,
        new_input: Optional[torch.Tensor] = None,
    ) -> None:
        with torch.inference_mode():
            for _ in range(repetitions):
                if new_input is not None:
                    handle.static_input.copy_(new_input)
                handle.graph.replay()
