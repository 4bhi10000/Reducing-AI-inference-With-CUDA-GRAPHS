"""CUDA Graph compatibility checker for arbitrary PyTorch models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn


@dataclass(frozen=True)
class CompatibilityReport:
    compatible: bool
    reason: str


class CompatibilityChecker:
    """Safely verifies whether a model and sample input can be captured as a CUDA Graph."""

    def __init__(self) -> None:
        self._streams: dict[str, torch.cuda.Stream] = {}

    def _get_stream(self, device: torch.device) -> torch.cuda.Stream:
        key = str(device)
        if key not in self._streams:
            self._streams[key] = torch.cuda.Stream(device=device)
        return self._streams[key]

    def check(self, model: nn.Module, sample_input: torch.Tensor) -> CompatibilityReport:
        if sample_input.device.type != "cuda" or not torch.cuda.is_available():
            return CompatibilityReport(False, "CUDA is unavailable or sample_input is not on a CUDA device.")

        was_training = model.training
        model.eval()
        capture_stream = self._get_stream(sample_input.device)
        static_input = torch.empty_like(sample_input)
        static_input.copy_(sample_input)
        graph = torch.cuda.CUDAGraph()
        try:
            capture_stream.wait_stream(torch.cuda.current_stream(sample_input.device))
            with torch.inference_mode():
                with torch.cuda.stream(capture_stream):
                    with torch.cuda.graph(graph, stream=capture_stream):
                        _ = model(static_input)
            torch.cuda.current_stream(sample_input.device).wait_stream(capture_stream)
            torch.cuda.synchronize(sample_input.device)
            return CompatibilityReport(True, "CUDA Graph capture succeeded.")
        except Exception as exc:  # noqa: BLE001
            try:
                graph.reset()
            except Exception:  # noqa: BLE001
                pass
            try:
                torch.cuda.synchronize(sample_input.device)
            except Exception:  # noqa: BLE001
                pass
            return CompatibilityReport(False, f"{type(exc).__name__}: {exc}")
        finally:
            if was_training:
                model.train()
