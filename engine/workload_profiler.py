"""Lightweight workload profiler recording model, tensor, and cost-model metadata."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Optional
import torch
import torch.nn as nn

from models.base import count_parameters, infer_model_type, infer_sequence_length
from models.mlp import describe_mlp


@dataclass
class WorkloadRecord:
    model_name: str
    model_type: str
    input_dimensions: tuple[int, ...]
    batch_size: int
    sequence_length: Optional[int]
    dtype: str
    parameter_count: int
    expected_replays: int
    normal_cuda_per_replay_ms: float
    graph_capture_ms: float
    graph_replay_per_replay_ms: float
    estimated_normal_total_ms: float
    estimated_graph_total_ms: float
    selected_strategy: str
    selection_reason: str
    decision_type: str  # Explicitly "cost_based_adaptive_prediction" (not an ML model)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class WorkloadProfiler:
    """Profiles a workload without introducing expensive per-op tracing overhead."""

    @staticmethod
    def create_record(
        model: nn.Module,
        sample_input: torch.Tensor,
        expected_replays: int,
        normal_cuda_per_replay_ms: float,
        graph_capture_ms: float,
        graph_replay_per_replay_ms: float,
        estimated_normal_total_ms: float,
        estimated_graph_total_ms: float,
        selected_strategy: str,
        selection_reason: str,
    ) -> WorkloadRecord:
        dims = tuple(int(d) for d in sample_input.shape)
        batch_size = dims[0] if len(dims) >= 1 else 1
        return WorkloadRecord(
            model_name=describe_mlp(model),
            model_type=infer_model_type(model),
            input_dimensions=dims,
            batch_size=batch_size,
            sequence_length=infer_sequence_length(model, sample_input),
            dtype=str(sample_input.dtype),
            parameter_count=count_parameters(model),
            expected_replays=int(expected_replays),
            normal_cuda_per_replay_ms=float(normal_cuda_per_replay_ms),
            graph_capture_ms=float(graph_capture_ms),
            graph_replay_per_replay_ms=float(graph_replay_per_replay_ms),
            estimated_normal_total_ms=float(estimated_normal_total_ms),
            estimated_graph_total_ms=float(estimated_graph_total_ms),
            selected_strategy=selected_strategy,
            selection_reason=selection_reason,
            decision_type="cost_based_adaptive_prediction",
        )
