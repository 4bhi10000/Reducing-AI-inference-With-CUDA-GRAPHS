"""Registry for standard and custom GPU inference workloads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import torch
import torch.nn as nn

from models.cnn import InferenceCNN
from models.mlp import InferenceMLP
from models.transformer import InferenceTransformer


@dataclass(frozen=True)
class RegisteredWorkload:
    name: str
    model_factory: Callable[[], nn.Module]
    input_factory: Callable[[int, torch.device], torch.Tensor]


class WorkloadRegistry:
    """Stores named workload factories for MLP, CNN, Transformer, and custom models."""

    def __init__(self) -> None:
        self._workloads: dict[str, RegisteredWorkload] = {}

    def register(
        self,
        name: str,
        model_factory: Callable[[], nn.Module],
        input_factory: Callable[[int, torch.device], torch.Tensor],
    ) -> None:
        self._workloads[name.lower()] = RegisteredWorkload(
            name=name.lower(),
            model_factory=model_factory,
            input_factory=input_factory,
        )

    def get(self, name: str) -> RegisteredWorkload:
        key = name.lower()
        if key not in self._workloads:
            raise KeyError(f"Unknown workload '{name}'. Available: {list(self._workloads.keys())}")
        return self._workloads[key]

    def list_names(self) -> list[str]:
        return list(self._workloads.keys())


def create_default_registry() -> WorkloadRegistry:
    registry = WorkloadRegistry()
    registry.register(
        "mlp",
        lambda: InferenceMLP(),
        lambda b, d: torch.randn(int(b), 512, device=d, dtype=torch.float32),
    )
    registry.register(
        "cnn",
        lambda: InferenceCNN(),
        lambda b, d: torch.randn(int(b), 3, 32, 32, device=d, dtype=torch.float32),
    )
    registry.register(
        "transformer",
        lambda: InferenceTransformer(),
        lambda b, d: torch.randint(0, 1000, (int(b), 64), device=d, dtype=torch.long),
    )
    return registry
