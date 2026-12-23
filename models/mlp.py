"""Configurable MLP model matching the baseline 512->512->512->512->10 architecture."""

from typing import Sequence
import torch
import torch.nn as nn


class InferenceMLP(nn.Module):
    """Feed-forward MLP for CUDA inference and CUDA Graph benchmarking.

    Default architecture matches the Version 1 and Version 2 experiments:
    512 -> 512 (ReLU) -> 512 (ReLU) -> 512 (ReLU) -> 10.
    """

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dims: Sequence[int] = (512, 512, 512),
        output_dim: int = 10,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.output_dim = int(output_dim)

        layers: list[nn.Module] = []
        in_features = self.input_dim
        for hidden in self.hidden_dims:
            layers.append(nn.Linear(in_features, hidden))
            layers.append(nn.ReLU())
            in_features = hidden
        layers.append(nn.Linear(in_features, self.output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def config_signature(self) -> str:
        dims = [self.input_dim, *self.hidden_dims, self.output_dim]
        return "MLP:" + "->".join(str(d) for d in dims)


def describe_mlp(model: nn.Module) -> str:
    """Return a concise human-readable signature for any nn.Module."""
    if hasattr(model, "config_signature") and callable(model.config_signature):
        return str(model.config_signature())
    param_count = sum(p.numel() for p in model.parameters())
    return f"{model.__class__.__name__}(params={param_count})"
