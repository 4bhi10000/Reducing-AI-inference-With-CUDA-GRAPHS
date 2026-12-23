"""Common model metadata interface for the generalized adaptive CUDA framework."""

from __future__ import annotations

from typing import Callable, Optional
import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> int:
    """Return total number of parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters())


def infer_model_type(model: nn.Module) -> str:
    """Infer workload family ('mlp', 'cnn', 'transformer', or class name)."""
    if hasattr(model, "model_type"):
        return str(getattr(model, "model_type"))
    name = model.__class__.__name__.lower()
    if "mlp" in name:
        return "mlp"
    if "cnn" in name or "conv" in name:
        return "cnn"
    if "transformer" in name:
        return "transformer"
    return model.__class__.__name__


def infer_sequence_length(model: nn.Module, sample_input: torch.Tensor) -> Optional[int]:
    """Return sequence length for sequence models when applicable, else None."""
    if hasattr(model, "seq_len"):
        return int(getattr(model, "seq_len"))
    if infer_model_type(model) == "transformer" and sample_input.ndim >= 2:
        return int(sample_input.shape[1])
    return None


InputFactory = Callable[[int, torch.device], torch.Tensor]
