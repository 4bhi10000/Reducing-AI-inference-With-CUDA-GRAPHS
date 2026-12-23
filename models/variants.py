"""Diverse architecture variants within MLP, CNN, and Transformer families."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import torch
import torch.nn as nn

from models.cnn import InferenceCNN
from models.mlp import InferenceMLP
from models.transformer import InferenceTransformer


@dataclass(frozen=True)
class ArchitectureVariant:
    variant_name: str
    family: str
    group: str  # "baseline" or "new_architecture"
    model_factory: Callable[[], nn.Module]
    input_factory: Callable[[int, torch.device], torch.Tensor]
    description: str


def get_extended_variants() -> list[ArchitectureVariant]:
    return [
        # MLP family
        ArchitectureVariant(
            variant_name="mlp_baseline",
            family="mlp",
            group="baseline",
            model_factory=lambda: InferenceMLP(512, (512, 512, 512), 10),
            input_factory=lambda b, d: torch.randn(b, 512, device=d, dtype=torch.float32),
            description="MLP 512->512(x3)->10",
        ),
        ArchitectureVariant(
            variant_name="mlp_deep",
            family="mlp",
            group="new_architecture",
            model_factory=lambda: InferenceMLP(512, (512, 512, 512, 512, 512, 512), 10),
            input_factory=lambda b, d: torch.randn(b, 512, device=d, dtype=torch.float32),
            description="Deeper MLP 512->512(x6)->10",
        ),
        ArchitectureVariant(
            variant_name="mlp_wide",
            family="mlp",
            group="new_architecture",
            model_factory=lambda: InferenceMLP(1024, (1024, 1024, 1024), 10),
            input_factory=lambda b, d: torch.randn(b, 1024, device=d, dtype=torch.float32),
            description="Wider MLP 1024->1024(x3)->10",
        ),
        # CNN family
        ArchitectureVariant(
            variant_name="cnn_baseline",
            family="cnn",
            group="baseline",
            model_factory=lambda: InferenceCNN(in_channels=3, image_size=32, num_classes=10, base_channels=32),
            input_factory=lambda b, d: torch.randn(b, 3, 32, 32, device=d, dtype=torch.float32),
            description="CNN 3x32x32, C=32",
        ),
        ArchitectureVariant(
            variant_name="cnn_deep_channels",
            family="cnn",
            group="new_architecture",
            model_factory=lambda: InferenceCNN(in_channels=3, image_size=32, num_classes=10, base_channels=64),
            input_factory=lambda b, d: torch.randn(b, 3, 32, 32, device=d, dtype=torch.float32),
            description="CNN 3x32x32, C=64 (2x channels)",
        ),
        ArchitectureVariant(
            variant_name="cnn_highres",
            family="cnn",
            group="new_architecture",
            model_factory=lambda: InferenceCNN(in_channels=3, image_size=64, num_classes=10, base_channels=32),
            input_factory=lambda b, d: torch.randn(b, 3, 64, 64, device=d, dtype=torch.float32),
            description="CNN 3x64x64, C=32 (4x pixels)",
        ),
        # Transformer family
        ArchitectureVariant(
            variant_name="transformer_baseline",
            family="transformer",
            group="baseline",
            model_factory=lambda: InferenceTransformer(seq_len=64, d_model=128, nhead=4, num_layers=2, dim_feedforward=256),
            input_factory=lambda b, d: torch.randint(0, 1000, (b, 64), device=d, dtype=torch.long),
            description="Transformer L2 D128 H4 S64",
        ),
        ArchitectureVariant(
            variant_name="transformer_short_seq",
            family="transformer",
            group="new_architecture",
            model_factory=lambda: InferenceTransformer(seq_len=32, d_model=128, nhead=4, num_layers=2, dim_feedforward=256),
            input_factory=lambda b, d: torch.randint(0, 1000, (b, 32), device=d, dtype=torch.long),
            description="Transformer L2 D128 H4 S32",
        ),
        ArchitectureVariant(
            variant_name="transformer_long_seq",
            family="transformer",
            group="new_architecture",
            model_factory=lambda: InferenceTransformer(seq_len=128, d_model=128, nhead=4, num_layers=2, dim_feedforward=256),
            input_factory=lambda b, d: torch.randint(0, 1000, (b, 128), device=d, dtype=torch.long),
            description="Transformer L2 D128 H4 S128",
        ),
        ArchitectureVariant(
            variant_name="transformer_wide",
            family="transformer",
            group="new_architecture",
            model_factory=lambda: InferenceTransformer(seq_len=64, d_model=192, nhead=6, num_layers=3, dim_feedforward=384),
            input_factory=lambda b, d: torch.randint(0, 1000, (b, 64), device=d, dtype=torch.long),
            description="Transformer L3 D192 H6 S64",
        ),
    ]
