"""Automated tests for InferenceMLP and numerical equivalence."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from models.mlp import InferenceMLP, describe_mlp


def test_mlp_architecture_and_cpu_forward() -> None:
    model = InferenceMLP().eval()
    assert model.config_signature() == "MLP:512->512->512->512->10"
    assert describe_mlp(model) == "MLP:512->512->512->512->10"

    x = torch.randn(4, 512)
    with torch.inference_mode():
        out = model(x)
    assert out.shape == (4, 10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_available_and_graph_equivalence() -> None:
    device = torch.device("cuda")
    model = InferenceMLP().to(device).eval()

    x1 = torch.randn(16, 512, device=device)
    x2 = torch.randn(16, 512, device=device)

    static_input = torch.empty_like(x1)
    static_input.copy_(x1)

    # Warmup
    with torch.inference_mode():
        for _ in range(5):
            model(static_input)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode():
        with torch.cuda.graph(graph):
            static_output = model(static_input)

    # Dynamic input update to x2
    static_input.copy_(x2)
    graph.replay()
    torch.cuda.synchronize()

    with torch.inference_mode():
        expected_x2 = model(x2)
        expected_x1 = model(x1)

    torch.testing.assert_close(static_output, expected_x2, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(static_output, expected_x1, rtol=1e-4, atol=1e-5)
