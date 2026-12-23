"""Automated tests for the generalized multi-workload adaptive CUDA framework."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine.adaptive_executor import AdaptiveExecutor
from engine.workload_registry import create_default_registry
from models.cnn import InferenceCNN
from models.mlp import InferenceMLP
from models.transformer import InferenceTransformer


class IncompatibleModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Simulated non-capturable dynamic op")
        return self.fc(x)


@pytest.mark.parametrize("workload_name", ["mlp", "cnn", "transformer"])
def test_cpu_models_and_adaptive_fallback(workload_name: str) -> None:
    registry = create_default_registry()
    entry = registry.get(workload_name)
    model = entry.model_factory()
    executor = AdaptiveExecutor(
        model=model,
        input_factory=entry.input_factory,
        device="cpu",
        warmup_iterations=1,
        calibration_trials=2,
    )
    dec = executor.select_execution(expected_replays=50, batch_size=2)
    assert dec.selected_strategy == "Normal CUDA"
    assert dec.profile.model_type == workload_name
    assert dec.profile.batch_size == 2
    assert dec.profile.expected_replays == 50
    assert dec.profile.decision_type == "cost_based_adaptive_prediction"
    if workload_name == "transformer":
        assert dec.profile.sequence_length == 64
    else:
        assert dec.profile.sequence_length is None

    out = executor.execute(entry.input_factory(2, torch.device("cpu")), expected_replays=50)
    assert out.shape == (2, 10)
    # Calling execute() without expected_replays reuses _last_expected_replays (50)
    assert executor._last_expected_replays == 50
    out_reuse = executor.execute(entry.input_factory(2, torch.device("cpu")))
    assert out_reuse.shape == (2, 10)
    assert len(executor._cache) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("workload_name", ["mlp", "cnn", "transformer"])
def test_cuda_graph_capture_replay_and_equivalence(workload_name: str) -> None:
    registry = create_default_registry()
    entry = registry.get(workload_name)
    model = entry.model_factory()
    executor = AdaptiveExecutor(
        model=model,
        input_factory=entry.input_factory,
        device="cuda",
        warmup_iterations=10,
        calibration_trials=5,
    )

    # Batch size 1, N=1 -> Normal CUDA due to setup cost
    dec_n1 = executor.select_execution(expected_replays=1, batch_size=1)
    assert dec_n1.compatible is True
    assert dec_n1.output_validated is True
    assert dec_n1.selected_strategy == "Normal CUDA"

    # Batch size 16, N=1000 -> verify execute() matches eager Normal CUDA
    dec_b16 = executor.select_execution(expected_replays=1000, batch_size=16)
    assert dec_b16.compatible is True
    assert dec_b16.output_validated is True
    x = entry.input_factory(16, torch.device("cuda"))
    out_adaptive = executor.execute(x, expected_replays=1000)
    out_normal = executor.execute(x, expected_replays=1000, force_strategy="Normal CUDA")
    torch.testing.assert_close(out_adaptive, out_normal, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_graph_capture_failure_fallback() -> None:
    model = IncompatibleModel()
    executor = AdaptiveExecutor(
        model=model,
        input_factory=lambda b, d: torch.randn(b, 64, device=d),
        device="cuda",
        warmup_iterations=2,
        calibration_trials=3,
    )
    dec = executor.select_execution(expected_replays=500, batch_size=4)
    assert dec.compatible is False
    assert dec.selected_strategy == "Normal CUDA"

    x = torch.randn(4, 64, device="cuda")
    out = executor.execute(x, expected_replays=500)
    assert out.shape == (4, 10)
