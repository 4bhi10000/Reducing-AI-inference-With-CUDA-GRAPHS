"""Automated tests for AdaptiveCUDAExecutor and dashboard data loading."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from dashboard.data_loader import load_v1_bundle, load_v2_bundle, load_v3_bundle, safe_read_csv
from models.mlp import InferenceMLP
from scripts.adaptive_executor import (
    AdaptiveCUDAExecutor,
    build_workload_profile,
    compute_break_even,
)


class DynamicControlFlowModel(nn.Module):
    """Model that is incompatible with CUDA Graph capture."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(512, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Simulated non-capturable dynamic control flow")
        return self.linear(x)


def test_break_even_math() -> None:
    assert compute_break_even(4.0, 0.7, 0.05, 0.05) == pytest.approx(4.0 / 0.6)
    assert compute_break_even(4.0, 0.5, 0.4, 0.2) is None
    assert compute_break_even(4.0, 0.5, 0.5, 0.0) is None


def test_workload_profile_distinct_keys() -> None:
    model = InferenceMLP().eval()
    x1 = torch.randn(1, 512)
    x16 = torch.randn(16, 512)

    p1 = build_workload_profile(model, x1, expected_repetitions=10)
    p2 = build_workload_profile(model, x16, expected_repetitions=10)
    p3 = build_workload_profile(model, x1, expected_repetitions=100)

    assert p1 != p2
    assert p1 != p3
    assert len({p1, p2, p3}) == 3


def test_cpu_fallback_and_caching() -> None:
    model = InferenceMLP().eval()
    x = torch.randn(4, 512)
    executor = AdaptiveCUDAExecutor(warmup_iterations=2, calibration_trials=3, setup_trials=2)

    res1 = executor.calibrate(model, x, expected_repetitions=5)
    assert res1.selected_method == "Normal CUDA"
    assert res1.graph_capture_succeeded is False
    assert len(executor.get_cached_profiles()) == 1

    # Second call hits cache
    res2 = executor.calibrate(model, x, expected_repetitions=5)
    assert res2 is res1

    out, cal = executor.execute_single(model, x, expected_repetitions=5)
    assert out.shape == (4, 10)
    assert cal is res1


def test_dashboard_csv_loader_handles_missing_and_existing() -> None:
    missing = safe_read_csv(BASE_DIR / "results" / "nonexistent_file_xyz.csv")
    assert missing is None

    v2 = load_v2_bundle()
    assert v2["results"] is not None
    assert not v2["results"].empty

    v1 = load_v1_bundle()
    assert v1["summary"] is not None

    v3 = load_v3_bundle()
    assert isinstance(v3, dict)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_adaptive_selection_and_caching() -> None:
    device = torch.device("cuda")
    model = InferenceMLP().to(device).eval()
    executor = AdaptiveCUDAExecutor(
        min_improvement_pct=5.0,
        warmup_iterations=10,
        calibration_trials=5,
        setup_trials=3,
    )

    x_b1 = torch.randn(1, 512, device=device)

    # At N=1, graph setup overhead dominates so Normal CUDA must be selected
    cal_n1 = executor.calibrate(model, x_b1, expected_repetitions=1)
    assert cal_n1.graph_capture_succeeded is True
    assert cal_n1.output_validated is True
    assert cal_n1.selected_method == "Normal CUDA"

    # At N=1000 for batch=1, CUDA Graph should win comfortably
    cal_n1000 = executor.calibrate(model, x_b1, expected_repetitions=1000)
    assert cal_n1000.graph_capture_succeeded is True
    assert cal_n1000.selected_method == "CUDA Graph"
    assert cal_n1000.speedup > 1.05

    # Decision caching check
    assert executor.calibrate(model, x_b1, expected_repetitions=1000) is cal_n1000
    assert len(executor.get_cached_profiles()) == 2

    # Dynamic input execution equivalence
    new_x = torch.randn(1, 512, device=device)
    graph_out, _ = executor.execute_single(model, new_x, expected_repetitions=1000)
    with torch.inference_mode():
        eager_out = model(new_x)
    torch.testing.assert_close(graph_out, eager_out, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_graph_capture_failure_fallback() -> None:
    device = torch.device("cuda")
    bad_model = DynamicControlFlowModel().to(device).eval()
    x = torch.randn(4, 512, device=device)

    executor = AdaptiveCUDAExecutor(warmup_iterations=2, calibration_trials=3, setup_trials=2)
    cal = executor.calibrate(bad_model, x, expected_repetitions=50)

    assert cal.graph_capture_succeeded is False
    assert cal.fallback_reason is not None
    assert cal.selected_method == "Normal CUDA"

    out, _ = executor.execute_single(bad_model, x, expected_repetitions=50)
    with torch.inference_mode():
        expected = bad_model(x)
    torch.testing.assert_close(out, expected)
