"""Automated tests for AdaptiveCUDAExecutorV4."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from models.mlp import InferenceMLP
from scripts.adaptive_executor_v4 import (
    AdaptiveCUDAExecutorV4,
    build_workload_profile_v4,
    compute_break_even_v4,
    evaluate_decision_policy,
)


def test_v4_break_even_positive_and_non_positive() -> None:
    n_star, note = compute_break_even_v4(4.0, 0.7, 0.05, 0.05, 0.02)
    assert n_star == pytest.approx(4.0 / 0.58)
    assert "Valid" in note

    n_zero, note_zero = compute_break_even_v4(4.0, 0.5, 0.4, 0.1, 0.0)
    assert n_zero is None
    assert "No break-even" in note_zero

    n_neg, note_neg = compute_break_even_v4(4.0, 0.5, 0.4, 0.2, 0.05)
    assert n_neg is None
    assert "No break-even" in note_neg


def test_v4_uncertain_scheduler_decisions() -> None:
    # Below threshold -> uncertain, conservative Normal CUDA
    sel1, conf1, reason1 = evaluate_decision_policy(
        normal_total_ms=10.0,
        graph_total_ms=9.7,  # 3% improvement < 5%
        noise_margin_ms=0.1,
        min_improvement_pct=5.0,
        graph_capture_succeeded=True,
        output_validated=True,
    )
    assert sel1 == "Normal CUDA"
    assert conf1 == "uncertain"
    assert "Uncertain" in reason1

    # Within noise margin -> uncertain, conservative Normal CUDA
    sel2, conf2, reason2 = evaluate_decision_policy(
        normal_total_ms=10.0,
        graph_total_ms=8.5,  # 15% improvement, but saved 1.5 <= noise 2.0
        noise_margin_ms=2.0,
        min_improvement_pct=5.0,
        graph_capture_succeeded=True,
        output_validated=True,
    )
    assert sel2 == "Normal CUDA"
    assert conf2 == "uncertain"
    assert "noise" in reason2.lower()

    # Confident graph
    sel3, conf3, _ = evaluate_decision_policy(
        normal_total_ms=50.0,
        graph_total_ms=10.0,
        noise_margin_ms=2.0,
        min_improvement_pct=5.0,
        graph_capture_succeeded=True,
        output_validated=True,
    )
    assert sel3 == "CUDA Graph"
    assert conf3 == "confident_graph"

    # Confident normal
    sel4, conf4, _ = evaluate_decision_policy(
        normal_total_ms=1.0,
        graph_total_ms=4.0,
        noise_margin_ms=0.2,
        min_improvement_pct=5.0,
        graph_capture_succeeded=True,
        output_validated=True,
    )
    assert sel4 == "Normal CUDA"
    assert conf4 == "confident_normal"


def test_v4_cache_invalidation_on_threshold_and_noise_change() -> None:
    model = InferenceMLP().eval()
    x = torch.randn(4, 512)
    executor = AdaptiveCUDAExecutorV4(
        min_improvement_pct=5.0,
        noise_sigma_factor=1.0,
        warmup_iterations=2,
        calibration_trials=3,
        setup_trials=2,
    )

    res1 = executor.calibrate(model, x, expected_repetitions=10, scenario="first_use")
    assert len(executor.get_cached_profiles()) == 1

    # Changing threshold must NOT reuse res1
    executor.min_improvement_pct = 15.0
    res2 = executor.calibrate(model, x, expected_repetitions=10, scenario="first_use")
    assert res2 is not res1
    assert len(executor.get_cached_profiles()) == 2

    # Changing noise_sigma_factor must NOT reuse res1 or res2
    executor.noise_sigma_factor = 2.0
    res3 = executor.calibrate(model, x, expected_repetitions=10, scenario="first_use")
    assert res3 is not res2
    assert len(executor.get_cached_profiles()) == 3

    # Changing scenario must NOT reuse
    res4 = executor.calibrate(model, x, expected_repetitions=10, scenario="cached")
    assert res4 is not res3
    assert len(executor.get_cached_profiles()) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_v4_cuda_equivalence_dynamic_replay_and_first_use_vs_cached() -> None:
    device = torch.device("cuda")
    model = InferenceMLP().to(device).eval()
    executor = AdaptiveCUDAExecutorV4(
        min_improvement_pct=5.0,
        warmup_iterations=10,
        post_capture_warmup_replays=2,
        calibration_trials=5,
        setup_trials=3,
        clone_outputs=True,
    )

    x_sample = torch.randn(1, 512, device=device)
    cal_fu = executor.calibrate(model, x_sample, expected_repetitions=100, scenario="first_use")
    cal_ca = executor.calibrate(model, x_sample, expected_repetitions=100, scenario="cached")

    assert cal_fu.graph_capture_succeeded is True
    assert cal_fu.output_validated is True
    # First-use total must include setup cost, cached total must exclude it
    assert cal_fu.first_use_graph_total_ms > cal_ca.cached_graph_total_ms
    assert cal_fu.first_use_graph_total_ms == pytest.approx(
        cal_fu.graph_setup_wall_ms + cal_fu.cached_graph_total_ms, rel=0.15
    )

    # Dynamic replay with distinct inputs + symmetric output cloning
    inputs = [torch.randn(1, 512, device=device) for _ in range(5)]
    graph_outs, _, _, _ = executor.execute_sequence(
        model, inputs, expected_repetitions=100, scenario="cached", force_method="CUDA Graph"
    )
    normal_outs, _, _, _ = executor.execute_sequence(
        model, inputs, expected_repetitions=100, scenario="cached", force_method="Normal CUDA"
    )
    assert len(graph_outs) == 5 and len(normal_outs) == 5
    # Verify outputs are distinct (not overwritten by last replay)
    assert not torch.allclose(graph_outs[0], graph_outs[1])
    for g_out, n_out in zip(graph_outs, normal_outs):
        torch.testing.assert_close(g_out, n_out, rtol=1e-4, atol=1e-5)
