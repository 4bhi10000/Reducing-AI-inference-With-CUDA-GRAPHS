"""CPU-only unit tests for engine/v5/uncertainty_estimator.py."""

from __future__ import annotations

import math

import pytest

from engine.v5.contracts import COMPONENT_GRAPH, COMPONENT_NORMAL, COMPONENT_SETUP
from engine.v5.uncertainty_estimator import (
    build_residual_distribution_from_logs,
    build_residual_distribution_from_pairs,
    compute_log_residual,
    compute_split_conformal_rank,
    estimate_interval,
)


def test_compute_log_residual_exact_values() -> None:
    assert math.isclose(compute_log_residual(2.0, 1.0), math.log(2.0), rel_tol=0, abs_tol=1e-12)
    assert math.isclose(compute_log_residual(1.0, 1.0), 0.0, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(compute_log_residual(0.5, 1.0), math.log(0.5), rel_tol=0, abs_tol=1e-12)


@pytest.mark.parametrize("bad_actual,bad_pred", [(0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, -2.0), (math.nan, 1.0), (1.0, math.inf)])
def test_non_positive_and_non_finite_values_rejected(bad_actual: float, bad_pred: float) -> None:
    with pytest.raises(ValueError):
        compute_log_residual(bad_actual, bad_pred)


def test_split_conformal_rank_and_n30_uses_index_27() -> None:
    assert compute_split_conformal_rank(30, 0.90) == 28
    # Unsorted distinct absolute log residuals: 0.01, 0.02, ..., 0.30
    logs = [((i + 1) * 0.01) * (-1.0 if i % 2 else 1.0) for i in range(30)]
    logs.reverse()
    dist = build_residual_distribution_from_logs(COMPONENT_NORMAL, "g", "p", logs, n_min=30)
    assert dist.n_observations == 30
    assert dist.conformal_rank_k == 28
    sorted_abs = sorted(abs(x) for x in logs)
    assert math.isclose(dist.q_abs_log, sorted_abs[27], rel_tol=0, abs_tol=1e-12)  # 0.28
    assert math.isclose(dist.expansion_factor, math.exp(sorted_abs[27]), rel_tol=0, abs_tol=1e-12)
    assert dist.is_sufficient is True
    assert dist.marginal_coverage_only is True
    assert dist.empirically_bounded_only is True


def test_k_greater_than_n_returns_invalid_without_clamping() -> None:
    # For n = 8, ceil(9 * 0.90) = 9 > 8
    logs = [0.05] * 8
    dist = build_residual_distribution_from_logs(COMPONENT_NORMAL, "g", "p", logs, n_min=30)
    assert dist.conformal_rank_k == 9
    assert dist.q_abs_log is None
    assert dist.expansion_factor is None
    assert dist.is_sufficient is False
    iv = estimate_interval(COMPONENT_NORMAL, 1.0, dist, n_min=30)
    assert iv.valid is False
    assert iv.lower_ms is None and iv.upper_ms is None and iv.expansion_factor is None
    assert iv.invalid_reason == "INVALID_INTERVAL"


def test_insufficient_n29_returns_no_interval() -> None:
    logs = [0.02] * 29
    dist = build_residual_distribution_from_logs(COMPONENT_GRAPH, "g", "p", logs, n_min=30)
    assert dist.conformal_rank_k == 27  # k <= n, yet n < N_MIN=30
    assert dist.is_sufficient is False
    iv = estimate_interval(COMPONENT_GRAPH, 0.5, dist, n_min=30)
    assert iv.valid is False
    assert iv.lower_ms is None and iv.upper_ms is None
    assert iv.invalid_reason == "INSUFFICIENT_CALIBRATION"


def test_interval_expansion_and_separate_components() -> None:
    norm_pairs = [(1.0 * math.exp(0.10), 1.0)] * 30
    graph_pairs = [(1.0 * math.exp(0.20), 1.0)] * 30
    setup_pairs = [(1.0 * math.exp(0.30), 1.0)] * 30
    d_n = build_residual_distribution_from_pairs(COMPONENT_NORMAL, "g", "p", norm_pairs)
    d_g = build_residual_distribution_from_pairs(COMPONENT_GRAPH, "g", "p", graph_pairs)
    d_s = build_residual_distribution_from_pairs(COMPONENT_SETUP, "g", "p", setup_pairs)

    iv_n = estimate_interval(COMPONENT_NORMAL, 2.0, d_n)
    iv_g = estimate_interval(COMPONENT_GRAPH, 2.0, d_g)
    iv_s = estimate_interval(COMPONENT_SETUP, 2.0, d_s)
    assert iv_n.valid and iv_g.valid and iv_s.valid
    assert math.isclose(iv_n.lower_ms, 2.0 / math.exp(0.10), rel_tol=1e-12)
    assert math.isclose(iv_n.upper_ms, 2.0 * math.exp(0.10), rel_tol=1e-12)
    assert iv_n.expansion_factor < iv_g.expansion_factor < iv_s.expansion_factor


def test_estimate_interval_rejects_invalid_point_latency() -> None:
    d_n = build_residual_distribution_from_logs(COMPONENT_NORMAL, "g", "p", [0.05] * 30)
    for bad in (0.0, -0.5, math.nan, math.inf):
        iv = estimate_interval(COMPONENT_NORMAL, bad, d_n)
        assert iv.valid is False
        assert iv.invalid_reason == "INVALID_LATENCY"
