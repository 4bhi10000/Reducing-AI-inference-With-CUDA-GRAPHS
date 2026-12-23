"""CPU-only unit tests for engine/v5/decision_engine.py."""

from __future__ import annotations

import math

import pytest

from engine.v5.contracts import (
    COMPONENT_GRAPH,
    COMPONENT_NORMAL,
    COMPONENT_SETUP,
    ConfidenceAssessment,
    LatencyPrediction,
    PredictionInterval,
)
from engine.v5.decision_engine import decide_execution
from tests.v5.helpers import make_mlp_descriptor


def _high_conf() -> ConfidenceAssessment:
    return ConfidenceAssessment(
        level="HIGH",
        hardware_match_status="EXACT_NATIVE",
        is_cross_gpu_transfer=False,
        has_sufficient_residuals=True,
        all_intervals_valid=True,
        architecture_matched=True,
        batch_in_calibrated_range=True,
        blocking_reasons=(),
    )


def _make_pred_and_ivs(ln_lo: float, ln_hi: float, lg_lo: float, lg_hi: float, cs_lo: float, cs_hi: float, n: int = 100):
    ln = (ln_lo + ln_hi) / 2.0
    lg = (lg_lo + lg_hi) / 2.0
    cs = (cs_lo + cs_hi) / 2.0
    pred = LatencyPrediction(
        l_normal_ms=ln,
        l_graph_ms=lg,
        c_setup_ms=cs,
        expected_replays=n,
        t_normal_point_ms=n * ln,
        t_graph_point_ms=cs + n * lg,
        match_level="exact",
        residual_group_key="k",
        anchor_batches_used=(16,),
        extrapolated=False,
        is_unseen_architecture=False,
    )
    ivs = {
        COMPONENT_NORMAL: PredictionInterval(COMPONENT_NORMAL, ln, ln_lo, ln_hi, 1.0, 30, True),
        COMPONENT_GRAPH: PredictionInterval(COMPONENT_GRAPH, lg, lg_lo, lg_hi, 1.0, 30, True),
        COMPONENT_SETUP: PredictionInterval(COMPONENT_SETUP, cs, cs_lo, cs_hi, 1.0, 30, True),
    }
    return pred, ivs


def test_graph_selected_when_high_and_inequality_passes() -> None:
    pred, ivs = _make_pred_and_ivs(1.0, 1.1, 0.1, 0.2, 2.0, 2.5, n=100)
    # T_normal_lower = 100.0, M = 5.0, T_graph_upper = 2.5 + 20.0 = 22.5 -> 27.5 < 100.0
    dec = decide_execution(make_mlp_descriptor(expected_replays=100), pred, ivs, _high_conf(), expected_replays=100)
    assert dec.selected_strategy == "CUDA Graph"
    assert dec.reason_code == "GRAPH_HIGH_CONF_DOMINATES"
    assert dec.decision_category == "graph_selected"
    assert math.isclose(dec.t_normal_lower_ms, 100.0)
    assert math.isclose(dec.safety_margin_ms, 5.0)
    assert math.isclose(dec.t_graph_upper_ms, 22.5)
    assert dec.conservative_inequality_passed is True


def test_strict_inequality_boundary_selects_normal() -> None:
    # Exact tie: T_normal_lower = 100.0, M = 5.0, T_graph_upper = 95.0 -> 95 + 5 == 100 (NOT <)
    pred, ivs = _make_pred_and_ivs(1.0, 1.0, 0.90, 0.90, 5.0, 5.0, n=100)
    dec = decide_execution(make_mlp_descriptor(expected_replays=100), pred, ivs, _high_conf(), expected_replays=100)
    assert dec.selected_strategy == "Normal CUDA"
    assert dec.reason_code == "NORMAL_BELOW_SAFETY_MARGIN"
    assert dec.decision_category == "cost_based_normal"
    assert dec.conservative_inequality_passed is False


def test_medium_and_low_confidence_never_select_graph() -> None:
    pred, ivs = _make_pred_and_ivs(1.0, 1.0, 0.05, 0.05, 1.0, 1.0, n=100)
    med = ConfidenceAssessment("MEDIUM", "CROSS_GPU_TRANSFER", True, True, True, True, True, ("TRANSFERRED_PROFILE_CAP",))
    dec_m = decide_execution(make_mlp_descriptor(), pred, ivs, med, expected_replays=100)
    assert dec_m.selected_strategy == "Normal CUDA"
    assert dec_m.reason_code == "TRANSFERRED_PROFILE_CAP"
    assert dec_m.decision_category == "uncertainty_fallback"

    low = ConfidenceAssessment("LOW", "EXACT_NATIVE", False, False, False, True, True, ("INSUFFICIENT_CALIBRATION",))
    dec_l = decide_execution(make_mlp_descriptor(), pred, ivs, low, expected_replays=100)
    assert dec_l.selected_strategy == "Normal CUDA"
    assert dec_l.reason_code == "INSUFFICIENT_CALIBRATION"
    assert dec_l.decision_category == "uncertainty_fallback"


def test_cost_based_normal_when_point_graph_slower() -> None:
    pred, ivs = _make_pred_and_ivs(0.5, 0.5, 0.8, 0.8, 5.0, 5.0, n=10)
    dec = decide_execution(make_mlp_descriptor(expected_replays=10), pred, ivs, _high_conf(), expected_replays=10)
    assert dec.selected_strategy == "Normal CUDA"
    assert dec.reason_code == "NORMAL_COST_FASTER"
    assert dec.decision_category == "cost_based_normal"


@pytest.mark.parametrize("bad_n", [0, -5, True, 1.5])
def test_invalid_expected_replays_raises(bad_n) -> None:
    pred, ivs = _make_pred_and_ivs(1.0, 1.0, 0.1, 0.1, 2.0, 2.0, n=10)
    with pytest.raises(ValueError, match="expected_replays"):
        decide_execution(make_mlp_descriptor(), pred, ivs, _high_conf(), expected_replays=bad_n)


def test_invalid_interval_costs_fallback_to_normal() -> None:
    pred, ivs = _make_pred_and_ivs(1.0, 1.0, 0.1, 0.1, 2.0, 2.0, n=100)
    ivs[COMPONENT_SETUP] = PredictionInterval(COMPONENT_SETUP, 2.0, None, None, None, 30, False, "INVALID_INTERVAL")
    dec = decide_execution(make_mlp_descriptor(), pred, ivs, _high_conf(), expected_replays=100)
    assert dec.selected_strategy == "Normal CUDA"
    assert dec.reason_code == "INVALID_INTERVAL"
    assert dec.decision_category == "safety_fallback"
