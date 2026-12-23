"""CPU-only unit tests for engine/v5/confidence_estimator.py."""

from __future__ import annotations

from engine.v5.calibration_manager import parse_v2_profile
from engine.v5.confidence_estimator import assess_confidence
from engine.v5.contracts import COMPONENT_GRAPH, COMPONENT_NORMAL, COMPONENT_SETUP
from engine.v5.hardware_matcher import match_hardware
from engine.v5.latency_predictor import predict_latency
from engine.v5.uncertainty_estimator import estimate_interval
from tests.v5.helpers import make_mlp_descriptor, make_rtx2050_hw, make_rtx5060ti_hw, make_v2_profile_dict


def _build_bundle(n_res: int = 30, batch: int = 16, include_interp: bool = False):
    hw = make_rtx5060ti_hw()
    prof = parse_v2_profile(make_v2_profile_dict(hw=hw, n_residuals=n_res, include_interp_group=include_interp))
    desc = make_mlp_descriptor(batch_size=batch)
    pred = predict_latency(desc, prof)
    assert pred is not None
    res_group = prof.residual_distributions.get(pred.residual_group_key) if pred.residual_group_key else None
    intervals = {
        COMPONENT_NORMAL: estimate_interval(COMPONENT_NORMAL, pred.l_normal_ms, res_group.get(COMPONENT_NORMAL) if res_group else None),
        COMPONENT_GRAPH: estimate_interval(COMPONENT_GRAPH, pred.l_graph_ms, res_group.get(COMPONENT_GRAPH) if res_group else None),
        COMPONENT_SETUP: estimate_interval(COMPONENT_SETUP, pred.c_setup_ms, res_group.get(COMPONENT_SETUP) if res_group else None),
    }
    match = match_hardware(prof.hardware_profile, hw, allow_transfer=False)
    return hw, prof, pred, res_group, intervals, match


def test_all_high_conditions_satisfied_returns_high() -> None:
    _, _, pred, res_group, intervals, match = _build_bundle(n_res=30, batch=16)
    conf = assess_confidence(match, pred, intervals, res_group)
    assert conf.level == "HIGH"
    assert conf.blocking_reasons == ()
    assert conf.has_sufficient_residuals is True
    assert conf.all_intervals_valid is True
    assert conf.architecture_matched is True
    assert conf.batch_in_calibrated_range is True


def test_transferred_profile_never_high() -> None:
    _, _, pred, res_group, intervals, _ = _build_bundle(n_res=30, batch=16)
    match_t = match_hardware(make_rtx2050_hw(), make_rtx5060ti_hw(), allow_transfer=True)
    conf = assess_confidence(match_t, pred, intervals, res_group)
    assert conf.level == "MEDIUM"
    assert "TRANSFERRED_PROFILE_CAP" in conf.blocking_reasons


def test_disallowed_transfer_forces_low() -> None:
    _, _, pred, res_group, intervals, _ = _build_bundle(n_res=30, batch=16)
    match_t = match_hardware(make_rtx2050_hw(), make_rtx5060ti_hw(), allow_transfer=False)
    conf = assess_confidence(match_t, pred, intervals, res_group)
    assert conf.level == "LOW"
    assert "HARDWARE_MISMATCH" in conf.blocking_reasons


def test_insufficient_residuals_forces_low() -> None:
    _, _, pred, res_group, intervals, match = _build_bundle(n_res=29, batch=16)
    conf = assess_confidence(match, pred, intervals, res_group)
    assert conf.level == "LOW"
    assert "INSUFFICIENT_CALIBRATION" in conf.blocking_reasons


def test_unseen_architecture_forces_low() -> None:
    hw, prof, _, res_group, intervals, match = _build_bundle(n_res=30, batch=16)
    unseen = make_mlp_descriptor(batch_size=16, model_signature="MLP:DIFF", architecture_variant="mlp_wide")
    pred = predict_latency(unseen, prof)
    conf = assess_confidence(match, pred, intervals, res_group)
    assert conf.level == "LOW"
    assert "ARCHITECTURE_MISMATCH_FAMILY_ONLY" in conf.blocking_reasons


def test_extrapolated_batch_forces_low() -> None:
    _, prof, _, res_group, intervals, match = _build_bundle(n_res=30, batch=16)
    pred_ext = predict_latency(make_mlp_descriptor(batch_size=128), prof)
    conf = assess_confidence(match, pred_ext, intervals, res_group)
    assert conf.level == "LOW"
    assert "BATCH_EXTRAPOLATED" in conf.blocking_reasons


def test_invalid_interval_forces_low() -> None:
    _, _, pred, res_group, intervals, match = _build_bundle(n_res=30, batch=16)
    bad_iv = dict(intervals)
    bad_iv[COMPONENT_GRAPH] = intervals[COMPONENT_GRAPH].__class__(
        component=COMPONENT_GRAPH,
        point_ms=0.1,
        lower_ms=None,
        upper_ms=None,
        expansion_factor=None,
        n_residuals=30,
        valid=False,
        invalid_reason="INVALID_INTERVAL",
    )
    conf = assess_confidence(match, pred, bad_iv, res_group)
    assert conf.level == "LOW"
    assert "INVALID_INTERVAL" in conf.blocking_reasons


def test_unvalidated_interpolation_forces_low() -> None:
    _, _, pred, res_group, intervals, match = _build_bundle(n_res=30, batch=8, include_interp=False)
    conf = assess_confidence(match, pred, intervals, res_group)
    assert conf.level == "LOW"
    assert "INTERPOLATION_UNVALIDATED" in conf.blocking_reasons
