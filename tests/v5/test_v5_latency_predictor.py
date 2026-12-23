"""CPU-only unit tests for engine/v5/latency_predictor.py."""

from __future__ import annotations

import math

import pytest

from engine.v5.calibration_manager import parse_v2_profile
from engine.v5.latency_predictor import predict_latency
from tests.v5.helpers import make_mlp_descriptor, make_v2_profile_dict


def test_exact_anchor_batch_returns_exact_values() -> None:
    prof = parse_v2_profile(
        make_v2_profile_dict(
            normal_latencies=(0.5, 1.2, 3.0),
            graph_latencies=(0.05, 0.2, 0.8),
            setup_latencies=(2.0, 2.5, 4.0),
        )
    )
    for b, ln, lg, cs in ((1, 0.5, 0.05, 2.0), (16, 1.2, 0.2, 2.5), (64, 3.0, 0.8, 4.0)):
        pred = predict_latency(make_mlp_descriptor(batch_size=b, expected_replays=100), prof)
        assert pred is not None
        assert pred.match_level == "exact"
        assert pred.extrapolated is False
        assert pred.is_unseen_architecture is False
        assert pred.l_normal_ms == ln
        assert pred.l_graph_ms == lg
        assert pred.c_setup_ms == cs
        assert math.isclose(pred.t_normal_point_ms, 100 * ln, rel_tol=1e-12)
        assert math.isclose(pred.t_graph_point_ms, cs + 100 * lg, rel_tol=1e-12)


def test_validated_interpolation_selects_pooling_neighbourhood() -> None:
    prof = parse_v2_profile(
        make_v2_profile_dict(
            include_interp_group=True,
            normal_latencies=(1.0, 4.0, 10.0),
            graph_latencies=(0.1, 0.4, 1.0),
            setup_latencies=(2.0, 3.0, 5.0),
        )
    )
    # B=6 is 1/3 between B=1 and B=16
    pred = predict_latency(make_mlp_descriptor(batch_size=6, expected_replays=50), prof)
    assert pred is not None
    assert pred.match_level == "interpolated_batch"
    assert pred.anchor_batches_used == (1, 16)
    assert math.isclose(pred.l_normal_ms, 2.0, rel_tol=1e-12)
    assert math.isclose(pred.l_graph_ms, 0.2, rel_tol=1e-12)
    assert pred.residual_group_key == "mlp:MLP:512->512->512->512->10:mlp_baseline:interp_1_64"
    assert pred.pooling_neighbourhood == (1, 64)
    assert pred.pooled_batch_sizes == (2, 6, 8, 12, 24, 48)


def test_missing_interpolation_neighbourhood_sets_group_none() -> None:
    prof = parse_v2_profile(make_v2_profile_dict(include_interp_group=False))
    pred = predict_latency(make_mlp_descriptor(batch_size=8, expected_replays=50), prof)
    assert pred is not None
    assert pred.match_level == "interpolated_batch"
    assert pred.residual_group_key is None
    assert pred.pooling_neighbourhood is None


def test_extrapolation_beyond_anchor_range_flagged() -> None:
    prof = parse_v2_profile(make_v2_profile_dict())
    pred = predict_latency(make_mlp_descriptor(batch_size=128, expected_replays=100), prof)
    assert pred is not None
    assert pred.match_level == "extrapolated_batch"
    assert pred.extrapolated is True
    assert pred.residual_group_key is None


def test_family_only_match_flagged_as_unseen_architecture() -> None:
    prof = parse_v2_profile(make_v2_profile_dict())
    unseen = make_mlp_descriptor(
        batch_size=16,
        model_signature="MLP:1024->1024->1024->1024->10",
        architecture_variant="mlp_wide",
        features=1024,
    )
    pred = predict_latency(unseen, prof)
    assert pred is not None
    assert pred.match_level == "family_only"
    assert pred.is_unseen_architecture is True
    assert pred.residual_group_key is None


def test_no_family_match_returns_no_match_with_nan() -> None:
    prof = parse_v2_profile(make_v2_profile_dict())
    cnn = make_mlp_descriptor(
        batch_size=16,
        workload_family="cnn",
        model_signature="CNN:3x32x32->C32->10",
        architecture_variant="cnn_baseline",
    )
    pred = predict_latency(cnn, prof)
    assert pred is not None
    assert pred.match_level == "no_match"
    assert pred.is_unseen_architecture is True
    assert math.isnan(pred.l_normal_ms)


def test_missing_profile_returns_none() -> None:
    assert predict_latency(make_mlp_descriptor(), None) is None
