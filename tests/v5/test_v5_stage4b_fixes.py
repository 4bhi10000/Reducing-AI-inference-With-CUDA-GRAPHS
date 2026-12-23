"""CPU-only unit tests verifying Stage 4B fixes F-01, F-02, F-03 and Medium/Low hardenings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from benchmarks.collect_v5_calibration import (
    POST_CAPTURE_WARMUP_REPLAYS,
    TRIALS,
    WARMUP_ITERATIONS,
    build_calibration_matrix,
    run_collection,
    summarize_matrix,
)
from engine.v5.calibration_manager import CalibrationManager
from engine.v5.contracts import COMPONENT_NORMAL, ResidualDistribution
from engine.v5.uncertainty_estimator import estimate_interval
from engine.v5.v5_executor import (
    OutputValidationEvidence,
    V5AdaptiveExecutor,
    make_validation_key,
)
from tests.v5.helpers import make_mlp_descriptor, make_rtx5060ti_hw, make_v2_profile_dict, write_json


@dataclass
class _CompatOK:
    compatible: bool = True
    reason: str = "ok"


# ---------------------------------------------------------------------------
# F-03: Provenance SHA-256 & residual independence / pooling checks
# ---------------------------------------------------------------------------
def test_f03_missing_raw_trials_sha256_rejected(tmp_path: Path) -> None:
    bad = make_v2_profile_dict()
    del bad["provenance"]["raw_trials_sha256"]
    p = write_json(tmp_path / "no_sha.json", bad)
    with pytest.raises(ValueError, match="raw_trials_sha256"):
        CalibrationManager().load_profile(p, make_rtx5060ti_hw())


@pytest.mark.parametrize("bad_sha", ["", "1234", "Z" * 64, "a" * 63, "a" * 65])
def test_f03_malformed_raw_trials_sha256_rejected(tmp_path: Path, bad_sha: str) -> None:
    bad = make_v2_profile_dict()
    bad["provenance"]["raw_trials_sha256"] = bad_sha
    p = write_json(tmp_path / "bad_sha.json", bad)
    with pytest.raises(ValueError, match="64-character hexadecimal"):
        CalibrationManager().load_profile(p, make_rtx5060ti_hw())


def test_f03_valid_lowercase_sha256_accepted_and_uppercased(tmp_path: Path) -> None:
    good = make_v2_profile_dict()
    good["provenance"]["raw_trials_sha256"] = "abcdef01" * 8
    p = write_json(tmp_path / "good_sha.json", good)
    loaded = CalibrationManager().load_profile(p, make_rtx5060ti_hw())
    assert loaded.profile is not None
    assert loaded.profile.provenance["raw_trials_sha256"] == "abcdef01" * 8


def test_f04_duplicate_observation_ids_rejected(tmp_path: Path) -> None:
    bad = make_v2_profile_dict(n_residuals=30)
    gkey = "mlp:MLP:512->512->512->512->10:mlp_baseline:exact"
    bad["residual_distributions"][gkey][COMPONENT_NORMAL]["observation_ids"][1] = (
        bad["residual_distributions"][gkey][COMPONENT_NORMAL]["observation_ids"][0]
    )
    p = write_json(tmp_path / "dup_obs.json", bad)
    with pytest.raises(ValueError, match="Duplicate observation_ids"):
        CalibrationManager().load_profile(p, make_rtx5060ti_hw())


def test_f05_batch_outside_validated_range_rejected(tmp_path: Path) -> None:
    bad = make_v2_profile_dict(n_residuals=30, include_interp_group=True)
    ikey = "mlp:MLP:512->512->512->512->10:mlp_baseline:interp_1_64"
    bad["residual_distributions"][ikey][COMPONENT_NORMAL]["validated_batch_range"] = [4, 32]
    bad["residual_distributions"][ikey][COMPONENT_NORMAL]["residual_batch_sizes"] = [2, 6, 8, 12, 24, 48]
    p = write_json(tmp_path / "bad_range.json", bad)
    with pytest.raises(ValueError, match="outside validated_batch_range"):
        CalibrationManager().load_profile(p, make_rtx5060ti_hw())


def test_f06_estimate_interval_rechecks_quantile_method_and_level() -> None:
    bad_method = ResidualDistribution(
        component=COMPONENT_NORMAL,
        group_key="g",
        partition_id="p",
        residuals_log=tuple([0.05] * 30),
        n_observations=30,
        quantile_level=0.90,
        quantile_method="linear_empirical",
        conformal_rank_k=28,
        q_abs_log=0.05,
        expansion_factor=1.05127,
        is_sufficient=True,
    )
    iv = estimate_interval(COMPONENT_NORMAL, 1.0, bad_method)
    assert iv.valid is False and iv.invalid_reason == "INVALID_INTERVAL"

    bad_level = ResidualDistribution(
        component=COMPONENT_NORMAL,
        group_key="g",
        partition_id="p",
        residuals_log=tuple([0.05] * 30),
        n_observations=30,
        quantile_level=0.95,
        quantile_method="split_conformal",
        conformal_rank_k=29,
        q_abs_log=0.05,
        expansion_factor=1.05127,
        is_sufficient=True,
    )
    iv2 = estimate_interval(COMPONENT_NORMAL, 1.0, bad_level)
    assert iv2.valid is False and iv2.invalid_reason == "INVALID_INTERVAL"


def test_f10_legacy_version_dirs_rejected(tmp_path: Path) -> None:
    vdir = tmp_path / "version_4_1"
    vdir.mkdir()
    p = write_json(vdir / "profile.json", make_v2_profile_dict())
    with pytest.raises(ValueError, match="evaluation artifact"):
        CalibrationManager().load_profile(p, make_rtx5060ti_hw())


# ---------------------------------------------------------------------------
# F-02: Controlled eager-vs-Graph output validation gate
# ---------------------------------------------------------------------------
def _make_f02_executor(ref_val=1.0, got_val=1.0):
    normal_exec = MagicMock()
    normal_exec.run_once.return_value = ref_val
    graph_exec = MagicMock()
    graph_exec.capture.return_value = "handle"
    graph_exec.replay_once.return_value = got_val
    compat = MagicMock()
    compat.check.return_value = _CompatOK()
    ex = V5AdaptiveExecutor(
        target_hardware=make_rtx5060ti_hw(),
        compat_checker=compat,
        normal_executor=normal_exec,
        graph_executor=graph_exec,
    )
    return ex, normal_exec, graph_exec


def test_f02_missing_validation_evidence_rejects_graph_execution(tmp_path: Path) -> None:
    p = write_json(tmp_path / "v2.json", make_v2_profile_dict(n_residuals=30))
    ex, normal_exec, graph_exec = _make_f02_executor()
    outcome = ex.execute(object(), object(), make_mlp_descriptor(batch_size=16, expected_replays=100), p)
    assert outcome.selected_strategy == "CUDA Graph"
    assert outcome.executed_strategy == "Normal CUDA"
    assert outcome.runtime_fallback_occurred is True
    assert outcome.fallback_reason_code == "GRAPH_OUTPUT_MISMATCH"
    assert outcome.output_validated is False
    graph_exec.capture.assert_not_called()
    normal_exec.run_once.assert_called_once()


def test_f02_failed_validation_evidence_emits_mismatch(tmp_path: Path) -> None:
    p = write_json(tmp_path / "v2.json", make_v2_profile_dict(n_residuals=30))
    desc = make_mlp_descriptor(batch_size=16, expected_replays=100)
    ex, normal_exec, graph_exec = _make_f02_executor(ref_val=1.0, got_val=2.0)
    ev = ex.validate_graph_output(object(), object(), desc, rtol=1e-4, atol=1e-5)
    assert ev.passed is False
    normal_exec.run_once.reset_mock()
    graph_exec.capture.reset_mock()

    outcome = ex.execute(object(), object(), desc, p)
    assert outcome.executed_strategy == "Normal CUDA"
    assert outcome.fallback_reason_code == "GRAPH_OUTPUT_MISMATCH"
    assert outcome.output_validated is False
    graph_exec.capture.assert_not_called()
    normal_exec.run_once.assert_called_once()


def test_f02_cached_validation_avoids_repeated_eager_comparison(tmp_path: Path) -> None:
    p = write_json(tmp_path / "v2.json", make_v2_profile_dict(n_residuals=30))
    desc = make_mlp_descriptor(batch_size=16, expected_replays=100)
    ex, normal_exec, graph_exec = _make_f02_executor(ref_val=1.0, got_val=1.00001)
    ev = ex.validate_graph_output(object(), object(), desc, rtol=1e-4, atol=1e-5)
    assert ev.passed is True
    normal_exec.run_once.reset_mock()
    graph_exec.capture.reset_mock()
    graph_exec.replay_once.reset_mock()

    # Production execute() calls should NOT re-run eager normal_exec.run_once()
    for _ in range(3):
        outcome = ex.execute(object(), object(), desc, p)
        assert outcome.executed_strategy == "CUDA Graph"
        assert outcome.output_validated is True
    normal_exec.run_once.assert_not_called()
    assert graph_exec.replay_once.call_count == 3


def test_f02_invalid_evidence_object_rejected() -> None:
    ex, _, _ = _make_f02_executor()
    bad = OutputValidationEvidence(
        workload_key=make_validation_key(make_mlp_descriptor(), ex.target_hardware),
        rtol=1e-4,
        atol=1e-5,
        max_abs_diff=float("nan"),
        max_rel_diff=0.0,
        passed=True,
        validated_utc="2026-12-20T08:00:00+00:00",
    )
    with pytest.raises(ValueError, match="Invalid OutputValidationEvidence"):
        ex.register_validation_evidence(bad)


# ---------------------------------------------------------------------------
# F-01: Collector protocol constants, disjoint matrices & dry-run
# ---------------------------------------------------------------------------
def test_f01_protocol_constants_match_spec() -> None:
    assert WARMUP_ITERATIONS == 50
    assert POST_CAPTURE_WARMUP_REPLAYS == 3
    assert TRIALS == 7


@pytest.mark.parametrize("mode,expected_total,expected_dres", [("pooled_interp", 225, 180), ("exact_per_batch", 405, 360)])
def test_f01_matrix_disjoint_and_honest_pooling_labels(mode: str, expected_total: int, expected_dres: int) -> None:
    matrix = build_calibration_matrix(mode=mode, gpu_slug="rtx5060ti")
    summary = summarize_matrix(matrix)
    assert summary["d_fit_configs"] == 9
    assert summary["d_res_configs"] == expected_dres
    assert summary["d_eval_configs"] == 36
    assert summary["total_configs"] == expected_total
    for gkey, info in summary["residual_groups"].items():
        assert info["independent_obs_count"] == 30
        assert info["meets_n_min_30"] is True
        if info["pooling_mode"] == "exact_batch":
            assert len(info["batch_sizes"]) == 1
        else:
            assert info["pooling_mode"] == "locally_pooled"
            assert len(info["batch_sizes"]) > 1


def test_f01_dry_run_does_not_initialize_cuda(tmp_path: Path) -> None:
    import torch

    res = run_collection(
        output_dir=tmp_path / "rtx5060ti",
        profile_out_path=tmp_path / "v5_calibration_v2.json",
        mode="exact_per_batch",
        dry_run=True,
    )
    assert res["status"] == "DRY_RUN_VALIDATED"
    assert not torch.cuda.is_initialized()
