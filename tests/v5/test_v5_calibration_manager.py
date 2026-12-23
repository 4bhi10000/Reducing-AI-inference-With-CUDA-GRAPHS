"""CPU-only unit tests for engine/v5/calibration_manager.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.v5.calibration_manager import CalibrationManager
from engine.v5.contracts import COMPONENT_NORMAL
from tests.v5.helpers import make_rtx2050_hw, make_rtx5060ti_hw, make_v2_profile_dict, write_json


def test_valid_schema_v2_profile_loads(tmp_path: Path) -> None:
    p = write_json(tmp_path / "v2.json", make_v2_profile_dict(n_residuals=30))
    mgr = CalibrationManager()
    loaded = mgr.load_profile(p, make_rtx5060ti_hw(), allow_transfer=False)
    assert loaded.profile is not None
    assert loaded.schema_version == 2
    assert loaded.has_v5_residuals is True
    assert loaded.is_legacy_profile is False
    assert loaded.match_result.status == "EXACT_NATIVE"
    assert loaded.profile.profile_sha256 is not None and len(loaded.profile.profile_sha256) == 64


def test_missing_profile_returns_missing_error_without_fallback(tmp_path: Path) -> None:
    mgr = CalibrationManager()
    loaded = mgr.load_profile(tmp_path / "nonexistent.json", make_rtx5060ti_hw())
    assert loaded.profile is None
    assert loaded.error_code == "MISSING_PROFILE"
    assert loaded.has_v5_residuals is False


def test_invalid_schema_rejected(tmp_path: Path) -> None:
    bad = make_v2_profile_dict()
    bad["schema_version"] = 99
    p = write_json(tmp_path / "bad_ver.json", bad)
    with pytest.raises(ValueError, match="Unsupported profile schema_version"):
        CalibrationManager().load_profile(p, make_rtx5060ti_hw())


def test_missing_required_metadata_rejected(tmp_path: Path) -> None:
    bad = make_v2_profile_dict()
    del bad["provenance"]["output_clone_policy"]
    p = write_json(tmp_path / "missing_meta.json", bad)
    with pytest.raises(ValueError, match="output_clone_policy"):
        CalibrationManager().load_profile(p, make_rtx5060ti_hw())


@pytest.mark.parametrize("bad_val", [0.0, -1.5, float("nan"), float("inf")])
def test_non_finite_or_non_positive_anchor_rejected(tmp_path: Path, bad_val: float) -> None:
    bad = make_v2_profile_dict()
    bad["anchors"][0]["l_normal_ms"] = bad_val
    p = tmp_path / "bad_lat.json"
    p.write_text(json.dumps(bad, allow_nan=True), encoding="utf-8")
    with pytest.raises(ValueError, match="finite and > 0"):
        CalibrationManager().load_profile(p, make_rtx5060ti_hw())


def test_fewer_than_30_residuals_marked_insufficient(tmp_path: Path) -> None:
    p = write_json(tmp_path / "n29.json", make_v2_profile_dict(n_residuals=29))
    loaded = CalibrationManager().load_profile(p, make_rtx5060ti_hw())
    assert loaded.profile is not None
    gkey = "mlp:MLP:512->512->512->512->10:mlp_baseline:exact"
    dist = loaded.profile.residual_distributions[gkey][COMPONENT_NORMAL]
    assert dist.n_observations == 29
    assert dist.is_sufficient is False


def test_d_fit_d_res_d_eval_separation_enforced(tmp_path: Path) -> None:
    # D_res == D_fit rejected
    bad_fit = make_v2_profile_dict(d_fit_partition="same_part", d_res_partition="same_part")
    p1 = write_json(tmp_path / "leak_fit.json", bad_fit)
    with pytest.raises(ValueError, match="Data leakage detected"):
        CalibrationManager().load_profile(p1, make_rtx5060ti_hw())

    # D_res == D_eval rejected
    bad_eval = make_v2_profile_dict(d_res_partition="eval_part", d_eval_partition="eval_part")
    p2 = write_json(tmp_path / "leak_eval.json", bad_eval)
    with pytest.raises(ValueError, match="Data leakage detected"):
        CalibrationManager().load_profile(p2, make_rtx5060ti_hw())


def test_historical_evaluation_payload_and_path_rejected(tmp_path: Path) -> None:
    # Payload with evaluation-only fields rejected
    bad = make_v2_profile_dict()
    bad["decision_correct"] = True
    p = write_json(tmp_path / "eval_payload.json", bad)
    with pytest.raises(ValueError, match="evaluation-result fields"):
        CalibrationManager().load_profile(p, make_rtx5060ti_hw())

    # Path inside comparison_b/ rejected
    cb_dir = tmp_path / "comparison_b"
    cb_dir.mkdir()
    p2 = write_json(cb_dir / "v2.json", make_v2_profile_dict())
    with pytest.raises(ValueError, match="evaluation artifact"):
        CalibrationManager().load_profile(p2, make_rtx5060ti_hw())


def test_authentic_legacy_v1_profiles_load_read_only_with_zero_residuals() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    p2050 = repo_root / "profiles" / "rtx2050" / "extended_anchors_v1.json"
    p5060 = repo_root / "profiles" / "rtx5060ti" / "extended_anchors.json"
    if not p2050.exists() or not p5060.exists():
        pytest.skip("Legacy profiles not present")

    mgr = CalibrationManager()
    l5060 = mgr.load_profile(p5060, make_rtx5060ti_hw(), allow_transfer=False)
    assert l5060.is_legacy_profile is True
    assert l5060.has_v5_residuals is False
    assert l5060.profile is not None and l5060.profile.residual_distributions == {}
    assert len(l5060.profile.anchors) == 9
    assert l5060.match_result.status == "EXACT_NATIVE"

    l2050 = mgr.load_profile(p2050, make_rtx5060ti_hw(), allow_transfer=True)
    assert l2050.is_legacy_profile is True
    assert l2050.has_v5_residuals is False
    assert l2050.match_result.status == "CROSS_GPU_TRANSFER"
    assert l2050.match_result.high_confidence_eligible is False
