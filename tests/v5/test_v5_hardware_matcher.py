"""CPU-only unit tests for engine/v5/hardware_matcher.py."""

from __future__ import annotations

from engine.v5.hardware_matcher import match_hardware
from tests.v5.helpers import make_rtx2050_hw, make_rtx5060ti_hw


def test_exact_native_hardware_match() -> None:
    src = make_rtx5060ti_hw()
    tgt = make_rtx5060ti_hw()
    res = match_hardware(src, tgt, allow_transfer=False)
    assert res.status == "EXACT_NATIVE"
    assert res.is_transfer is False
    assert res.transfer_allowed is True
    assert res.high_confidence_eligible is True
    assert res.mismatch_reasons == ()
    assert res.warnings == ()


def test_exact_native_warns_on_driver_diff() -> None:
    src = make_rtx5060ti_hw(driver_version="600.00")
    tgt = make_rtx5060ti_hw(driver_version="610.88")
    res = match_hardware(src, tgt, allow_transfer=False)
    assert res.status == "EXACT_NATIVE"
    assert res.high_confidence_eligible is True
    assert any("driver_version" in w for w in res.warnings)


def test_hardware_mismatch_disallowed_transfer() -> None:
    src = make_rtx2050_hw()
    tgt = make_rtx5060ti_hw()
    res = match_hardware(src, tgt, allow_transfer=False)
    assert res.status == "CROSS_GPU_TRANSFER"
    assert res.is_transfer is True
    assert res.transfer_allowed is False
    assert res.high_confidence_eligible is False
    assert any("gpu_name" in r for r in res.mismatch_reasons)
    assert any("compute_capability" in r for r in res.mismatch_reasons)


def test_transferred_profile_cannot_reach_high_even_when_allowed() -> None:
    src = make_rtx2050_hw()
    tgt = make_rtx5060ti_hw()
    res = match_hardware(src, tgt, allow_transfer=True)
    assert res.status == "CROSS_GPU_TRANSFER"
    assert res.is_transfer is True
    assert res.transfer_allowed is True
    assert res.high_confidence_eligible is False


def test_software_compatibility_mismatch_caps_high() -> None:
    src = make_rtx5060ti_hw(pytorch_version="2.13.0+cu128", cuda_runtime_version="12.8")
    tgt = make_rtx5060ti_hw(pytorch_version="2.14.1+cu130", cuda_runtime_version="13.0")
    res = match_hardware(src, tgt, allow_transfer=False)
    assert res.status == "SAME_GPU_DIFF_SW"
    assert res.is_transfer is False
    assert res.high_confidence_eligible is False
    assert any("pytorch_version" in r for r in res.mismatch_reasons)


def test_missing_or_invalid_fingerprint_returns_unknown() -> None:
    tgt = make_rtx5060ti_hw()
    assert match_hardware(None, tgt).status == "UNKNOWN"
    assert match_hardware(tgt, None).status == "UNKNOWN"
    assert match_hardware("bad", tgt).status == "UNKNOWN"  # type: ignore[arg-type]
    assert match_hardware(None, tgt).high_confidence_eligible is False
