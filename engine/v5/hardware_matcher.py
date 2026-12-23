"""V5 hardware identity and compatibility matcher.

Wraps engine.hardware_profile.HardwareFingerprint without modifying it.
Never allows a transferred profile to qualify for HIGH confidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from engine.v5.contracts import V5HardwareFingerprint


@dataclass(frozen=True)
class HardwareMatchResult:
    """Structured result of comparing a calibration profile's hardware to the active target."""

    status: str  # EXACT_NATIVE | SAME_GPU_DIFF_SW | CROSS_GPU_TRANSFER | UNKNOWN
    mismatch_reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    is_transfer: bool
    transfer_allowed: bool
    high_confidence_eligible: bool


def match_hardware(
    source: Optional[V5HardwareFingerprint],
    target: Optional[V5HardwareFingerprint],
    allow_transfer: bool = False,
) -> HardwareMatchResult:
    """Classify compatibility between calibration source hardware and execution target hardware.

    Never raises for hardware mismatch; returns a structured HardwareMatchResult.
    Raises no CUDA calls.
    """
    if source is None or target is None:
        return HardwareMatchResult(
            status="UNKNOWN",
            mismatch_reasons=("missing_hardware_fingerprint",),
            warnings=(),
            is_transfer=False,
            transfer_allowed=False,
            high_confidence_eligible=False,
        )

    if not isinstance(source, V5HardwareFingerprint) or not isinstance(target, V5HardwareFingerprint):
        return HardwareMatchResult(
            status="UNKNOWN",
            mismatch_reasons=("invalid_hardware_fingerprint_type",),
            warnings=(),
            is_transfer=False,
            transfer_allowed=False,
            high_confidence_eligible=False,
        )

    physical_mismatches: list[str] = []
    if source.device_type != target.device_type:
        physical_mismatches.append(f"device_type ({source.device_type} != {target.device_type})")
    if source.gpu_name != target.gpu_name:
        physical_mismatches.append(f"gpu_name ({source.gpu_name} != {target.gpu_name})")
    if source.compute_capability != target.compute_capability:
        physical_mismatches.append(f"compute_capability ({source.compute_capability} != {target.compute_capability})")
    if int(source.total_vram_mb) != int(target.total_vram_mb):
        physical_mismatches.append(f"total_vram_mb ({source.total_vram_mb} != {target.total_vram_mb})")

    sw_mismatches: list[str] = []
    if source.pytorch_version != target.pytorch_version:
        sw_mismatches.append(f"pytorch_version ({source.pytorch_version} != {target.pytorch_version})")
    if source.cuda_runtime_version != target.cuda_runtime_version:
        sw_mismatches.append(f"cuda_runtime_version ({source.cuda_runtime_version} != {target.cuda_runtime_version})")

    warnings: list[str] = []
    if source.driver_version and target.driver_version and source.driver_version != target.driver_version:
        warnings.append(f"driver_version differs ({source.driver_version} != {target.driver_version})")
    if source.python_version and target.python_version and source.python_version != target.python_version:
        warnings.append(f"python_version differs ({source.python_version} != {target.python_version})")

    if physical_mismatches:
        return HardwareMatchResult(
            status="CROSS_GPU_TRANSFER",
            mismatch_reasons=tuple(physical_mismatches + sw_mismatches),
            warnings=tuple(warnings),
            is_transfer=True,
            transfer_allowed=bool(allow_transfer),
            high_confidence_eligible=False,
        )

    if sw_mismatches:
        return HardwareMatchResult(
            status="SAME_GPU_DIFF_SW",
            mismatch_reasons=tuple(sw_mismatches),
            warnings=tuple(warnings),
            is_transfer=False,
            transfer_allowed=True,
            high_confidence_eligible=False,
        )

    return HardwareMatchResult(
        status="EXACT_NATIVE",
        mismatch_reasons=(),
        warnings=tuple(warnings),
        is_transfer=False,
        transfer_allowed=True,
        high_confidence_eligible=True,
    )
