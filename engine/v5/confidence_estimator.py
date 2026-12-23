"""V5 confidence estimator enforcing strict HIGH / MEDIUM / LOW eligibility rules.

Follows reports/V5_DESIGN.md §7–§9:
- Only EXACT_NATIVE hardware, exact arch match (or validated interpolation neighbourhood),
  batch in calibrated range, >= 30 independent out-of-sample residuals for every required
  component, and valid intervals may achieve HIGH confidence.
- Transferred profiles can NEVER achieve HIGH confidence.
- MEDIUM and LOW must NEVER select CUDA Graph execution.
"""

from __future__ import annotations

from typing import Optional

from engine.v5.contracts import (
    N_MIN,
    REQUIRED_COMPONENTS,
    ConfidenceAssessment,
    LatencyPrediction,
    PredictionInterval,
    ResidualDistribution,
)
from engine.v5.hardware_matcher import HardwareMatchResult


def assess_confidence(
    match_result: HardwareMatchResult,
    prediction: Optional[LatencyPrediction],
    intervals: dict[str, PredictionInterval],
    residual_group: Optional[dict[str, ResidualDistribution]],
    profile_missing: bool = False,
    n_min: int = N_MIN,
) -> ConfidenceAssessment:
    """Deterministically evaluate HIGH / MEDIUM / LOW confidence and blocking reasons."""
    blocking: list[str] = []
    force_low = False
    cap_medium = False

    if profile_missing or prediction is None:
        blocking.append("MISSING_PROFILE")
        return ConfidenceAssessment(
            level="LOW",
            hardware_match_status=match_result.status,
            is_cross_gpu_transfer=match_result.is_transfer,
            has_sufficient_residuals=False,
            all_intervals_valid=False,
            architecture_matched=False,
            batch_in_calibrated_range=False,
            blocking_reasons=tuple(blocking),
        )

    # 1. Hardware & software checks
    if match_result.status == "UNKNOWN":
        blocking.append("HARDWARE_MISMATCH")
        force_low = True
    elif match_result.status == "CROSS_GPU_TRANSFER":
        if not match_result.transfer_allowed:
            blocking.append("HARDWARE_MISMATCH")
            force_low = True
        else:
            blocking.append("TRANSFERRED_PROFILE_CAP")
            cap_medium = True
    elif match_result.status == "SAME_GPU_DIFF_SW":
        blocking.append("SAME_GPU_DIFF_SW_CAP")
        cap_medium = True

    # 2. Architecture identity check
    arch_matched = (not prediction.is_unseen_architecture) and (
        prediction.match_level in ("exact", "interpolated_batch", "extrapolated_batch")
    )
    if not arch_matched:
        blocking.append("ARCHITECTURE_MISMATCH_FAMILY_ONLY")
        force_low = True

    # 3. Batch range & interpolation check
    batch_in_range = not prediction.extrapolated
    if prediction.extrapolated or prediction.match_level == "extrapolated_batch":
        blocking.append("BATCH_EXTRAPOLATED")
        force_low = True
    elif prediction.match_level == "interpolated_batch" and prediction.residual_group_key is None:
        blocking.append("INTERPOLATION_UNVALIDATED")
        force_low = True

    # 4. Residual sufficiency check (all 3 required components independently)
    sufficient_res = True
    if residual_group is None:
        sufficient_res = False
    else:
        for comp in REQUIRED_COMPONENTS:
            dist = residual_group.get(comp)
            if (
                dist is None
                or dist.n_observations < n_min
                or dist.conformal_rank_k > dist.n_observations
                or not dist.is_sufficient
            ):
                sufficient_res = False
                break
    if not sufficient_res:
        blocking.append("INSUFFICIENT_CALIBRATION")
        force_low = True

    # 5. Interval validity check
    all_valid = True
    invalid_reason_seen: Optional[str] = None
    for comp in REQUIRED_COMPONENTS:
        iv = intervals.get(comp)
        if iv is None or not iv.valid or iv.lower_ms is None or iv.upper_ms is None:
            all_valid = False
            if iv is not None and iv.invalid_reason is not None:
                if iv.invalid_reason != "INSUFFICIENT_CALIBRATION":
                    invalid_reason_seen = iv.invalid_reason
            else:
                invalid_reason_seen = "INVALID_INTERVAL"
    if not all_valid:
        if invalid_reason_seen is not None:
            blocking.append(invalid_reason_seen)
        elif "INSUFFICIENT_CALIBRATION" not in blocking:
            blocking.append("INVALID_INTERVAL")
        force_low = True

    if force_low:
        level = "LOW"
    elif cap_medium:
        level = "MEDIUM"
    elif not blocking:
        level = "HIGH"
    else:
        level = "MEDIUM"

    return ConfidenceAssessment(
        level=level,
        hardware_match_status=match_result.status,
        is_cross_gpu_transfer=match_result.is_transfer,
        has_sufficient_residuals=sufficient_res,
        all_intervals_valid=all_valid,
        architecture_matched=arch_matched,
        batch_in_calibrated_range=batch_in_range,
        blocking_reasons=tuple(blocking),
    )
