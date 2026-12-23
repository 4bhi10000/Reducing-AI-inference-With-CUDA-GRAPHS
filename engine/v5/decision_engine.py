"""V5 conservative adaptive decision engine and explainability builder.

Implements reports/V5_DESIGN.md §5–§6 & §10:
  T_normal_lower(N) = N * L_normal_lower
  T_graph_upper(N)  = C_setup_upper + N * L_graph_upper
  M(N)              = 0.05 * T_normal_lower(N)
  Select CUDA Graph ONLY when:
      confidence.level == "HIGH"  AND  T_graph_upper(N) + M(N) < T_normal_lower(N)

Strict inequality (<). This heuristic gate is NOT a formal statistical guarantee.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from engine.v5.contracts import (
    COMPONENT_GRAPH,
    COMPONENT_NORMAL,
    COMPONENT_SETUP,
    SAFETY_MARGIN_FRACTION,
    SCHEMA_VERSION_V2,
    ConfidenceAssessment,
    ExecutionDecision,
    ExplainabilityRecord,
    LatencyPrediction,
    PredictionInterval,
    V5HardwareFingerprint,
    WorkloadDescriptor,
    is_valid_positive_finite,
    is_valid_positive_int,
)

_PRIORITY_FALLBACK_ORDER: tuple[str, ...] = (
    "MISSING_PROFILE",
    "HARDWARE_MISMATCH",
    "INVALID_LATENCY",
    "INVALID_INTERVAL",
    "ARCHITECTURE_MISMATCH_FAMILY_ONLY",
    "BATCH_EXTRAPOLATED",
    "INTERPOLATION_UNVALIDATED",
    "INSUFFICIENT_CALIBRATION",
    "TRANSFERRED_PROFILE_CAP",
    "SAME_GPU_DIFF_SW_CAP",
)


def _pick_primary_blocking_code(blocking: tuple[str, ...], confidence_level: str) -> str:
    for code in _PRIORITY_FALLBACK_ORDER:
        if code in blocking:
            return code
    if confidence_level == "MEDIUM":
        return "MEDIUM_CONFIDENCE_FALLBACK"
    return "INSUFFICIENT_CALIBRATION"


def _category_for_reason(reason_code: str) -> str:
    if reason_code == "GRAPH_HIGH_CONF_DOMINATES":
        return "graph_selected"
    if reason_code in ("NORMAL_COST_FASTER", "NORMAL_BELOW_SAFETY_MARGIN"):
        return "cost_based_normal"
    if reason_code in ("HARDWARE_MISMATCH", "INVALID_LATENCY", "INVALID_INTERVAL"):
        return "safety_fallback"
    return "uncertainty_fallback"


def decide_execution(
    descriptor: WorkloadDescriptor,
    prediction: Optional[LatencyPrediction],
    intervals: dict[str, PredictionInterval],
    confidence: ConfidenceAssessment,
    expected_replays: int,
    margin_fraction: float = SAFETY_MARGIN_FRACTION,
) -> ExecutionDecision:
    """Compute conservative total-cost bounds and select CUDA Graph or Normal CUDA."""
    if not is_valid_positive_int(expected_replays):
        raise ValueError(f"expected_replays must be an integer >= 1, got {expected_replays!r}")
    if not is_valid_positive_finite(margin_fraction) and float(margin_fraction) != 0.0:
        raise ValueError(f"margin_fraction must be finite and >= 0, got {margin_fraction!r}")

    n = int(expected_replays)
    iv_norm = intervals.get(COMPONENT_NORMAL)
    iv_graph = intervals.get(COMPONENT_GRAPH)
    iv_setup = intervals.get(COMPONENT_SETUP)

    # Attempt to compute bounds only when all 3 intervals are valid, finite, and positive
    t_norm_lower: Optional[float] = None
    t_norm_upper: Optional[float] = None
    t_graph_lower: Optional[float] = None
    t_graph_upper: Optional[float] = None
    safety_margin: Optional[float] = None
    inequality_passed = False
    bounds_valid = False

    if (
        iv_norm is not None
        and iv_graph is not None
        and iv_setup is not None
        and iv_norm.valid
        and iv_graph.valid
        and iv_setup.valid
        and is_valid_positive_finite(iv_norm.lower_ms)
        and is_valid_positive_finite(iv_norm.upper_ms)
        and is_valid_positive_finite(iv_graph.lower_ms)
        and is_valid_positive_finite(iv_graph.upper_ms)
        and is_valid_positive_finite(iv_setup.lower_ms)
        and is_valid_positive_finite(iv_setup.upper_ms)
    ):
        nl = n * float(iv_norm.lower_ms)
        nu = n * float(iv_norm.upper_ms)
        gl = float(iv_setup.lower_ms) + n * float(iv_graph.lower_ms)
        gu = float(iv_setup.upper_ms) + n * float(iv_graph.upper_ms)
        m = float(margin_fraction) * nl
        if all(is_valid_positive_finite(v) for v in (nl, nu, gl, gu)) and m >= 0.0:
            t_norm_lower = nl
            t_norm_upper = nu
            t_graph_lower = gl
            t_graph_upper = gu
            safety_margin = m
            inequality_passed = (gu + m) < nl  # STRICT inequality
            bounds_valid = True

    # If confidence is not HIGH, always fall back conservatively to Normal CUDA
    if confidence.level != "HIGH":
        reason_code = _pick_primary_blocking_code(confidence.blocking_reasons, confidence.level)
        return ExecutionDecision(
            selected_strategy="Normal CUDA",
            decision_category=_category_for_reason(reason_code),
            reason_code=reason_code,
            confidence=confidence,
            expected_replays=n,
            t_normal_lower_ms=t_norm_lower,
            t_normal_upper_ms=t_norm_upper,
            t_graph_lower_ms=t_graph_lower,
            t_graph_upper_ms=t_graph_upper,
            safety_margin_ms=safety_margin,
            conservative_inequality_passed=inequality_passed,
        )

    # Confidence is HIGH; verify prediction point & bounds sanity
    if (
        prediction is None
        or not bounds_valid
        or not is_valid_positive_finite(prediction.l_normal_ms)
        or not is_valid_positive_finite(prediction.l_graph_ms)
        or not is_valid_positive_finite(prediction.c_setup_ms)
    ):
        return ExecutionDecision(
            selected_strategy="Normal CUDA",
            decision_category="safety_fallback",
            reason_code="INVALID_INTERVAL",
            confidence=confidence,
            expected_replays=n,
            t_normal_lower_ms=t_norm_lower,
            t_normal_upper_ms=t_norm_upper,
            t_graph_lower_ms=t_graph_lower,
            t_graph_upper_ms=t_graph_upper,
            safety_margin_ms=safety_margin,
            conservative_inequality_passed=False,
        )

    if inequality_passed:
        return ExecutionDecision(
            selected_strategy="CUDA Graph",
            decision_category="graph_selected",
            reason_code="GRAPH_HIGH_CONF_DOMINATES",
            confidence=confidence,
            expected_replays=n,
            t_normal_lower_ms=t_norm_lower,
            t_normal_upper_ms=t_norm_upper,
            t_graph_lower_ms=t_graph_lower,
            t_graph_upper_ms=t_graph_upper,
            safety_margin_ms=safety_margin,
            conservative_inequality_passed=True,
        )

    # Distinguish cost-based Normal CUDA from margin/uncertainty rejection
    point_normal_total = n * float(prediction.l_normal_ms)
    point_graph_total = float(prediction.c_setup_ms) + n * float(prediction.l_graph_ms)
    reason_code = "NORMAL_COST_FASTER" if point_graph_total >= point_normal_total else "NORMAL_BELOW_SAFETY_MARGIN"
    return ExecutionDecision(
        selected_strategy="Normal CUDA",
        decision_category="cost_based_normal",
        reason_code=reason_code,
        confidence=confidence,
        expected_replays=n,
        t_normal_lower_ms=t_norm_lower,
        t_normal_upper_ms=t_norm_upper,
        t_graph_lower_ms=t_graph_lower,
        t_graph_upper_ms=t_graph_upper,
        safety_margin_ms=safety_margin,
        conservative_inequality_passed=False,
    )


def build_explainability_record(
    workload: WorkloadDescriptor,
    source_hardware: Optional[V5HardwareFingerprint],
    target_hardware: V5HardwareFingerprint,
    profile_id: Optional[str],
    profile_sha256: Optional[str],
    prediction: Optional[LatencyPrediction],
    intervals: dict[str, PredictionInterval],
    decision: ExecutionDecision,
    timestamp_utc: Optional[str] = None,
) -> ExplainabilityRecord:
    """Construct a JSON-serializable ExplainabilityRecord matching V5_DATA_CONTRACTS.md §9."""
    ts = timestamp_utc if timestamp_utc is not None else datetime.now(timezone.utc).isoformat()
    if decision.selected_strategy == "CUDA Graph":
        human = (
            f"Selected CUDA Graph (confidence=HIGH, N={decision.expected_replays}): "
            f"T_graph_upper ({decision.t_graph_upper_ms:.4f} ms) + M ({decision.safety_margin_ms:.4f} ms) "
            f"< T_normal_lower ({decision.t_normal_lower_ms:.4f} ms)."
        )
    elif decision.decision_category == "cost_based_normal":
        human = (
            f"Selected Normal CUDA ({decision.reason_code}, confidence={decision.confidence.level}, "
            f"N={decision.expected_replays}): conservative Graph bound + 5% margin did not beat Normal lower bound."
        )
    else:
        reasons = ", ".join(decision.confidence.blocking_reasons) or decision.reason_code
        human = (
            f"Fallback to Normal CUDA ({decision.reason_code}, confidence={decision.confidence.level}, "
            f"N={decision.expected_replays}): {reasons}."
        )

    return ExplainabilityRecord(
        schema_version=SCHEMA_VERSION_V2,
        timestamp_utc=ts,
        workload=workload,
        source_hardware=source_hardware,
        target_hardware=target_hardware,
        profile_id=profile_id,
        profile_sha256=profile_sha256,
        prediction=prediction,
        intervals=dict(intervals),
        decision=decision,
        human_explanation=human,
    )
