"""Data contracts, constants, and validation helpers for V5 adaptive CUDA execution.

Follows reports/V5_DATA_CONTRACTS.md (schema_version = 2) and reports/V5_DESIGN.md.
Does NOT modify existing engine/ modules or initialize CUDA.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from engine.hardware_profile import HardwareFingerprint as LegacyHardwareFingerprint

SCHEMA_VERSION_V2: int = 2
LEGACY_SCHEMA_VERSION_V1: int = 1
N_MIN: int = 30
SAFETY_MARGIN_FRACTION: float = 0.05
TARGET_MARGINAL_COVERAGE: float = 0.90
QUANTILE_METHOD: str = "split_conformal"
OUTPUT_CLONE_POLICY: str = "symmetric_no_clone"

COMPONENT_NORMAL: str = "normal_per_replay"
COMPONENT_GRAPH: str = "graph_per_replay"
COMPONENT_SETUP: str = "graph_capture_setup"
REQUIRED_COMPONENTS: tuple[str, ...] = (
    COMPONENT_NORMAL,
    COMPONENT_GRAPH,
    COMPONENT_SETUP,
)

VALID_HARDWARE_STATUSES: frozenset[str] = frozenset(
    {"EXACT_NATIVE", "SAME_GPU_DIFF_SW", "CROSS_GPU_TRANSFER", "UNKNOWN"}
)
VALID_CONFIDENCE_LEVELS: frozenset[str] = frozenset({"HIGH", "MEDIUM", "LOW"})
VALID_MATCH_LEVELS: frozenset[str] = frozenset(
    {"exact", "interpolated_batch", "extrapolated_batch", "family_only", "no_match"}
)
VALID_STRATEGIES: frozenset[str] = frozenset({"CUDA Graph", "Normal CUDA"})
VALID_DECISION_CATEGORIES: frozenset[str] = frozenset(
    {"graph_selected", "cost_based_normal", "uncertainty_fallback", "safety_fallback"}
)

REASON_CODES: frozenset[str] = frozenset(
    {
        "GRAPH_HIGH_CONF_DOMINATES",
        "NORMAL_COST_FASTER",
        "NORMAL_BELOW_SAFETY_MARGIN",
        "MISSING_PROFILE",
        "HARDWARE_MISMATCH",
        "TRANSFERRED_PROFILE_CAP",
        "SAME_GPU_DIFF_SW_CAP",
        "ARCHITECTURE_MISMATCH_FAMILY_ONLY",
        "BATCH_EXTRAPOLATED",
        "INTERPOLATION_UNVALIDATED",
        "INSUFFICIENT_CALIBRATION",
        "INVALID_LATENCY",
        "INVALID_INTERVAL",
        "MEDIUM_CONFIDENCE_FALLBACK",
        "GRAPH_INCOMPATIBLE",
        "GRAPH_CAPTURE_FAILURE",
        "GRAPH_OUTPUT_MISMATCH",
        "GRAPH_REPLAY_FAILURE",
    }
)


def is_valid_positive_finite(value: Any) -> bool:
    """Return True iff `value` is a real finite number strictly greater than 0."""
    if isinstance(value, bool):
        return False
    try:
        f = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f) and f > 0.0


def is_valid_finite_number(value: Any) -> bool:
    """Return True iff `value` is a real finite number."""
    if isinstance(value, bool):
        return False
    try:
        f = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def is_valid_positive_int(value: Any) -> bool:
    """Return True iff `value` is an integer (not bool) >= 1."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


@dataclass(frozen=True)
class V5HardwareFingerprint:
    """V5 wrapper around LegacyHardwareFingerprint adding optional provenance fields."""

    gpu_name: str
    compute_capability: str
    total_vram_mb: int
    pytorch_version: str
    cuda_runtime_version: str
    device_index: Optional[int] = None
    device_type: str = "cuda"
    driver_version: Optional[str] = None
    python_version: Optional[str] = None

    @property
    def slug(self) -> str:
        return self.to_legacy().slug

    @property
    def key(self) -> str:
        return self.to_legacy().key()

    def to_legacy(self) -> LegacyHardwareFingerprint:
        return LegacyHardwareFingerprint(
            gpu_name=self.gpu_name,
            compute_capability=self.compute_capability,
            total_vram_mb=int(self.total_vram_mb),
            pytorch_version=self.pytorch_version,
            cuda_runtime_version=self.cuda_runtime_version,
            device_index=self.device_index,
            device_type=self.device_type,
        )

    @classmethod
    def from_legacy(
        cls,
        hw: LegacyHardwareFingerprint,
        driver_version: Optional[str] = None,
        python_version: Optional[str] = None,
    ) -> "V5HardwareFingerprint":
        return cls(
            gpu_name=hw.gpu_name,
            compute_capability=hw.compute_capability,
            total_vram_mb=int(hw.total_vram_mb),
            pytorch_version=hw.pytorch_version,
            cuda_runtime_version=hw.cuda_runtime_version,
            device_index=hw.device_index,
            device_type=hw.device_type,
            driver_version=driver_version,
            python_version=python_version,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "V5HardwareFingerprint":
        if not isinstance(data, dict):
            raise ValueError("hardware_profile must be a dict.")
        required = ("gpu_name", "compute_capability", "total_vram_mb", "pytorch_version", "cuda_runtime_version")
        missing = [k for k in required if k not in data or data[k] is None or str(data[k]).strip() == ""]
        if missing:
            raise ValueError(f"hardware_profile missing required fields: {missing}")
        vram = data["total_vram_mb"]
        if isinstance(vram, bool) or not isinstance(vram, (int, float)) or not math.isfinite(float(vram)) or int(vram) < 0:
            raise ValueError(f"Invalid total_vram_mb: {vram!r}")
        dev_type = str(data.get("device_type", "cuda"))
        if dev_type not in ("cuda", "cpu"):
            raise ValueError(f"Invalid device_type: {dev_type!r}")
        dev_idx_raw = data.get("device_index")
        dev_idx = None if dev_idx_raw is None else int(dev_idx_raw)
        if dev_idx is not None and dev_idx < 0:
            raise ValueError(f"Invalid device_index: {dev_idx!r}")
        drv = data.get("driver_version")
        pyv = data.get("python_version")
        return cls(
            gpu_name=str(data["gpu_name"]),
            compute_capability=str(data["compute_capability"]),
            total_vram_mb=int(vram),
            pytorch_version=str(data["pytorch_version"]),
            cuda_runtime_version=str(data["cuda_runtime_version"]),
            device_index=dev_idx,
            device_type=dev_type,
            driver_version=(str(drv) if drv is not None and str(drv).strip() != "" else None),
            python_version=(str(pyv) if pyv is not None and str(pyv).strip() != "" else None),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_name": self.gpu_name,
            "compute_capability": self.compute_capability,
            "total_vram_mb": int(self.total_vram_mb),
            "pytorch_version": self.pytorch_version,
            "cuda_runtime_version": self.cuda_runtime_version,
            "device_index": self.device_index,
            "device_type": self.device_type,
            "driver_version": self.driver_version,
            "python_version": self.python_version,
            "slug": self.slug,
            "key": self.key,
        }


@dataclass(frozen=True)
class WorkloadDescriptor:
    """Exact model and tensor configuration descriptor (V5_DATA_CONTRACTS.md §1)."""

    workload_family: str
    model_signature: str
    architecture_variant: str
    input_shape: tuple[int, ...]
    batch_size: int
    dtype: str
    parameter_count: int
    input_elements: int
    expected_replays: int
    sequence_length: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.workload_family or not str(self.workload_family).strip():
            raise ValueError("workload_family must be non-empty.")
        if not self.model_signature or not str(self.model_signature).strip():
            raise ValueError("model_signature must be non-empty.")
        if not self.architecture_variant or not str(self.architecture_variant).strip():
            raise ValueError("architecture_variant must be non-empty.")
        if not self.input_shape or any(not is_valid_positive_int(d) for d in self.input_shape):
            raise ValueError(f"input_shape must contain positive integers, got {self.input_shape!r}")
        if not is_valid_positive_int(self.batch_size) or self.batch_size != self.input_shape[0]:
            raise ValueError(f"batch_size ({self.batch_size}) must equal input_shape[0] ({self.input_shape[0]}).")
        if not self.dtype or not str(self.dtype).strip():
            raise ValueError("dtype must be non-empty.")
        if isinstance(self.parameter_count, bool) or self.parameter_count < 0:
            raise ValueError(f"parameter_count must be >= 0, got {self.parameter_count!r}")
        prod = 1
        for d in self.input_shape:
            prod *= d
        if not is_valid_positive_int(self.input_elements) or self.input_elements != prod:
            raise ValueError(f"input_elements ({self.input_elements}) must equal product(input_shape) ({prod}).")
        if not is_valid_positive_int(self.expected_replays):
            raise ValueError(f"expected_replays must be an integer >= 1, got {self.expected_replays!r}")
        if self.sequence_length is not None and not is_valid_positive_int(self.sequence_length):
            raise ValueError(f"sequence_length must be >= 1 when set, got {self.sequence_length!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload_family": self.workload_family,
            "model_signature": self.model_signature,
            "architecture_variant": self.architecture_variant,
            "input_shape": list(self.input_shape),
            "batch_size": self.batch_size,
            "dtype": self.dtype,
            "parameter_count": self.parameter_count,
            "input_elements": self.input_elements,
            "sequence_length": self.sequence_length,
            "expected_replays": self.expected_replays,
        }


@dataclass(frozen=True)
class ResidualDistribution:
    """Independent out-of-sample split-conformal log-space residual distribution."""

    component: str
    group_key: str
    partition_id: str
    residuals_log: tuple[float, ...]
    n_observations: int
    quantile_level: float
    quantile_method: str
    conformal_rank_k: int
    q_abs_log: Optional[float]
    expansion_factor: Optional[float]
    is_sufficient: bool
    residual_batch_sizes: tuple[int, ...] = ()
    validated_batch_range: Optional[tuple[int, int]] = None
    observation_ids: tuple[str, ...] = ()
    marginal_coverage_only: bool = True
    empirically_bounded_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "group_key": self.group_key,
            "partition_id": self.partition_id,
            "residuals_log": list(self.residuals_log),
            "n_observations": self.n_observations,
            "quantile_level": self.quantile_level,
            "quantile_method": self.quantile_method,
            "conformal_rank_k": self.conformal_rank_k,
            "q_abs_log": self.q_abs_log,
            "expansion_factor": self.expansion_factor,
            "is_sufficient": self.is_sufficient,
            "validated_batch_range": list(self.validated_batch_range) if self.validated_batch_range is not None else None,
            "residual_batch_sizes": list(self.residual_batch_sizes),
            "observation_ids": list(self.observation_ids),
            "marginal_coverage_only": self.marginal_coverage_only,
            "empirically_bounded_only": self.empirically_bounded_only,
        }


@dataclass(frozen=True)
class CalibrationAnchor:
    """Single validated D_fit anchor entry."""

    workload_family: str
    model_signature: str
    architecture_variant: str
    input_shape: tuple[int, ...]
    batch_size: int
    l_normal_ms: float
    l_graph_ms: float
    c_setup_ms: float
    dtype: Optional[str] = None
    parameter_count: Optional[int] = None
    input_elements: Optional[int] = None
    expected_replays_calibration: Optional[int] = None
    timestamp_utc: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload_family": self.workload_family,
            "model_signature": self.model_signature,
            "architecture_variant": self.architecture_variant,
            "input_shape": list(self.input_shape),
            "batch_size": self.batch_size,
            "l_normal_ms": self.l_normal_ms,
            "l_graph_ms": self.l_graph_ms,
            "c_setup_ms": self.c_setup_ms,
            "dtype": self.dtype,
            "parameter_count": self.parameter_count,
            "input_elements": self.input_elements,
            "expected_replays_calibration": self.expected_replays_calibration,
            "timestamp_utc": self.timestamp_utc,
        }


@dataclass(frozen=True)
class CalibrationProfile:
    """Validated V5 calibration profile (schema_version=2, or read-only legacy v1)."""

    schema_version: int
    profile_id: str
    created_utc: str
    hardware_profile: V5HardwareFingerprint
    provenance: dict[str, Any]
    anchors: tuple[CalibrationAnchor, ...]
    residual_distributions: dict[str, dict[str, ResidualDistribution]]
    n_min_required: int = N_MIN
    legacy_source_note: Optional[str] = None
    profile_sha256: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "profile_id": self.profile_id,
            "created_utc": self.created_utc,
            "hardware_profile": self.hardware_profile.to_dict(),
            "provenance": dict(self.provenance),
            "anchors": [a.to_dict() for a in self.anchors],
            "residual_distributions": {
                gkey: {comp: dist.to_dict() for comp, dist in comps.items()}
                for gkey, comps in self.residual_distributions.items()
            },
            "n_min_required": self.n_min_required,
            "legacy_source_note": self.legacy_source_note,
        }


@dataclass(frozen=True)
class LatencyPrediction:
    """Point predictions from latency_predictor.py before uncertainty intervals."""

    l_normal_ms: float
    l_graph_ms: float
    c_setup_ms: float
    expected_replays: int
    t_normal_point_ms: float
    t_graph_point_ms: float
    match_level: str
    residual_group_key: Optional[str]
    anchor_batches_used: tuple[int, ...]
    extrapolated: bool
    is_unseen_architecture: bool
    pooling_neighbourhood: Optional[tuple[int, int]] = None
    pooled_batch_sizes: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "l_normal_ms": self.l_normal_ms,
            "l_graph_ms": self.l_graph_ms,
            "c_setup_ms": self.c_setup_ms,
            "expected_replays": self.expected_replays,
            "t_normal_point_ms": self.t_normal_point_ms,
            "t_graph_point_ms": self.t_graph_point_ms,
            "match_level": self.match_level,
            "residual_group_key": self.residual_group_key,
            "anchor_batches_used": list(self.anchor_batches_used),
            "pooling_neighbourhood": list(self.pooling_neighbourhood) if self.pooling_neighbourhood is not None else None,
            "pooled_batch_sizes": list(self.pooled_batch_sizes),
            "extrapolated": self.extrapolated,
            "is_unseen_architecture": self.is_unseen_architecture,
        }


@dataclass(frozen=True)
class PredictionInterval:
    """Multiplicative uncertainty interval for a single latency component."""

    component: str
    point_ms: float
    lower_ms: Optional[float]
    upper_ms: Optional[float]
    expansion_factor: Optional[float]
    n_residuals: int
    valid: bool
    invalid_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConfidenceAssessment:
    """Output of confidence_estimator.py."""

    level: str
    hardware_match_status: str
    is_cross_gpu_transfer: bool
    has_sufficient_residuals: bool
    all_intervals_valid: bool
    architecture_matched: bool
    batch_in_calibrated_range: bool
    blocking_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "hardware_match_status": self.hardware_match_status,
            "is_cross_gpu_transfer": self.is_cross_gpu_transfer,
            "has_sufficient_residuals": self.has_sufficient_residuals,
            "all_intervals_valid": self.all_intervals_valid,
            "architecture_matched": self.architecture_matched,
            "batch_in_calibrated_range": self.batch_in_calibrated_range,
            "blocking_reasons": list(self.blocking_reasons),
        }


@dataclass(frozen=True)
class ExecutionDecision:
    """Output of decision_engine.py."""

    selected_strategy: str
    decision_category: str
    reason_code: str
    confidence: ConfidenceAssessment
    expected_replays: int
    t_normal_lower_ms: Optional[float]
    t_normal_upper_ms: Optional[float]
    t_graph_lower_ms: Optional[float]
    t_graph_upper_ms: Optional[float]
    safety_margin_ms: Optional[float]
    conservative_inequality_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_strategy": self.selected_strategy,
            "decision_category": self.decision_category,
            "reason_code": self.reason_code,
            "confidence": self.confidence.to_dict(),
            "expected_replays": self.expected_replays,
            "t_normal_lower_ms": self.t_normal_lower_ms,
            "t_normal_upper_ms": self.t_normal_upper_ms,
            "t_graph_lower_ms": self.t_graph_lower_ms,
            "t_graph_upper_ms": self.t_graph_upper_ms,
            "safety_margin_ms": self.safety_margin_ms,
            "conservative_inequality_passed": self.conservative_inequality_passed,
        }


@dataclass(frozen=True)
class ExplainabilityRecord:
    """JSON-serializable explainability audit record (V5_DATA_CONTRACTS.md §9)."""

    schema_version: int
    timestamp_utc: str
    workload: WorkloadDescriptor
    source_hardware: Optional[V5HardwareFingerprint]
    target_hardware: V5HardwareFingerprint
    profile_id: Optional[str]
    profile_sha256: Optional[str]
    prediction: Optional[LatencyPrediction]
    intervals: dict[str, PredictionInterval]
    decision: ExecutionDecision
    human_explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "timestamp_utc": self.timestamp_utc,
            "workload": self.workload.to_dict(),
            "source_hardware": self.source_hardware.to_dict() if self.source_hardware is not None else None,
            "target_hardware": self.target_hardware.to_dict(),
            "profile_id": self.profile_id,
            "profile_sha256": self.profile_sha256,
            "prediction": self.prediction.to_dict() if self.prediction is not None else None,
            "intervals": {k: v.to_dict() for k, v in self.intervals.items()},
            "decision": self.decision.to_dict(),
            "human_explanation": self.human_explanation,
        }


@dataclass
class ExecutionOutcome:
    """Output of v5_executor.py separating planned strategy from actual execution."""

    selected_strategy: str
    executed_strategy: Optional[str]
    runtime_fallback_occurred: bool
    fallback_reason_code: Optional[str]
    fallback_error_message: Optional[str]
    expected_replays: int
    output_validated: bool
    explainability: ExplainabilityRecord
    output_tensor: Any = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Serialize outcome without raw tensor payload."""
        return {
            "selected_strategy": self.selected_strategy,
            "executed_strategy": self.executed_strategy,
            "runtime_fallback_occurred": self.runtime_fallback_occurred,
            "fallback_reason_code": self.fallback_reason_code,
            "fallback_error_message": self.fallback_error_message,
            "expected_replays": self.expected_replays,
            "output_validated": self.output_validated,
            "explainability": self.explainability.to_dict(),
        }
