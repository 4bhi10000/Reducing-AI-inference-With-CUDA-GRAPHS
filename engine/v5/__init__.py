"""V5 Confidence-Aware, Hardware-Specific Adaptive CUDA Execution Package."""

from engine.v5.calibration_manager import CalibrationManager, LoadedCalibration
from engine.v5.confidence_estimator import assess_confidence
from engine.v5.contracts import (
    COMPONENT_GRAPH,
    COMPONENT_NORMAL,
    COMPONENT_SETUP,
    N_MIN,
    OUTPUT_CLONE_POLICY,
    QUANTILE_METHOD,
    REQUIRED_COMPONENTS,
    SAFETY_MARGIN_FRACTION,
    SCHEMA_VERSION_V2,
    TARGET_MARGINAL_COVERAGE,
    CalibrationAnchor,
    CalibrationProfile,
    ConfidenceAssessment,
    ExecutionDecision,
    ExecutionOutcome,
    ExplainabilityRecord,
    LatencyPrediction,
    PredictionInterval,
    ResidualDistribution,
    V5HardwareFingerprint,
    WorkloadDescriptor,
)
from engine.v5.decision_engine import build_explainability_record, decide_execution
from engine.v5.hardware_matcher import HardwareMatchResult, match_hardware
from engine.v5.latency_predictor import predict_latency
from engine.v5.uncertainty_estimator import (
    build_residual_distribution_from_logs,
    build_residual_distribution_from_pairs,
    compute_log_residual,
    compute_split_conformal_rank,
    estimate_interval,
)
from engine.v5.v5_executor import (
    OutputValidationEvidence,
    V5AdaptiveExecutor,
    V5ExecutionError,
    make_validation_key,
)

__all__ = [
    "COMPONENT_GRAPH",
    "COMPONENT_NORMAL",
    "COMPONENT_SETUP",
    "N_MIN",
    "OUTPUT_CLONE_POLICY",
    "QUANTILE_METHOD",
    "REQUIRED_COMPONENTS",
    "SAFETY_MARGIN_FRACTION",
    "SCHEMA_VERSION_V2",
    "TARGET_MARGINAL_COVERAGE",
    "CalibrationAnchor",
    "CalibrationManager",
    "CalibrationProfile",
    "ConfidenceAssessment",
    "ExecutionDecision",
    "ExecutionOutcome",
    "ExplainabilityRecord",
    "HardwareMatchResult",
    "LatencyPrediction",
    "LoadedCalibration",
    "OutputValidationEvidence",
    "PredictionInterval",
    "ResidualDistribution",
    "V5AdaptiveExecutor",
    "V5ExecutionError",
    "V5HardwareFingerprint",
    "WorkloadDescriptor",
    "assess_confidence",
    "build_explainability_record",
    "build_residual_distribution_from_logs",
    "build_residual_distribution_from_pairs",
    "compute_log_residual",
    "compute_split_conformal_rank",
    "decide_execution",
    "estimate_interval",
    "make_validation_key",
    "match_hardware",
    "predict_latency",
]
