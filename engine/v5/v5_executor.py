"""V5 public executor orchestrating decision logic and existing CUDA executors.

Reuses engine.compatibility_checker.CompatibilityChecker,
engine.normal_cuda_executor.NormalCUDAExecutor, and
engine.cuda_graph_executor.CUDAGraphExecutor unmodified via dependency injection.

F-02 controlled output validation:
- Never reports `output_validated=True` on the CUDA Graph path without real cached
  `OutputValidationEvidence` comparing eager Normal CUDA vs captured Graph output.
- Does NOT run an expensive eager comparison on every production inference request:
  call `validate_graph_output()` once per workload configuration (or pass pre-validated
  evidence via `register_validation_evidence()`), and `execute()` checks the cached
  evidence in O(1).
- Missing or failed validation evidence rejects Graph execution and falls back safely
  to Normal CUDA with `fallback_reason_code="GRAPH_OUTPUT_MISMATCH"`.

Replay safety:
- Capture/compatibility failure occurs before side-effecting workload execution -> safe fallback.
- Replay failure may have partially executed the workload -> falls back to Normal CUDA ONLY
  when `is_repeatable=True`; otherwise raises V5ExecutionError without blind retry.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from engine.v5.calibration_manager import CalibrationManager, LoadedCalibration
from engine.v5.confidence_estimator import assess_confidence
from engine.v5.contracts import (
    COMPONENT_GRAPH,
    COMPONENT_NORMAL,
    COMPONENT_SETUP,
    N_MIN,
    SAFETY_MARGIN_FRACTION,
    ExecutionOutcome,
    ExplainabilityRecord,
    PredictionInterval,
    ResidualDistribution,
    V5HardwareFingerprint,
    WorkloadDescriptor,
    is_valid_finite_number,
    is_valid_positive_finite,
)
from engine.v5.decision_engine import build_explainability_record, decide_execution
from engine.v5.latency_predictor import predict_latency
from engine.v5.uncertainty_estimator import estimate_interval

DEFAULT_VALIDATION_RTOL: float = 1e-4
DEFAULT_VALIDATION_ATOL: float = 1e-5


@dataclass(frozen=True)
class OutputValidationEvidence:
    """Recorded eager-vs-Graph numerical equivalence proof for one workload key."""

    workload_key: str
    rtol: float
    atol: float
    max_abs_diff: float
    max_rel_diff: float
    passed: bool
    validated_utc: str
    method: str = "eager_vs_graph_assert_close"
    error_message: Optional[str] = None

    def is_valid_evidence(self) -> bool:
        return (
            bool(self.workload_key)
            and is_valid_positive_finite(self.rtol)
            and is_valid_finite_number(self.atol)
            and float(self.atol) >= 0.0
            and is_valid_finite_number(self.max_abs_diff)
            and float(self.max_abs_diff) >= 0.0
            and is_valid_finite_number(self.max_rel_diff)
            and float(self.max_rel_diff) >= 0.0
            and bool(self.validated_utc)
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_validation_key(descriptor: WorkloadDescriptor, hardware: V5HardwareFingerprint) -> str:
    """Canonical cache key for controlled eager-vs-Graph validation evidence."""
    return (
        f"{hardware.key}|{descriptor.workload_family}|{descriptor.model_signature}"
        f"|{descriptor.architecture_variant}|shape={list(descriptor.input_shape)}|dtype={descriptor.dtype}"
    )


def _default_output_comparator(ref: Any, got: Any, rtol: float, atol: float) -> tuple[bool, float, float, Optional[str]]:
    """Compare eager and graph outputs without initializing CUDA when inputs are CPU/non-tensors."""
    try:
        import torch

        if isinstance(ref, torch.Tensor) and isinstance(got, torch.Tensor):
            if ref.shape != got.shape or ref.dtype != got.dtype:
                return False, float("inf"), float("inf"), f"shape/dtype mismatch: {ref.shape}/{ref.dtype} vs {got.shape}/{got.dtype}"
            diff = (ref - got).abs()
            max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
            denom = ref.abs().clamp(min=1e-12)
            max_rel = float((diff / denom).max().item()) if diff.numel() > 0 else 0.0
            try:
                torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)
                return True, max_abs, max_rel, None
            except AssertionError as exc:
                return False, max_abs, max_rel, str(exc)
    except Exception as exc:  # noqa: BLE001
        return False, float("inf"), float("inf"), f"{type(exc).__name__}: {exc}"

    # Pure-Python scalar/sequence fallback for CPU-only unit tests
    try:
        ref_f = float(ref)
        got_f = float(got)
        abs_d = abs(ref_f - got_f)
        rel_d = abs_d / max(abs(ref_f), 1e-12)
        ok = math.isfinite(abs_d) and math.isfinite(rel_d) and (abs_d <= atol + rtol * abs(ref_f))
        return ok, abs_d, rel_d, (None if ok else f"scalar mismatch: {ref_f} vs {got_f}")
    except (TypeError, ValueError):
        ok = bool(ref == got)
        return ok, (0.0 if ok else float("inf")), (0.0 if ok else float("inf")), (None if ok else f"value mismatch: {ref!r} vs {got!r}")


class V5ExecutionError(RuntimeError):
    """Structured error raised when a graph failure cannot safely be retried."""

    def __init__(self, message: str, outcome: ExecutionOutcome, cause: Optional[BaseException] = None) -> None:
        super().__init__(message)
        self.outcome = outcome
        self.__cause__ = cause


class V5AdaptiveExecutor:
    """Isolated V5 confidence-aware adaptive executor with controlled output validation."""

    def __init__(
        self,
        target_hardware: V5HardwareFingerprint,
        calibration_manager: Optional[CalibrationManager] = None,
        compat_checker: Any = None,
        normal_executor: Any = None,
        graph_executor: Any = None,
        output_comparator: Optional[Callable[[Any, Any, float, float], tuple[bool, float, float, Optional[str]]]] = None,
        validation_cache: Optional[dict[str, OutputValidationEvidence]] = None,
        n_min: int = N_MIN,
        margin_fraction: float = SAFETY_MARGIN_FRACTION,
    ) -> None:
        self.target_hardware = target_hardware
        self.calibration_manager = calibration_manager if calibration_manager is not None else CalibrationManager()
        self._compat_checker = compat_checker
        self._normal_executor = normal_executor
        self._graph_executor = graph_executor
        self._output_comparator = output_comparator if output_comparator is not None else _default_output_comparator
        self._validation_cache: dict[str, OutputValidationEvidence] = (
            dict(validation_cache) if validation_cache is not None else {}
        )
        self.n_min = int(n_min)
        self.margin_fraction = float(margin_fraction)

    def _get_compat_checker(self) -> Any:
        if self._compat_checker is None:
            from engine.compatibility_checker import CompatibilityChecker

            self._compat_checker = CompatibilityChecker()
        return self._compat_checker

    def _get_normal_executor(self) -> Any:
        if self._normal_executor is None:
            from engine.normal_cuda_executor import NormalCUDAExecutor

            self._normal_executor = NormalCUDAExecutor()
        return self._normal_executor

    def _get_graph_executor(self) -> Any:
        if self._graph_executor is None:
            from engine.cuda_graph_executor import CUDAGraphExecutor

            self._graph_executor = CUDAGraphExecutor()
        return self._graph_executor

    def register_validation_evidence(self, evidence: OutputValidationEvidence) -> None:
        """Register pre-computed eager-vs-Graph equivalence evidence."""
        if not isinstance(evidence, OutputValidationEvidence) or not evidence.is_valid_evidence():
            raise ValueError(f"Invalid OutputValidationEvidence: {evidence!r}")
        self._validation_cache[evidence.workload_key] = evidence

    def get_validation_evidence(self, descriptor: WorkloadDescriptor) -> Optional[OutputValidationEvidence]:
        """Return cached validation evidence for `descriptor` on target hardware, if present."""
        key = make_validation_key(descriptor, self.target_hardware)
        return self._validation_cache.get(key)

    def validate_graph_output(
        self,
        model: Any,
        sample_input: Any,
        descriptor: WorkloadDescriptor,
        rtol: float = DEFAULT_VALIDATION_RTOL,
        atol: float = DEFAULT_VALIDATION_ATOL,
    ) -> OutputValidationEvidence:
        """Perform controlled one-time eager-vs-Graph output equivalence validation.

        Caches and returns OutputValidationEvidence so subsequent production calls to
        `execute()` do NOT repeat expensive eager comparison.
        """
        key = make_validation_key(descriptor, self.target_hardware)
        normal_exec = self._get_normal_executor()
        graph_exec = self._get_graph_executor()
        ts = datetime.now(timezone.utc).isoformat()
        try:
            ref = normal_exec.run_once(model, sample_input)
            handle = graph_exec.capture(model, sample_input)
            got = graph_exec.replay_once(handle, sample_input)
            passed, max_abs, max_rel, err = self._output_comparator(ref, got, float(rtol), float(atol))
            ev = OutputValidationEvidence(
                workload_key=key,
                rtol=float(rtol),
                atol=float(atol),
                max_abs_diff=float(max_abs),
                max_rel_diff=float(max_rel),
                passed=bool(passed),
                validated_utc=ts,
                error_message=err,
            )
        except Exception as exc:  # noqa: BLE001
            ev = OutputValidationEvidence(
                workload_key=key,
                rtol=float(rtol),
                atol=float(atol),
                max_abs_diff=float("inf"),
                max_rel_diff=float("inf"),
                passed=False,
                validated_utc=ts,
                error_message=f"{type(exc).__name__}: {exc}",
            )
        self._validation_cache[key] = ev
        return ev

    def plan(
        self,
        descriptor: WorkloadDescriptor,
        profile_path: str | Path,
        allow_transfer: bool = False,
        allow_legacy_v1: bool = True,
    ) -> ExplainabilityRecord:
        """Load calibration, predict costs/intervals, assess confidence, and emit decision record."""
        loaded: LoadedCalibration = self.calibration_manager.load_profile(
            profile_path=profile_path,
            target_hardware=self.target_hardware,
            allow_transfer=allow_transfer,
            allow_legacy_v1=allow_legacy_v1,
        )
        profile = loaded.profile
        prediction = predict_latency(descriptor, profile)

        res_group: Optional[dict[str, ResidualDistribution]] = None
        if profile is not None and prediction is not None and prediction.residual_group_key is not None:
            res_group = profile.residual_distributions.get(prediction.residual_group_key)

        intervals: dict[str, PredictionInterval] = {}
        if prediction is not None:
            intervals[COMPONENT_NORMAL] = estimate_interval(
                COMPONENT_NORMAL,
                prediction.l_normal_ms,
                res_group.get(COMPONENT_NORMAL) if res_group is not None else None,
                n_min=self.n_min,
            )
            intervals[COMPONENT_GRAPH] = estimate_interval(
                COMPONENT_GRAPH,
                prediction.l_graph_ms,
                res_group.get(COMPONENT_GRAPH) if res_group is not None else None,
                n_min=self.n_min,
            )
            intervals[COMPONENT_SETUP] = estimate_interval(
                COMPONENT_SETUP,
                prediction.c_setup_ms,
                res_group.get(COMPONENT_SETUP) if res_group is not None else None,
                n_min=self.n_min,
            )

        confidence = assess_confidence(
            match_result=loaded.match_result,
            prediction=prediction,
            intervals=intervals,
            residual_group=res_group,
            profile_missing=(profile is None),
            n_min=self.n_min,
        )

        decision = decide_execution(
            descriptor=descriptor,
            prediction=prediction,
            intervals=intervals,
            confidence=confidence,
            expected_replays=descriptor.expected_replays,
            margin_fraction=self.margin_fraction,
        )

        return build_explainability_record(
            workload=descriptor,
            source_hardware=profile.hardware_profile if profile is not None else None,
            target_hardware=self.target_hardware,
            profile_id=profile.profile_id if profile is not None else None,
            profile_sha256=profile.profile_sha256 if profile is not None else None,
            prediction=prediction,
            intervals=intervals,
            decision=decision,
        )

    def execute(
        self,
        model: Any,
        inputs: Any,
        descriptor: WorkloadDescriptor,
        profile_path: str | Path,
        allow_transfer: bool = False,
        allow_legacy_v1: bool = True,
        is_repeatable: bool = True,
    ) -> ExecutionOutcome:
        """Select strategy via V5 plan and execute safely via existing executors.

        Enforces F-02:
        - CUDA Graph execution requires valid, passing cached OutputValidationEvidence.
        - Does NOT re-run eager comparison on every production call.
        - Missing, invalid, or failed evidence rejects Graph execution and falls back
          to Normal CUDA with `fallback_reason_code="GRAPH_OUTPUT_MISMATCH"`.
        """
        record = self.plan(
            descriptor=descriptor,
            profile_path=profile_path,
            allow_transfer=allow_transfer,
            allow_legacy_v1=allow_legacy_v1,
        )
        selected = record.decision.selected_strategy
        normal_exec = self._get_normal_executor()

        if selected != "CUDA Graph":
            output = normal_exec.run_once(model, inputs)
            return ExecutionOutcome(
                selected_strategy=selected,
                executed_strategy="Normal CUDA",
                runtime_fallback_occurred=False,
                fallback_reason_code=None,
                fallback_error_message=None,
                expected_replays=descriptor.expected_replays,
                output_validated=True,  # reference eager execution
                explainability=record,
                output_tensor=output,
            )

        # F-02 Gate: require valid passing cached eager-vs-Graph evidence before Graph execution
        evidence = self.get_validation_evidence(descriptor)
        if evidence is None or not evidence.is_valid_evidence() or not evidence.passed:
            reason_detail = (
                "Missing eager-vs-Graph output validation evidence."
                if evidence is None
                else (
                    f"Output validation evidence invalid."
                    if not evidence.is_valid_evidence()
                    else f"Graph output failed equivalence check (max_abs={evidence.max_abs_diff}, max_rel={evidence.max_rel_diff}): {evidence.error_message}"
                )
            )
            output = normal_exec.run_once(model, inputs)
            return ExecutionOutcome(
                selected_strategy=selected,
                executed_strategy="Normal CUDA",
                runtime_fallback_occurred=True,
                fallback_reason_code="GRAPH_OUTPUT_MISMATCH",
                fallback_error_message=reason_detail,
                expected_replays=descriptor.expected_replays,
                output_validated=False,
                explainability=record,
                output_tensor=output,
            )

        # Compatibility check prior to graph capture
        compat_checker = self._get_compat_checker()
        compat = compat_checker.check(model, inputs)
        if not getattr(compat, "compatible", False):
            output = normal_exec.run_once(model, inputs)
            return ExecutionOutcome(
                selected_strategy=selected,
                executed_strategy="Normal CUDA",
                runtime_fallback_occurred=True,
                fallback_reason_code="GRAPH_INCOMPATIBLE",
                fallback_error_message=str(getattr(compat, "reason", "Incompatible with CUDA Graph")),
                expected_replays=descriptor.expected_replays,
                output_validated=False,
                explainability=record,
                output_tensor=output,
            )

        # Capture phase (safe to fall back if capture raises)
        graph_exec = self._get_graph_executor()
        try:
            handle = graph_exec.capture(model, inputs)
        except Exception as exc:  # noqa: BLE001
            output = normal_exec.run_once(model, inputs)
            return ExecutionOutcome(
                selected_strategy=selected,
                executed_strategy="Normal CUDA",
                runtime_fallback_occurred=True,
                fallback_reason_code="GRAPH_CAPTURE_FAILURE",
                fallback_error_message=f"{type(exc).__name__}: {exc}",
                expected_replays=descriptor.expected_replays,
                output_validated=False,
                explainability=record,
                output_tensor=output,
            )

        # Replay phase (ONLY retry through Normal CUDA if is_repeatable=True)
        try:
            output = graph_exec.replay_once(handle, inputs)
        except Exception as exc:  # noqa: BLE001
            err_msg = f"{type(exc).__name__}: {exc}"
            if not is_repeatable:
                outcome = ExecutionOutcome(
                    selected_strategy=selected,
                    executed_strategy=None,
                    runtime_fallback_occurred=False,
                    fallback_reason_code="GRAPH_REPLAY_FAILURE",
                    fallback_error_message=err_msg,
                    expected_replays=descriptor.expected_replays,
                    output_validated=False,
                    explainability=record,
                    output_tensor=None,
                )
                raise V5ExecutionError(
                    f"CUDA Graph replay failed on non-repeatable workload; refusing blind retry: {err_msg}",
                    outcome=outcome,
                    cause=exc,
                ) from exc

            output = normal_exec.run_once(model, inputs)
            return ExecutionOutcome(
                selected_strategy=selected,
                executed_strategy="Normal CUDA",
                runtime_fallback_occurred=True,
                fallback_reason_code="GRAPH_REPLAY_FAILURE",
                fallback_error_message=err_msg,
                expected_replays=descriptor.expected_replays,
                output_validated=False,
                explainability=record,
                output_tensor=output,
            )

        return ExecutionOutcome(
            selected_strategy=selected,
            executed_strategy="CUDA Graph",
            runtime_fallback_occurred=False,
            fallback_reason_code=None,
            fallback_error_message=None,
            expected_replays=descriptor.expected_replays,
            output_validated=True,  # backed by cached OutputValidationEvidence
            explainability=record,
            output_tensor=output,
        )
