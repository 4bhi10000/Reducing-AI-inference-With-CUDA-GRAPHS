"""Clean adapter integrating the existing V5AdaptiveExecutor and PyTorch models."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from dashboard.services.hardware_service import LiveGPUStatus, NativeProfileMatch
from dashboard.services.result_service import save_dashboard_run
from dashboard.utils.validation import validate_live_workload_config
from engine.v5.contracts import (
    COMPONENT_GRAPH,
    COMPONENT_NORMAL,
    COMPONENT_SETUP,
    ExplainabilityRecord,
    V5HardwareFingerprint,
    WorkloadDescriptor,
)
from engine.v5.v5_executor import OutputValidationEvidence, V5AdaptiveExecutor


@dataclass(frozen=True)
class PreExecutionCheck:
    valid: bool
    profile_loaded: bool
    hardware_match_status: str
    calibration_sufficient: bool
    workload_compatible: bool
    compat_reason: str
    descriptor: Optional[WorkloadDescriptor]
    plan_record: Optional[ExplainabilityRecord]
    warnings: list[str]
    error_message: str = ""


def _build_descriptor(variant_name: str, batch_size: int, expected_replays: int) -> WorkloadDescriptor:
    import torch
    from models.variants import get_extended_variants

    vmap = {v.variant_name: v for v in get_extended_variants()}
    if variant_name not in vmap:
        raise ValueError(f"Unknown architecture variant: {variant_name!r}")
    spec = vmap[variant_name]
    model = spec.model_factory()
    param_count = sum(p.numel() for p in model.parameters())
    x_cpu = spec.input_factory(batch_size, torch.device("cpu"))
    shape = tuple(int(d) for d in x_cpu.shape)
    elems = int(x_cpu.numel())
    dtype_str = str(x_cpu.dtype)
    del model, x_cpu

    fam_sig = {
        "mlp_baseline": ("mlp", "MLP:512->512->512->512->10"),
        "cnn_baseline": ("cnn", "CNN:3x32x32->C32->10"),
        "transformer_baseline": ("transformer", "Transformer:L2_D128_H4_S64->10"),
    }
    fam, sig = fam_sig[variant_name]
    return WorkloadDescriptor(
        workload_family=fam,
        model_signature=sig,
        architecture_variant=variant_name,
        input_shape=shape,
        batch_size=batch_size,
        dtype=dtype_str,
        parameter_count=param_count,
        input_elements=elems,
        expected_replays=expected_replays,
    )


def plan_workload(
    gpu_status: LiveGPUStatus,
    profile_match: NativeProfileMatch,
    variant_name: str,
    batch_size: int,
    expected_replays: int,
    warmup_iterations: int,
    trials: int,
) -> PreExecutionCheck:
    """Validate configuration and run CPU-side V5 planning (no GPU workloads executed)."""
    val = validate_live_workload_config(
        variant_name=variant_name,
        batch_size=batch_size,
        expected_replays=expected_replays,
        warmup_iterations=warmup_iterations,
        trials=trials,
        max_gpu_batch=profile_match.max_safe_batch_size,
    )
    if not val.valid:
        return PreExecutionCheck(
            valid=False,
            profile_loaded=False,
            hardware_match_status="INVALID_CONFIG",
            calibration_sufficient=False,
            workload_compatible=False,
            compat_reason=val.reason,
            descriptor=None,
            plan_record=None,
            warnings=[],
            error_message=val.reason,
        )

    warnings: list[str] = []
    descriptor = _build_descriptor(variant_name, batch_size, expected_replays)
    v5_exec = V5AdaptiveExecutor(target_hardware=gpu_status.fingerprint)

    # Use ONLY matching native profile; if none exists, pass non-existent sentinel so V5 enforces LOW fallback
    effective_profile = (
        profile_match.profile_path
        if (profile_match.found and profile_match.profile_path is not None)
        else Path("__no_native_profile_available__.json")
    )
    if not profile_match.found:
        warnings.append(profile_match.message)
    elif not profile_match.checksum_valid:
        warnings.append(profile_match.message)

    record = v5_exec.plan(
        descriptor=descriptor,
        profile_path=effective_profile,
        allow_transfer=False,
        allow_legacy_v1=False,
    )
    conf = record.decision.confidence
    if conf.level != "HIGH":
        warnings.append(
            f"V5 Confidence is {conf.level} ({', '.join(conf.blocking_reasons) or record.decision.reason_code}); "
            "Normal CUDA will be selected."
        )

    return PreExecutionCheck(
        valid=True,
        profile_loaded=bool(profile_match.found and record.profile_id is not None),
        hardware_match_status=conf.hardware_match_status,
        calibration_sufficient=conf.has_sufficient_residuals,
        workload_compatible=True,
        compat_reason="Static-shape PyTorch model eligible for V5 planning",
        descriptor=descriptor,
        plan_record=record,
        warnings=warnings,
    )


def execute_live_workload(
    gpu_status: LiveGPUStatus,
    profile_match: NativeProfileMatch,
    variant_name: str,
    batch_size: int,
    expected_replays: int,
    warmup_iterations: int,
    trials: int,
    runs_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Execute a live workload through V5AdaptiveExecutor ONLY upon explicit user Run."""
    import numpy as np
    import torch

    from engine.compatibility_checker import CompatibilityChecker
    from engine.cuda_graph_executor import CUDAGraphExecutor
    from engine.normal_cuda_executor import NormalCUDAExecutor
    from models.variants import get_extended_variants

    pre = plan_workload(
        gpu_status=gpu_status,
        profile_match=profile_match,
        variant_name=variant_name,
        batch_size=batch_size,
        expected_replays=expected_replays,
        warmup_iterations=warmup_iterations,
        trials=trials,
    )
    if not pre.valid or pre.descriptor is None or pre.plan_record is None:
        raise ValueError(pre.error_message or "Invalid workload configuration.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable on this system; cannot run live GPU execution.")

    run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    device = torch.device("cuda")
    vmap = {v.variant_name: v for v in get_extended_variants()}
    spec = vmap[variant_name]

    normal_exec = NormalCUDAExecutor()
    graph_exec = CUDAGraphExecutor(post_capture_warmup_replays=3)
    compat_checker = CompatibilityChecker()
    v5_exec = V5AdaptiveExecutor(
        target_hardware=gpu_status.fingerprint,
        compat_checker=compat_checker,
        normal_executor=normal_exec,
        graph_executor=graph_exec,
    )

    effective_profile = (
        profile_match.profile_path
        if (profile_match.found and profile_match.profile_path is not None)
        else Path("__no_native_profile_available__.json")
    )

    model = None
    x = None
    handle = None
    status = "SUCCESS"
    err_msg = None
    val_ev: Optional[OutputValidationEvidence] = None
    outcome = None
    actual_normal_ms: Optional[float] = None
    actual_graph_cached_ms: Optional[float] = None
    actual_capture_ms: Optional[float] = None
    actual_graph_e2e_ms: Optional[float] = None
    speedup: Optional[float] = None
    compat_ok = False
    compat_msg = ""

    try:
        model = spec.model_factory().to(device).eval()
        x = spec.input_factory(batch_size, device)

        # Warm up eager CUDA kernels, cuBLAS/cuDNN handles, and workspaces BEFORE any Graph capture
        with torch.inference_mode():
            for _ in range(warmup_iterations):
                model(x)
        torch.cuda.synchronize(device)

        compat_res = compat_checker.check(model, x)
        compat_ok = bool(getattr(compat_res, "compatible", False))
        compat_msg = str(getattr(compat_res, "reason", "Compatible" if compat_ok else "Incompatible"))

        if compat_ok:
            val_ev = v5_exec.validate_graph_output(model, x, pre.descriptor)

        outcome = v5_exec.execute(
            model=model,
            inputs=x,
            descriptor=pre.descriptor,
            profile_path=effective_profile,
            allow_transfer=False,
            allow_legacy_v1=False,
        )

        # Measure Normal CUDA across `trials` repetitions of N
        nw_list = []
        gw_list = []
        capture_ms: Optional[float] = None
        if compat_ok and outcome.executed_strategy == "CUDA Graph":
            handle = graph_exec.capture(model, x)
            capture_ms = float(handle.capture_time_ms)
            for t in range(1, trials + 1):
                jobs = [
                    ("normal", lambda: normal_exec.run_n(model, x, expected_replays)),
                    ("graph", lambda: graph_exec.replay_n(handle, expected_replays, x)),
                ]
                if t % 2 == 0:
                    jobs.reverse()
                res = {name: normal_exec.measure_fn(fn, device) for name, fn in jobs}
                nw_list.append(res["normal"][0])
                gw_list.append(res["graph"][0])
            actual_normal_ms = float(np.median(nw_list))
            actual_graph_cached_ms = float(np.median(gw_list))
            actual_capture_ms = capture_ms
            actual_graph_e2e_ms = capture_ms + actual_graph_cached_ms
            speedup = actual_normal_ms / actual_graph_e2e_ms if actual_graph_e2e_ms > 0 else None
        else:
            for _ in range(trials):
                nw, _ = normal_exec.measure_fn(lambda: normal_exec.run_n(model, x, expected_replays), device)
                nw_list.append(nw)
            actual_normal_ms = float(np.median(nw_list))

        if outcome.runtime_fallback_occurred:
            status = "SAFE_FALLBACK"
            err_msg = outcome.fallback_error_message
        else:
            status = "COMPLETED"

    except torch.cuda.OutOfMemoryError as oom:
        status = "FAILED"
        err_msg = f"CUDA Out of Memory: {oom}"
        actual_normal_ms = actual_graph_cached_ms = actual_capture_ms = actual_graph_e2e_ms = speedup = None
    except Exception as exc:
        import traceback

        status = "FAILED"
        err_msg = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        actual_normal_ms = actual_graph_cached_ms = actual_capture_ms = actual_graph_e2e_ms = speedup = None
    finally:
        if handle is not None:
            del handle
        if x is not None:
            del x
        if model is not None:
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rec = outcome.explainability if outcome is not None else pre.plan_record
    dec = rec.decision
    conf = dec.confidence

    result_record = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_fingerprint": gpu_status.fingerprint.to_dict(),
        "software_env": {
            "python_version": gpu_status.python_version,
            "pytorch_version": gpu_status.pytorch_version,
            "cuda_runtime_version": gpu_status.cuda_runtime_version,
            "driver_version": gpu_status.driver_version,
        },
        "profile_checksum": profile_match.actual_sha256,
        "profile_id": rec.profile_id,
        "workload": rec.workload.to_dict(),
        "compatibility": {"compatible": compat_ok, "reason": compat_msg},
        "validation_evidence": val_ev.to_dict() if val_ev is not None else None,
        "prediction": rec.prediction.to_dict() if rec.prediction is not None else None,
        "intervals": {k: v.to_dict() for k, v in rec.intervals.items()},
        "decision": {
            "selected_strategy": dec.selected_strategy,
            "decision_category": dec.decision_category,
            "reason_code": dec.reason_code,
            "confidence_level": conf.level,
            "hardware_match_status": conf.hardware_match_status,
            "blocking_reasons": list(conf.blocking_reasons),
            "t_normal_lower_ms": dec.t_normal_lower_ms,
            "t_normal_upper_ms": dec.t_normal_upper_ms,
            "t_graph_lower_ms": dec.t_graph_lower_ms,
            "t_graph_upper_ms": dec.t_graph_upper_ms,
            "safety_margin_ms": dec.safety_margin_ms,
            "conservative_inequality_passed": dec.conservative_inequality_passed,
            "human_explanation": rec.human_explanation,
        },
        "execution": {
            "status": status,
            "error_message": err_msg,
            "executed_strategy": outcome.executed_strategy if outcome is not None else None,
            "runtime_fallback_occurred": outcome.runtime_fallback_occurred if outcome is not None else False,
            "fallback_reason_code": outcome.fallback_reason_code if outcome is not None else None,
            "output_validated": outcome.output_validated if outcome is not None else False,
            "warmup_iterations": warmup_iterations,
            "trials": trials,
            "actual_normal_ms": actual_normal_ms,
            "actual_capture_ms": actual_capture_ms,
            "actual_graph_cached_ms": actual_graph_cached_ms,
            "actual_graph_e2e_ms": actual_graph_e2e_ms,
            "speedup": speedup,
        },
    }

    saved_path = save_dashboard_run(result_record, runs_dir=runs_dir) if runs_dir else save_dashboard_run(result_record)
    result_record["saved_path"] = str(saved_path)
    return result_record
