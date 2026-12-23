"""Model Inference Lab service: Pretrained Image Classification & Synthetic Workload Lab."""

from __future__ import annotations

import io
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from dashboard.services.hardware_service import LiveGPUStatus, NativeProfileMatch
from dashboard.services.result_service import save_dashboard_run
from dashboard.services.v5_adapter import execute_live_workload, plan_workload

ALLOWED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
ALLOWED_CHECKPOINT_EXTENSIONS = (".pt", ".pth", ".ckpt")
MAX_CHECKPOINT_BYTES = 250 * 1024 * 1024  # 250 MiB

IMAGE_MODELS = {
    "ResNet-18 (torchvision)": "resnet18",
    "MobileNetV3-Small (torchvision)": "mobilenet_v3_small",
}


@dataclass(frozen=True)
class TorchvisionAvailability:
    available: bool
    version: str
    error_message: str = ""
    setup_command: str = "pip install torchvision pillow"


def check_torchvision_availability() -> TorchvisionAvailability:
    """Check whether torchvision and PIL are installed and compatible without modifying env."""
    try:
        import PIL
        import torchvision

        return TorchvisionAvailability(
            available=True,
            version=str(getattr(torchvision, "__version__", "unknown")),
        )
    except Exception as exc:
        return TorchvisionAvailability(
            available=False,
            version="N/A",
            error_message=f"{type(exc).__name__}: {exc}",
        )


def validate_checkpoint_upload(filename: str, data_bytes: bytes) -> tuple[bool, str]:
    """Validate uploaded checkpoint file extension and size safely."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_CHECKPOINT_EXTENSIONS:
        return False, f"Unsupported checkpoint extension '{ext}'. Allowed: {', '.join(ALLOWED_CHECKPOINT_EXTENSIONS)}."
    if not data_bytes:
        return False, "Uploaded checkpoint file is empty."
    if len(data_bytes) > MAX_CHECKPOINT_BYTES:
        return False, f"Checkpoint exceeds maximum allowed size ({MAX_CHECKPOINT_BYTES // (1024**2)} MiB)."
    return True, "OK"


def _build_tv_model_and_meta(arch_key: str, checkpoint_bytes: Optional[bytes] = None, checkpoint_name: Optional[str] = None):
    """Instantiate torchvision model with official pretrained weights or validated checkpoint."""
    import torch
    import torchvision.models as tv_models

    if arch_key == "resnet18":
        weights_enum = tv_models.ResNet18_Weights.DEFAULT
        factory = tv_models.resnet18
    elif arch_key == "mobilenet_v3_small":
        weights_enum = tv_models.MobileNet_V3_Small_Weights.DEFAULT
        factory = tv_models.mobilenet_v3_small
    else:
        raise ValueError(f"Unsupported image classification architecture: {arch_key!r}")

    categories = list(weights_enum.meta.get("categories", []))
    preprocess = weights_enum.transforms()

    if checkpoint_bytes is not None:
        ok, msg = validate_checkpoint_upload(checkpoint_name or "ckpt.pt", checkpoint_bytes)
        if not ok:
            raise ValueError(msg)
        model = factory(weights=None)
        try:
            payload = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ValueError(f"Failed to safely load checkpoint (weights_only=True): {type(exc).__name__}: {exc}") from exc

        if isinstance(payload, dict):
            if "state_dict" in payload and isinstance(payload["state_dict"], dict):
                state_dict = payload["state_dict"]
            elif "model_state_dict" in payload and isinstance(payload["model_state_dict"], dict):
                state_dict = payload["model_state_dict"]
            else:
                state_dict = payload
        else:
            raise ValueError("Checkpoint must be a state_dict dictionary (or contain 'state_dict'/'model_state_dict').")

        cleaned = {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}
        try:
            model.load_state_dict(cleaned, strict=True)
        except Exception as exc:
            raise ValueError(f"Checkpoint incompatible with {arch_key}: {exc}") from exc
        weight_status = f"Custom Uploaded Checkpoint ({checkpoint_name}; unverified provenance)"
    else:
        model = factory(weights=weights_enum)
        weight_status = f"Official torchvision pretrained ({weights_enum.__class__.__name__}.{weights_enum.name})"

    return model, preprocess, categories, weight_status


def run_image_classification_experiment(
    image_bytes: bytes,
    arch_key: str,
    device_choice: str,
    exec_mode: str,
    repetitions: int,
    warmup_iterations: int,
    trials: int,
    gpu_status: LiveGPUStatus,
    checkpoint_bytes: Optional[bytes] = None,
    checkpoint_name: Optional[str] = None,
    runs_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run real pretrained (or validated checkpoint) image classification + optional CUDA Graph comparison."""
    import numpy as np
    import torch
    from PIL import Image

    from engine.cuda_graph_executor import CUDAGraphExecutor
    from engine.normal_cuda_executor import NormalCUDAExecutor

    if device_choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is unavailable.")

    run_id = f"img_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    device = torch.device(device_choice)

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    model, preprocess, categories, weight_status = _build_tv_model_and_meta(
        arch_key, checkpoint_bytes=checkpoint_bytes, checkpoint_name=checkpoint_name
    )

    x_tensor = preprocess(img).unsqueeze(0)  # [1, 3, 224, 224]
    input_shape = list(x_tensor.shape)
    param_count = sum(p.numel() for p in model.parameters())

    normal_ms: Optional[float] = None
    graph_replay_ms: Optional[float] = None
    capture_ms: Optional[float] = None
    graph_e2e_ms: Optional[float] = None
    speedup: Optional[float] = None
    throughput_normal: Optional[float] = None
    throughput_graph: Optional[float] = None
    peak_vram_mb: Optional[float] = None
    output_validated: Optional[bool] = None
    max_abs_diff: Optional[float] = None
    status = "COMPLETED"
    err_msg: Optional[str] = None
    top5: list[dict[str, Any]] = []
    executed_strategy = "Normal PyTorch (CPU)" if device_choice == "cpu" else "Normal CUDA"

    model = model.to(device).eval()
    x_dev = x_tensor.to(device)
    handle = None

    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        # Warmup outside capture
        with torch.inference_mode():
            for _ in range(warmup_iterations):
                _ = model(x_dev)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        # Predictions from reference eager pass
        with torch.inference_mode():
            logits = model(x_dev)
            probs = torch.softmax(logits[0], dim=0)
            top_probs, top_idxs = torch.topk(probs, k=min(5, probs.numel()))
            for p_val, idx_val in zip(top_probs.tolist(), top_idxs.tolist()):
                label = categories[idx_val] if idx_val < len(categories) else f"class_{idx_val}"
                top5.append({"class_id": int(idx_val), "label": label, "confidence_pct": round(100.0 * float(p_val), 2)})

        normal_exec = NormalCUDAExecutor()
        graph_exec = CUDAGraphExecutor(post_capture_warmup_replays=3)

        def _measure_normal_cpu() -> float:
            t0 = time.perf_counter()
            with torch.inference_mode():
                for _ in range(repetitions):
                    _ = model(x_dev)
            return (time.perf_counter() - t0) * 1000.0

        if exec_mode == "Normal" or device.type != "cuda":
            times = []
            for _ in range(trials):
                if device.type == "cuda":
                    w_ms, _ = normal_exec.measure_fn(lambda: normal_exec.run_n(model, x_dev, repetitions), device)
                    times.append(w_ms)
                else:
                    times.append(_measure_normal_cpu())
            normal_ms = float(np.median(times))
            throughput_normal = (1000.0 * repetitions / normal_ms) if normal_ms > 0 else None
            output_validated = True
        else:
            # CUDA Graph or Compare Both on CUDA
            ref_out = normal_exec.run_once(model, x_dev).clone()
            handle = graph_exec.capture(model, x_dev)
            got_out = graph_exec.replay_once(handle, x_dev)
            torch.cuda.synchronize(device)
            diff = (ref_out - got_out).abs()
            max_abs_diff = float(diff.max().item()) if diff.numel() > 0 else 0.0
            try:
                torch.testing.assert_close(got_out, ref_out, rtol=1e-4, atol=1e-5)
                output_validated = True
            except AssertionError as exc:
                output_validated = False
                raise RuntimeError(f"GRAPH_OUTPUT_MISMATCH (max_abs_diff={max_abs_diff:.6e}): {exc}") from exc

            capture_ms = float(handle.capture_time_ms)
            if exec_mode == "CUDA Graph":
                executed_strategy = "CUDA Graph"
                gw_list = []
                for _ in range(trials):
                    gw, _ = normal_exec.measure_fn(lambda: graph_exec.replay_n(handle, repetitions, x_dev), device)
                    gw_list.append(gw)
                graph_replay_ms = float(np.median(gw_list))
                graph_e2e_ms = capture_ms + graph_replay_ms
                throughput_graph = (1000.0 * repetitions / graph_e2e_ms) if graph_e2e_ms > 0 else None
            else:
                executed_strategy = "Compare Both (Normal vs CUDA Graph)"
                nw_list, gw_list = [], []
                for t in range(1, trials + 1):
                    jobs = [
                        ("normal", lambda: normal_exec.run_n(model, x_dev, repetitions)),
                        ("graph", lambda: graph_exec.replay_n(handle, repetitions, x_dev)),
                    ]
                    if t % 2 == 0:
                        jobs.reverse()
                    res = {name: normal_exec.measure_fn(fn, device) for name, fn in jobs}
                    nw_list.append(res["normal"][0])
                    gw_list.append(res["graph"][0])
                normal_ms = float(np.median(nw_list))
                graph_replay_ms = float(np.median(gw_list))
                graph_e2e_ms = capture_ms + graph_replay_ms
                speedup = (normal_ms / graph_e2e_ms) if graph_e2e_ms > 0 else None
                throughput_normal = (1000.0 * repetitions / normal_ms) if normal_ms > 0 else None
                throughput_graph = (1000.0 * repetitions / graph_e2e_ms) if graph_e2e_ms > 0 else None

        if device.type == "cuda":
            peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)

    except torch.cuda.OutOfMemoryError as oom:
        status = "FAILED"
        err_msg = f"CUDA Out of Memory: {oom}"
        normal_ms = graph_replay_ms = capture_ms = graph_e2e_ms = speedup = None
    except Exception as exc:
        status = "FAILED"
        err_msg = f"{type(exc).__name__}: {exc}"
        normal_ms = graph_replay_ms = capture_ms = graph_e2e_ms = speedup = None
    finally:
        if handle is not None:
            del handle
        del x_dev, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    record = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "lab_mode": "image_classification",
        "experimental_notice": "Experimental live image inference benchmark (not part of calibrated V5 workload registry; confidence is N/A / uncalibrated).",
        "gpu_fingerprint": gpu_status.fingerprint.to_dict(),
        "workload": {
            "architecture_variant": arch_key,
            "input_shape": input_shape,
            "batch_size": 1,
            "parameter_count": param_count,
            "expected_replays": repetitions,
            "weight_status": weight_status,
            "device": device_choice,
        },
        "decision": {
            "confidence_level": "Uncalibrated (Experimental)",
            "selected_strategy": exec_mode,
        },
        "predictions": {"top1": top5[0] if top5 else None, "top5": top5},
        "execution": {
            "status": status,
            "error_message": err_msg,
            "executed_strategy": executed_strategy if status == "COMPLETED" else None,
            "actual_normal_ms": normal_ms,
            "actual_capture_ms": capture_ms,
            "actual_graph_cached_ms": graph_replay_ms,
            "actual_graph_e2e_ms": graph_e2e_ms,
            "speedup": speedup,
            "throughput_normal_ips": throughput_normal,
            "throughput_graph_ips": throughput_graph,
            "peak_vram_mb": peak_vram_mb,
            "output_validated": output_validated,
            "max_abs_diff": max_abs_diff,
        },
    }
    saved = save_dashboard_run(record, runs_dir=runs_dir) if runs_dir else save_dashboard_run(record)
    record["saved_path"] = str(saved)
    return record


def run_synthetic_lab_workload(
    gpu_status: LiveGPUStatus,
    profile_match: NativeProfileMatch,
    variant_name: str,
    batch_size: int,
    expected_replays: int,
    warmup_iterations: int,
    trials: int,
    execution_method: str,
    runs_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run synthetic tensor workload via Adaptive Selection (V5 engine) or direct Normal/Graph mode."""
    if execution_method == "Adaptive Selection":
        res = execute_live_workload(
            gpu_status=gpu_status,
            profile_match=profile_match,
            variant_name=variant_name,
            batch_size=batch_size,
            expected_replays=expected_replays,
            warmup_iterations=warmup_iterations,
            trials=trials,
            runs_dir=runs_dir,
        )
        ex = res["execution"]
        total_samples = batch_size * expected_replays
        ex["throughput_normal_sps"] = (1000.0 * total_samples / ex["actual_normal_ms"]) if ex.get("actual_normal_ms") else None
        ex["throughput_graph_sps"] = (1000.0 * total_samples / ex["actual_graph_e2e_ms"]) if ex.get("actual_graph_e2e_ms") else None
        return res

    # Direct Normal CUDA or CUDA Graph benchmarking (explicitly labeled experimental override)
    import numpy as np
    import torch

    from engine.compatibility_checker import CompatibilityChecker
    from engine.cuda_graph_executor import CUDAGraphExecutor
    from engine.normal_cuda_executor import NormalCUDAExecutor
    from models.variants import get_extended_variants

    pre = plan_workload(gpu_status, profile_match, variant_name, batch_size, expected_replays, warmup_iterations, trials)
    if not pre.valid or pre.descriptor is None or pre.plan_record is None:
        raise ValueError(pre.error_message or "Invalid workload configuration.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    run_id = f"lab_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    device = torch.device("cuda")
    vmap = {v.variant_name: v for v in get_extended_variants()}
    spec = vmap[variant_name]
    normal_exec = NormalCUDAExecutor()
    graph_exec = CUDAGraphExecutor(post_capture_warmup_replays=3)
    compat_checker = CompatibilityChecker()

    model = spec.model_factory().to(device).eval()
    x = spec.input_factory(batch_size, device)
    handle = None
    status = "COMPLETED"
    err_msg = None
    normal_ms = graph_cached_ms = capture_ms = graph_e2e_ms = speedup = peak_vram_mb = None
    output_validated = False
    compat_ok = False
    compat_msg = ""

    try:
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            for _ in range(warmup_iterations):
                model(x)
        torch.cuda.synchronize(device)

        compat_res = compat_checker.check(model, x)
        compat_ok = bool(getattr(compat_res, "compatible", False))
        compat_msg = str(getattr(compat_res, "reason", ""))

        if execution_method == "Normal CUDA":
            nw_list = [normal_exec.measure_fn(lambda: normal_exec.run_n(model, x, expected_replays), device)[0] for _ in range(trials)]
            normal_ms = float(np.median(nw_list))
            output_validated = True
        else:
            if not compat_ok:
                raise RuntimeError(f"CUDA Graph incompatible: {compat_msg}")
            ref = normal_exec.run_once(model, x).clone()
            handle = graph_exec.capture(model, x)
            got = graph_exec.replay_once(handle, x)
            torch.cuda.synchronize(device)
            torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)
            output_validated = True
            capture_ms = float(handle.capture_time_ms)
            nw_list, gw_list = [], []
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
            normal_ms = float(np.median(nw_list))
            graph_cached_ms = float(np.median(gw_list))
            graph_e2e_ms = capture_ms + graph_cached_ms
            speedup = normal_ms / graph_e2e_ms if graph_e2e_ms > 0 else None

        peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
    except torch.cuda.OutOfMemoryError as oom:
        status = "FAILED"
        err_msg = f"CUDA Out of Memory: {oom}"
        normal_ms = graph_cached_ms = capture_ms = graph_e2e_ms = speedup = None
    except Exception as exc:
        status = "FAILED"
        err_msg = f"{type(exc).__name__}: {exc}"
        normal_ms = graph_cached_ms = capture_ms = graph_e2e_ms = speedup = None
    finally:
        if handle is not None:
            del handle
        del x, model
        torch.cuda.empty_cache()

    rec = pre.plan_record
    dec = rec.decision
    total_samples = batch_size * expected_replays
    record = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "lab_mode": "synthetic_tensor_manual",
        "gpu_fingerprint": gpu_status.fingerprint.to_dict(),
        "profile_checksum": profile_match.actual_sha256,
        "profile_id": rec.profile_id,
        "workload": rec.workload.to_dict(),
        "compatibility": {"compatible": compat_ok, "reason": compat_msg},
        "decision": {
            "selected_strategy": execution_method,
            "confidence_level": dec.confidence.level,
            "reason_code": f"MANUAL_OVERRIDE ({dec.reason_code})",
            "t_normal_lower_ms": dec.t_normal_lower_ms,
            "t_normal_upper_ms": dec.t_normal_upper_ms,
            "t_graph_lower_ms": dec.t_graph_lower_ms,
            "t_graph_upper_ms": dec.t_graph_upper_ms,
            "safety_margin_ms": dec.safety_margin_ms,
            "human_explanation": f"Manual execution mode '{execution_method}' selected. Adaptive engine reference: {rec.human_explanation}",
        },
        "execution": {
            "status": status,
            "error_message": err_msg,
            "executed_strategy": execution_method if status == "COMPLETED" else None,
            "runtime_fallback_occurred": False,
            "fallback_reason_code": None,
            "output_validated": output_validated,
            "warmup_iterations": warmup_iterations,
            "trials": trials,
            "actual_normal_ms": normal_ms,
            "actual_capture_ms": capture_ms,
            "actual_graph_cached_ms": graph_cached_ms,
            "actual_graph_e2e_ms": graph_e2e_ms,
            "speedup": speedup,
            "throughput_normal_sps": (1000.0 * total_samples / normal_ms) if normal_ms else None,
            "throughput_graph_sps": (1000.0 * total_samples / graph_e2e_ms) if graph_e2e_ms else None,
            "peak_vram_mb": peak_vram_mb,
        },
    }
    saved = save_dashboard_run(record, runs_dir=runs_dir) if runs_dir else save_dashboard_run(record)
    record["saved_path"] = str(saved)
    return record
