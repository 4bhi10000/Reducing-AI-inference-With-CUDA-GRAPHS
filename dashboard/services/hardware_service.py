"""GPU hardware detection and live nvidia-smi telemetry service."""

from __future__ import annotations

import hashlib
import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from dashboard.config import NATIVE_PROFILES
from engine.v5.contracts import V5HardwareFingerprint


@dataclass(frozen=True)
class LiveGPUStatus:
    cuda_available: bool
    gpu_name: str
    architecture_label: str
    compute_capability: str
    total_vram_mb: Optional[int]
    free_vram_mb: Optional[float]
    used_vram_mb: Optional[float]
    cuda_runtime_version: str
    pytorch_version: str
    python_version: str
    driver_version: str
    gpu_util_pct: Optional[float]
    temperature_c: Optional[float]
    power_draw_w: Optional[float]
    sm_clock_mhz: Optional[float]
    mem_clock_mhz: Optional[float]
    telemetry_available: bool
    timestamp_utc: str
    fingerprint: V5HardwareFingerprint


@dataclass(frozen=True)
class NativeProfileMatch:
    found: bool
    gpu_slug: Optional[str]
    profile_path: Optional[Path]
    actual_sha256: Optional[str]
    expected_sha256: Optional[str]
    checksum_valid: bool
    max_safe_batch_size: int
    message: str


def _parse_float(val: str) -> Optional[float]:
    v = val.strip()
    if not v or v in ("N/A", "[N/A]", "None", "[Not Supported]"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _arch_from_cc(cc: str) -> str:
    if cc.startswith("8."):
        return "Ampere"
    if cc.startswith("9."):
        return "Hopper"
    if cc.startswith("12."):
        return "Blackwell"
    if cc.startswith("7.5"):
        return "Turing"
    if cc.startswith("7.0"):
        return "Volta"
    return "Unknown"


def query_nvidia_smi() -> dict[str, Any]:
    """Query nvidia-smi safely; returns empty/N/A fields on failure."""
    try:
        out = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,temperature.gpu,utilization.gpu,memory.used,memory.free,memory.total,power.draw,clocks.sm,clocks.mem",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3.0,
            )
            .strip()
            .splitlines()[0]
        )
        parts = [p.strip() for p in out.split(",")]
        if len(parts) != 10:
            return {"available": False}
        return {
            "available": True,
            "name": parts[0],
            "driver_version": parts[1] if parts[1] else "N/A",
            "temperature_c": _parse_float(parts[2]),
            "gpu_util_pct": _parse_float(parts[3]),
            "mem_used_mib": _parse_float(parts[4]),
            "mem_free_mib": _parse_float(parts[5]),
            "mem_total_mib": _parse_float(parts[6]),
            "power_draw_w": _parse_float(parts[7]),
            "sm_clock_mhz": _parse_float(parts[8]),
            "mem_clock_mhz": _parse_float(parts[9]),
        }
    except Exception:
        return {"available": False}


def get_live_gpu_status() -> LiveGPUStatus:
    """Detect current GPU and environment metadata without running CUDA workloads."""
    import torch

    smi = query_nvidia_smi()
    cuda_ok = bool(torch.cuda.is_available())
    py_ver = platform.python_version()
    torch_ver = str(torch.__version__)
    cuda_rt = str(torch.version.cuda or "N/A")

    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        cc = f"{props.major}.{props.minor}"
        gpu_name = str(props.name)
        total_mb = int(round(props.total_memory / (1024**2)))
        try:
            free_b, total_b = torch.cuda.mem_get_info(0)
            free_mb = round(free_b / (1024**2), 1)
            used_mb = round((total_b - free_b) / (1024**2), 1)
        except Exception:
            free_mb = smi.get("mem_free_mib")
            used_mb = smi.get("mem_used_mib")
        dev_type = "cuda"
        dev_idx = 0
    else:
        cc = "N/A"
        gpu_name = smi.get("name", "CPU / No CUDA Device")
        total_mb = int(smi["mem_total_mib"]) if smi.get("mem_total_mib") is not None else 0
        free_mb = smi.get("mem_free_mib")
        used_mb = smi.get("mem_used_mib")
        dev_type = "cpu"
        dev_idx = 0

    driver_ver = str(smi.get("driver_version", "N/A"))
    fp = V5HardwareFingerprint(
        gpu_name=gpu_name,
        compute_capability=cc,
        total_vram_mb=total_mb,
        pytorch_version=torch_ver,
        cuda_runtime_version=cuda_rt,
        device_index=dev_idx,
        device_type=dev_type,
        driver_version=None if driver_ver == "N/A" else driver_ver,
        python_version=py_ver,
    )

    return LiveGPUStatus(
        cuda_available=cuda_ok,
        gpu_name=gpu_name,
        architecture_label=_arch_from_cc(cc) if cc != "N/A" else "N/A",
        compute_capability=cc,
        total_vram_mb=total_mb if total_mb > 0 else None,
        free_vram_mb=smi.get("mem_free_mib") if smi.get("mem_free_mib") is not None else free_mb,
        used_vram_mb=smi.get("mem_used_mib") if smi.get("mem_used_mib") is not None else used_mb,
        cuda_runtime_version=cuda_rt,
        pytorch_version=torch_ver,
        python_version=py_ver,
        driver_version=driver_ver,
        gpu_util_pct=smi.get("gpu_util_pct"),
        temperature_c=smi.get("temperature_c"),
        power_draw_w=smi.get("power_draw_w"),
        sm_clock_mhz=smi.get("sm_clock_mhz"),
        mem_clock_mhz=smi.get("mem_clock_mhz"),
        telemetry_available=bool(smi.get("available")),
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        fingerprint=fp,
    )


def find_matching_native_profile(gpu_status: LiveGPUStatus) -> NativeProfileMatch:
    """Find ONLY the matching native frozen profile for the detected GPU.

    Never returns another GPU's profile.
    """
    if not gpu_status.cuda_available:
        return NativeProfileMatch(
            found=False,
            gpu_slug=None,
            profile_path=None,
            actual_sha256=None,
            expected_sha256=None,
            checksum_valid=False,
            max_safe_batch_size=64,
            message="CUDA is unavailable on this machine; V5 safety fallback (Normal CUDA) applies.",
        )

    for slug, info in NATIVE_PROFILES.items():
        if info["gpu_match_substring"].lower() in gpu_status.gpu_name.lower():
            ppath: Path = info["profile_path"]
            if not ppath.exists():
                return NativeProfileMatch(
                    found=False,
                    gpu_slug=slug,
                    profile_path=ppath,
                    actual_sha256=None,
                    expected_sha256=info["expected_sha256"],
                    checksum_valid=False,
                    max_safe_batch_size=info["max_safe_batch_size"],
                    message=f"Matched GPU '{gpu_status.gpu_name}', but frozen profile file is missing at {ppath}.",
                )
            actual_sha = hashlib.sha256(ppath.read_bytes()).hexdigest().upper()
            expected_sha = info["expected_sha256"].upper()
            ok = actual_sha == expected_sha
            return NativeProfileMatch(
                found=True,
                gpu_slug=slug,
                profile_path=ppath,
                actual_sha256=actual_sha,
                expected_sha256=expected_sha,
                checksum_valid=ok,
                max_safe_batch_size=info["max_safe_batch_size"],
                message=(
                    f"Native frozen profile verified for {info['label']}."
                    if ok
                    else f"Checksum mismatch on {ppath}: expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
                ),
            )

    return NativeProfileMatch(
        found=False,
        gpu_slug=None,
        profile_path=None,
        actual_sha256=None,
        expected_sha256=None,
        checksum_valid=False,
        max_safe_batch_size=64,
        message=(
            f"No native frozen V5 profile exists for '{gpu_status.gpu_name}'. "
            "Per V5 safety rules, another GPU's profile will NOT be loaded; V5 falls back to Normal CUDA."
        ),
    )
