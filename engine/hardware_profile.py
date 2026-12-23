"""Hardware fingerprint and strict GPU-specific profile isolation utilities."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch


def make_gpu_slug(gpu_name: str) -> str:
    """Convert a GPU device name into a stable, filesystem-safe directory slug."""
    raw = gpu_name.strip().lower()
    if raw == "cpu":
        return "cpu"
    for prefix in ("nvidia geforce ", "nvidia "):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :]
    cleaned = re.sub(r"[^a-z0-9]+", "", raw)
    return cleaned or "unknown_gpu"


@dataclass(frozen=True)
class HardwareFingerprint:
    """Hardware and runtime identity used to isolate calibration profiles across GPUs."""

    gpu_name: str
    compute_capability: str
    total_vram_mb: int
    pytorch_version: str
    cuda_runtime_version: str
    device_index: Optional[int] = None
    device_type: str = "cuda"

    @property
    def slug(self) -> str:
        return make_gpu_slug(self.gpu_name)

    def key(self) -> str:
        return (
            f"{self.gpu_name}|cc={self.compute_capability}|vram={self.total_vram_mb}MB"
            f"|torch={self.pytorch_version}|cuda={self.cuda_runtime_version}"
            f"|dev={self.device_type}:{self.device_index if self.device_index is not None else 'none'}"
        )

    def matches(self, other: "HardwareFingerprint") -> bool:
        """Return True only when hardware and runtime identity match strictly."""
        return len(self.mismatch_reasons(other)) == 0

    def mismatch_reasons(self, other: "HardwareFingerprint") -> list[str]:
        reasons: list[str] = []
        if self.device_type != other.device_type:
            reasons.append(f"device_type ({self.device_type} != {other.device_type})")
        if self.gpu_name != other.gpu_name:
            reasons.append(f"gpu_name ({self.gpu_name} != {other.gpu_name})")
        if self.compute_capability != other.compute_capability:
            reasons.append(f"compute_capability ({self.compute_capability} != {other.compute_capability})")
        if int(self.total_vram_mb) != int(other.total_vram_mb):
            reasons.append(f"total_vram_mb ({self.total_vram_mb} != {other.total_vram_mb})")
        if self.pytorch_version != other.pytorch_version:
            reasons.append(f"pytorch_version ({self.pytorch_version} != {other.pytorch_version})")
        if self.cuda_runtime_version != other.cuda_runtime_version:
            reasons.append(f"cuda_runtime_version ({self.cuda_runtime_version} != {other.cuda_runtime_version})")
        return reasons

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["slug"] = self.slug
        data["key"] = self.key()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HardwareFingerprint":
        return cls(
            gpu_name=str(data["gpu_name"]),
            compute_capability=str(data["compute_capability"]),
            total_vram_mb=int(data["total_vram_mb"]),
            pytorch_version=str(data["pytorch_version"]),
            cuda_runtime_version=str(data["cuda_runtime_version"]),
            device_index=(int(data["device_index"]) if data.get("device_index") is not None else None),
            device_type=str(data.get("device_type", "cuda")),
        )

    @classmethod
    def from_device(cls, device: str | torch.device = "cuda") -> "HardwareFingerprint":
        dev = torch.device(device)
        torch_ver = str(torch.__version__)
        cuda_ver = str(torch.version.cuda) if torch.version.cuda is not None else "none"
        if dev.type != "cuda" or not torch.cuda.is_available():
            return cls(
                gpu_name="cpu",
                compute_capability="none",
                total_vram_mb=0,
                pytorch_version=torch_ver,
                cuda_runtime_version="none",
                device_index=None,
                device_type="cpu",
            )
        idx = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
        props = torch.cuda.get_device_properties(idx)
        cc_major, cc_minor = props.major, props.minor
        vram_mb = int(round(props.total_memory / (1024.0 * 1024.0)))
        return cls(
            gpu_name=str(props.name),
            compute_capability=f"{cc_major}.{cc_minor}",
            total_vram_mb=vram_mb,
            pytorch_version=torch_ver,
            cuda_runtime_version=cuda_ver,
            device_index=idx,
            device_type="cuda",
        )


def resolve_profile_dir(profiles_root: str | Path, hardware: HardwareFingerprint) -> Path:
    """Return the hardware-isolated profile directory (profiles/<gpu_slug>/)."""
    return Path(profiles_root) / hardware.slug


def ensure_output_matches_hardware(
    config_path: str | Path,
    hardware: HardwareFingerprint,
    allow_overwrite: bool = False,
) -> None:
    """Guard against accidentally overwriting historical results from a different GPU.

    Raises RuntimeError if `config_path` exists and records a different GPU or hardware
    fingerprint, unless `allow_overwrite=True`.
    """
    cfg = Path(config_path)
    if not cfg.exists() or allow_overwrite:
        return

    with open(cfg, "r", encoding="utf-8") as f:
        existing = json.load(f)

    if "hardware_profile" in existing and isinstance(existing["hardware_profile"], dict):
        stored = HardwareFingerprint.from_dict(existing["hardware_profile"])
        reasons = stored.mismatch_reasons(hardware)
        if reasons:
            raise RuntimeError(
                f"Refusing to overwrite {cfg}: existing results belong to '{stored.gpu_name}', "
                f"current hardware is '{hardware.gpu_name}' (mismatch: {', '.join(reasons)}). "
                "Specify a separate --output-root directory."
            )
        return

    existing_gpu = existing.get("gpu") or existing.get("gpu_name")
    if existing_gpu and str(existing_gpu) != hardware.gpu_name:
        raise RuntimeError(
            f"Refusing to overwrite {cfg}: existing results belong to '{existing_gpu}', "
            f"current hardware is '{hardware.gpu_name}'. "
            "Specify a separate --output-root directory."
        )
