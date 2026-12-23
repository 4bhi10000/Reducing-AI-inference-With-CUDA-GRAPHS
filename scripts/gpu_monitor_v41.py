"""Extended NVIDIA GPU telemetry sampler for V4.1 using nvidia-smi."""

from __future__ import annotations

import csv
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


@dataclass
class GPUSampleV41:
    timestamp_utc: str
    elapsed_s: float
    phase: str
    gpu_name: str
    utilization_gpu_pct: Optional[float]
    memory_used_mib: Optional[float]
    memory_total_mib: Optional[float]
    power_draw_w: Optional[float]
    sm_clock_mhz: Optional[float]
    mem_clock_mhz: Optional[float]
    temperature_c: Optional[float]
    pstate: Optional[str]


def parse_optional_float(raw: str) -> Optional[float]:
    cleaned = (
        raw.replace("%", "")
        .replace("MiB", "")
        .replace("MHz", "")
        .replace("W", "")
        .strip()
    )
    if not cleaned or "N/A" in cleaned or "Not Supported" in cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_optional_str(raw: str) -> Optional[str]:
    cleaned = raw.strip()
    if not cleaned or "N/A" in cleaned or "Not Supported" in cleaned:
        return None
    return cleaned


def parse_nvidia_smi_line(line: str, phase: str = "snapshot", elapsed_s: float = 0.0) -> Optional[GPUSampleV41]:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 9:
        return None
    return GPUSampleV41(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_s=round(elapsed_s, 4),
        phase=phase,
        gpu_name=parts[0],
        utilization_gpu_pct=parse_optional_float(parts[1]),
        memory_used_mib=parse_optional_float(parts[2]),
        memory_total_mib=parse_optional_float(parts[3]),
        power_draw_w=parse_optional_float(parts[4]),
        sm_clock_mhz=parse_optional_float(parts[5]),
        mem_clock_mhz=parse_optional_float(parts[6]),
        temperature_c=parse_optional_float(parts[7]),
        pstate=parse_optional_str(parts[8]),
    )


def query_nvidia_smi_v41(phase: str = "snapshot", elapsed_s: float = 0.0) -> Optional[GPUSampleV41]:
    """Query extended GPU telemetry via nvidia-smi. Returns None if unavailable."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm,clocks.mem,temperature.gpu,pstate",
        "--format=csv,noheader",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3.0, check=True)
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    lines = proc.stdout.strip().splitlines()
    if not lines:
        return None
    return parse_nvidia_smi_line(lines[0], phase=phase, elapsed_s=elapsed_s)


class GPUMonitorV41:
    """Background thread sampler for extended V4.1 GPU telemetry."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = max(0.1, float(interval_s))
        self._phase = "idle"
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start_time = 0.0
        self.samples: list[GPUSampleV41] = []

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def _run(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                current_phase = self._phase
            elapsed = time.perf_counter() - self._start_time
            sample = query_nvidia_smi_v41(phase=current_phase, elapsed_s=elapsed)
            if sample is not None:
                self.samples.append(sample)
            self._stop_event.wait(self.interval_s)

    def start(self, initial_phase: str = "idle") -> None:
        self.set_phase(initial_phase)
        self._stop_event.clear()
        self._start_time = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> list[GPUSampleV41]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        return self.samples

    def save_csv(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "timestamp_utc",
            "elapsed_s",
            "phase",
            "gpu_name",
            "utilization_gpu_pct",
            "memory_used_mib",
            "memory_total_mib",
            "power_draw_w",
            "sm_clock_mhz",
            "mem_clock_mhz",
            "temperature_c",
            "pstate",
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for sample in self.samples:
                writer.writerow(asdict(sample))
        return path
