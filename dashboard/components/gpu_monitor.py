"""Page 4: Live GPU Monitor (on-demand nvidia-smi telemetry)."""

from __future__ import annotations

import streamlit as st

from dashboard.services.hardware_service import get_live_gpu_status
from dashboard.utils.formatting import fmt_num


def render_gpu_monitor() -> None:
    st.title("GPU Hardware Monitor")
    st.caption("Live telemetry queried via `nvidia-smi` and PyTorch CUDA runtime. Unavailable fields display `N/A`.")

    if st.button("Refresh Telemetry", type="primary"):
        st.rerun()

    status = get_live_gpu_status()
    if not status.telemetry_available:
        st.warning("`nvidia-smi` telemetry is unavailable on this host. Showing available PyTorch metadata only.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("GPU Name", status.gpu_name)
    c2.metric("GPU Utilization", fmt_num(status.gpu_util_pct, "%", 1))
    vram_pct = (
        100.0 * status.used_vram_mb / status.total_vram_mb
        if (status.used_vram_mb is not None and status.total_vram_mb)
        else None
    )
    c3.metric("VRAM Used", f"{fmt_num(status.used_vram_mb, ' MiB', 0)} ({fmt_num(vram_pct, '%', 1)})")
    c4.metric("Temperature", fmt_num(status.temperature_c, " °C", 1))

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Power Draw", fmt_num(status.power_draw_w, " W", 2))
    c6.metric("SM Clock", fmt_num(status.sm_clock_mhz, " MHz", 0))
    c7.metric("Memory Clock", fmt_num(status.mem_clock_mhz, " MHz", 0))
    c8.metric("Driver / CUDA", f"{status.driver_version} / {status.cuda_runtime_version}")

    st.caption(f"Last sampled (UTC): `{status.timestamp_utc}`")
