"""Sidebar navigation and live hardware status indicator."""

from __future__ import annotations

import streamlit as st

from dashboard.services.hardware_service import LiveGPUStatus, NativeProfileMatch
from dashboard.utils.formatting import short_sha

PAGES = [
    "Overview",
    "Live Adaptive Execution",
    "Model Inference Lab",
    "Adaptive Decision Engine",
    "GPU Monitor",
    "Research Analytics",
    "GPU Performance Comparison",
]


def render_sidebar(gpu_status: LiveGPUStatus, profile_match: NativeProfileMatch) -> tuple[str, str]:
    with st.sidebar:
        st.markdown("## Adaptive CUDA Dashboard")
        st.caption("Intelligent GPU Execution and Performance Analytics Platform")

        if "theme_mode" not in st.session_state:
            st.session_state["theme_mode"] = "Light Mode"
        theme_mode = st.radio(
            "Theme",
            ["Light Mode", "Dark Mode"],
            index=0 if st.session_state["theme_mode"] == "Light Mode" else 1,
            horizontal=True,
            key="theme_mode_selector",
        )
        st.session_state["theme_mode"] = theme_mode

        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider()
        st.markdown("### Active Hardware")
        if gpu_status.cuda_available:
            st.success(f"GPU: {gpu_status.gpu_name}")
            st.caption(f"CC {gpu_status.compute_capability} ({gpu_status.architecture_label}) | CUDA {gpu_status.cuda_runtime_version}")
        else:
            st.warning("No CUDA GPU detected (CPU Mode)")

        st.markdown("### Native Profile")
        if profile_match.found and profile_match.checksum_valid:
            st.info(f"Loaded: `{profile_match.gpu_slug}`\nSHA: `{short_sha(profile_match.actual_sha256)}`")
        elif profile_match.found:
            st.error("Profile checksum mismatch")
        else:
            st.warning("No native profile — Normal CUDA fallback active")

        st.divider()
        st.caption("Read-only on frozen research evidence.\nLive runs saved to `results/v5/dashboard_runs/`.")
    return page, theme_mode
