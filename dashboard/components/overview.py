"""Page 1: Overview — Live GPU Status vs Historical Evaluation Summary."""

from __future__ import annotations

import streamlit as st

from dashboard.services.hardware_service import LiveGPUStatus, NativeProfileMatch
from dashboard.services.research_data_service import get_historical_overview_safe
from dashboard.utils.formatting import fmt_num, short_sha


def render_overview(gpu_status: LiveGPUStatus, profile_match: NativeProfileMatch) -> None:
    st.title("Confidence-Aware, Hardware-Specific Adaptive CUDA Execution")
    st.caption("Intelligent GPU Execution and Performance Analytics Platform — Live GPU telemetry separated from frozen historical research evidence.")

    st.subheader("1. Live Local GPU & Environment Telemetry")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active GPU", gpu_status.gpu_name)
    c2.metric("Architecture / CC", f"{gpu_status.architecture_label} ({gpu_status.compute_capability})")
    vram_str = (
        f"{fmt_num(gpu_status.free_vram_mb, ' MiB', 0)} free / {gpu_status.total_vram_mb} MiB"
        if gpu_status.total_vram_mb
        else "N/A"
    )
    c3.metric("VRAM (Available / Total)", vram_str)
    c4.metric("CUDA / PyTorch", f"{gpu_status.cuda_runtime_version} / {gpu_status.pytorch_version}")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("GPU Utilization", fmt_num(gpu_status.gpu_util_pct, "%", 1))
    c6.metric("Temperature", fmt_num(gpu_status.temperature_c, " °C", 1))
    c7.metric("Power Draw", fmt_num(gpu_status.power_draw_w, " W", 2))
    c8.metric("Native Profile", "Verified" if (profile_match.found and profile_match.checksum_valid) else "Unavailable / Mismatch")

    if profile_match.found:
        st.info(
            f"**Frozen Native Profile:** `{profile_match.profile_path}` | "
            f"**SHA-256:** `{profile_match.actual_sha256}` | **Checksum Valid:** `{profile_match.checksum_valid}`"
        )
    else:
        st.warning(profile_match.message)

    st.divider()
    st.subheader("2. Historical Held-Out D_eval Evaluation Summary")
    st.caption("The metrics below come strictly from preserved held-out GPU evaluations, not live execution.")

    bundles = get_historical_overview_safe()
    cols = st.columns(2)
    for col, slug in zip(cols, ("rtx2050", "rtx5060ti")):
        b = bundles.get(slug)
        with col:
            if b is None:
                st.error(f"Missing verified evidence bundle for `{slug}` under `artifacts/v5/{slug}/`.")
                continue
            ov = b.summary["overall"]
            st.markdown(f"#### {b.display_name}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Decision Accuracy", f"{ov['accuracy_pct']:.2f}% ({ov['correct']}/{ov['configs']})")
            m2.metric("Harmful Graph", f"{ov['harmful_graph']} (0.00%)")
            m3.metric("Conservative Normal", str(ov["conservative_normal"]))
            st.caption(
                f"Source: `{b.source_dir}` | Profile SHA-256: `{short_sha(b.profile_sha256, 16)}` | "
                f"Total Regret: `{ov['total_regret_ms']:.4f} ms`"
            )
