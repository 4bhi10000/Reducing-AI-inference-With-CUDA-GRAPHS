"""Page 2: Live Adaptive Execution using the real V5AdaptiveExecutor."""

from __future__ import annotations

import streamlit as st

from dashboard.config import BATCH_LIMITS, REPLAY_LIMITS, TRIAL_LIMITS, WARMUP_LIMITS, WORKLOAD_VARIANTS
from dashboard.services.hardware_service import LiveGPUStatus, NativeProfileMatch
from dashboard.services.result_service import load_recent_dashboard_runs
from dashboard.services.v5_adapter import execute_live_workload, plan_workload
from dashboard.utils.formatting import fmt_ms


def render_live_execution(gpu_status: LiveGPUStatus, profile_match: NativeProfileMatch) -> None:
    st.title("Live Adaptive Execution")
    st.caption("Executes real PyTorch models through the Adaptive Decision Engine only when you click **Run Live Adaptive Execution**.")

    col1, col2, col3 = st.columns(3)
    with col1:
        arch_label = st.selectbox("Workload Architecture", list(WORKLOAD_VARIANTS.keys()))
        variant_name = WORKLOAD_VARIANTS[arch_label]["variant_name"]
        st.caption(WORKLOAD_VARIANTS[arch_label]["description"])
    with col2:
        batch_size = st.number_input(
            "Batch Size (B)",
            min_value=BATCH_LIMITS[0],
            max_value=min(BATCH_LIMITS[1], profile_match.max_safe_batch_size),
            value=16,
            step=1,
        )
        expected_replays = st.number_input(
            "Expected Repetitions (N)",
            min_value=REPLAY_LIMITS[0],
            max_value=REPLAY_LIMITS[1],
            value=100,
            step=10,
        )
    with col3:
        warmup_iterations = st.number_input(
            "Warmup Iterations",
            min_value=WARMUP_LIMITS[0],
            max_value=WARMUP_LIMITS[1],
            value=20,
            step=5,
        )
        trials = st.number_input(
            "Measurement Trials",
            min_value=TRIAL_LIMITS[0],
            max_value=TRIAL_LIMITS[1],
            value=5,
            step=1,
        )

    pre = plan_workload(
        gpu_status=gpu_status,
        profile_match=profile_match,
        variant_name=variant_name,
        batch_size=int(batch_size),
        expected_replays=int(expected_replays),
        warmup_iterations=int(warmup_iterations),
        trials=int(trials),
    )
    st.session_state["last_pre_check"] = pre

    st.subheader("Pre-Execution Verification")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Hardware Match", pre.hardware_match_status)
    p2.metric("Profile Loaded", "Yes" if pre.profile_loaded else "No (Safe Fallback)")
    p3.metric("Calibration Sufficient", "Yes (n >= 30)" if pre.calibration_sufficient else "No")
    p4.metric("Planned Confidence", pre.plan_record.decision.confidence.level if pre.plan_record else "INVALID")

    for w in pre.warnings:
        st.warning(w)
    if not pre.valid:
        st.error(pre.error_message)

    run_clicked = st.button("Run Live Adaptive Execution", type="primary", disabled=(not pre.valid or not gpu_status.cuda_available))
    if not gpu_status.cuda_available:
        st.info("CUDA device unavailable; live GPU execution is disabled.")

    if run_clicked:
        with st.spinner("Running pre-execution checks, output equivalence validation, and CUDA measurements..."):
            res = execute_live_workload(
                gpu_status=gpu_status,
                profile_match=profile_match,
                variant_name=variant_name,
                batch_size=int(batch_size),
                expected_replays=int(expected_replays),
                warmup_iterations=int(warmup_iterations),
                trials=int(trials),
            )
            st.session_state["last_live_run"] = res

    res = st.session_state.get("last_live_run")
    if res is not None:
        st.divider()
        st.subheader(f"Live Execution Result (`{res['run_id']}`)")
        ex = res["execution"]
        dec = res["decision"]

        # Separate Decision Status from Execution Outcome
        st.markdown("#### Decision Calculated (Pre-Execution Plan)")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Decision", dec["selected_strategy"])
        d2.metric("Confidence", dec["confidence_level"])
        d3.metric("Decision Reason", dec["reason_code"])
        d4.metric("Compatibility", "Compatible" if res["compatibility"]["compatible"] else "Incompatible")

        st.markdown("#### Execution Outcome")
        exec_status = ex["status"]
        if exec_status == "FAILED":
            st.error(f"Execution Status: **FAILED** (`{ex['error_message']}`)")
        elif exec_status == "SAFE_FALLBACK":
            st.warning(
                f"Execution Status: **SAFE FALLBACK COMPLETED** (`{ex['fallback_reason_code']}`) — "
                f"Executed: **{ex['executed_strategy']}**"
            )
        else:
            st.success(
                f"Execution Status: **COMPLETED** — Selected: **{dec['selected_strategy']}** | "
                f"Executed: **{ex['executed_strategy']}**"
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Execution Status", exec_status)
        m2.metric("Executed Method", ex["executed_strategy"] or "N/A")
        m3.metric("Actual Normal Latency", fmt_ms(ex["actual_normal_ms"]) if exec_status != "FAILED" else "N/A")
        m4.metric("Actual Graph E2E Latency", fmt_ms(ex["actual_graph_e2e_ms"]) if exec_status != "FAILED" else "N/A")

        m5, m6, m7, m8 = st.columns(4)
        m5.metric("Graph Capture / Setup", fmt_ms(ex["actual_capture_ms"]) if exec_status != "FAILED" else "N/A")
        m6.metric("Graph Replay (N reps)", fmt_ms(ex["actual_graph_cached_ms"]) if exec_status != "FAILED" else "N/A")
        spd = ex["speedup"] if exec_status != "FAILED" else None
        m7.metric("Measured Speedup", f"{spd:.3f}x" if spd is not None else "N/A")
        m8.metric("Output Validated", "Pass" if ex["output_validated"] else "No / Failed")

        st.markdown("**Predicted Cost Bounds & Intervals:**")
        b1, b2, b3 = st.columns(3)
        b1.info(f"Normal Bounds: [{fmt_ms(dec['t_normal_lower_ms'])}, {fmt_ms(dec['t_normal_upper_ms'])}]")
        b2.info(f"Graph E2E Bounds: [{fmt_ms(dec['t_graph_lower_ms'])}, {fmt_ms(dec['t_graph_upper_ms'])}]")
        b3.info(f"5% Safety Margin: {fmt_ms(dec['safety_margin_ms'])}")

        st.markdown(f"**Decision Explanation:** {dec['human_explanation']}")
        st.caption(f"Saved live run artifact: `{res.get('saved_path')}` (isolated from calibration profiles)")

    st.divider()
    st.subheader("Recent Dashboard Live Runs (`results/v5/dashboard_runs/`)")
    recent_df = load_recent_dashboard_runs()
    if recent_df.empty:
        st.caption("No live dashboard runs recorded yet.")
    else:
        st.dataframe(recent_df, width="stretch")
