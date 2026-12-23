"""Page 3: Adaptive Decision Explainer — Actual V5 Decision Step Breakdown."""

from __future__ import annotations

import streamlit as st

from dashboard.services.hardware_service import LiveGPUStatus, NativeProfileMatch
from dashboard.services.v5_adapter import plan_workload
from dashboard.utils.formatting import fmt_ms


def render_decision_explainer(gpu_status: LiveGPUStatus, profile_match: NativeProfileMatch) -> None:
    st.title("Adaptive Decision Engine")
    st.caption("Inspects the 8-step adaptive decision logic using real values from the latest live run or current plan.")

    with st.expander("How Confidence Levels Work (`HIGH` / `MEDIUM` / `LOW`)", expanded=False):
        st.markdown(
            "- **`HIGH`:** Native GPU match (`EXACT_NATIVE`), calibrated architecture & batch within validated range, and `n >= 30` independent out-of-sample residuals for all 3 components. Eligible for CUDA Graph if `T_g_upper + M < T_n_lower`.\n"
            "- **`MEDIUM`:** Cross-GPU transferred profile (when explicitly permitted) or software mismatch. **Never** selects CUDA Graph; falls back to Normal CUDA.\n"
            "- **`LOW`:** Missing profile, hardware mismatch, extrapolated batch (`B > 64`), unseen architecture, or insufficient residuals (`n < 30`). **Always** falls back to Normal CUDA."
        )

    last_run = st.session_state.get("last_live_run")
    if last_run is not None:
        st.info(f"Showing actual decision values from live run **`{last_run['run_id']}`**.")
        dec = last_run["decision"]
        pred = last_run["prediction"] or {}
        ivs = last_run["intervals"]
        wl = last_run["workload"]
        compat = last_run["compatibility"]
        profile_ok = last_run["profile_id"] is not None
        fallback_occurred = last_run["execution"]["runtime_fallback_occurred"]
        fallback_code = last_run["execution"]["fallback_reason_code"]
    else:
        pre = st.session_state.get("last_pre_check") or plan_workload(
            gpu_status, profile_match, "mlp_baseline", 16, 100, 20, 5
        )
        rec = pre.plan_record
        if rec is None:
            st.warning("No valid V5 plan available.")
            return
        st.info("Showing live V5 plan values (run a workload on Page 2 to inspect post-execution runtime validation).")
        dec_obj = rec.decision
        dec = {
            "selected_strategy": dec_obj.selected_strategy,
            "decision_category": dec_obj.decision_category,
            "reason_code": dec_obj.reason_code,
            "confidence_level": dec_obj.confidence.level,
            "hardware_match_status": dec_obj.confidence.hardware_match_status,
            "blocking_reasons": list(dec_obj.confidence.blocking_reasons),
            "t_normal_lower_ms": dec_obj.t_normal_lower_ms,
            "t_normal_upper_ms": dec_obj.t_normal_upper_ms,
            "t_graph_lower_ms": dec_obj.t_graph_lower_ms,
            "t_graph_upper_ms": dec_obj.t_graph_upper_ms,
            "safety_margin_ms": dec_obj.safety_margin_ms,
            "conservative_inequality_passed": dec_obj.conservative_inequality_passed,
            "human_explanation": rec.human_explanation,
        }
        pred = rec.prediction.to_dict() if rec.prediction else {}
        ivs = {k: v.to_dict() for k, v in rec.intervals.items()}
        wl = rec.workload.to_dict()
        compat = {"compatible": pre.workload_compatible, "reason": pre.compat_reason}
        profile_ok = pre.profile_loaded
        fallback_occurred = False
        fallback_code = None

    steps = [
        ("1. Hardware Match", f"`{dec['hardware_match_status']}` (Target GPU: `{gpu_status.gpu_name}`)"),
        ("2. Workload Compatibility", f"`{compat['compatible']}` — {compat['reason']} (`{wl['architecture_variant']}`, `B={wl['batch_size']}`, `N={wl['expected_replays']}`)"),
        ("3. Profile Validity", f"Loaded: `{profile_ok}` (Native SHA verified: `{profile_match.checksum_valid}`)"),
        ("4. Calibration Sufficiency", f"Match level: `{pred.get('match_level', 'none')}` | Residual counts: " + (", ".join(f"`{k}`: n={v['n_residuals']}, F={v['expansion_factor']:.3f}" if v.get("valid") else f"`{k}`: INVALID" for k, v in ivs.items()) if ivs else "None")),
        ("5. Prediction Intervals (E2E)", f"Normal: `[{fmt_ms(dec['t_normal_lower_ms'])}, {fmt_ms(dec['t_normal_upper_ms'])}]` | Graph E2E: `[{fmt_ms(dec['t_graph_lower_ms'])}, {fmt_ms(dec['t_graph_upper_ms'])}]`"),
        ("6. Conservative Cost Inequality", f"`T_g_upper + M < T_n_lower` (M = `{fmt_ms(dec['safety_margin_ms'])}`): **`{dec['conservative_inequality_passed']}`**"),
        ("7. Confidence Result", f"**`{dec['confidence_level']}`** | Blocking reasons: `{dec['blocking_reasons'] or 'None'}`"),
        ("8. Final Execution Decision", f"**`{dec['selected_strategy']}`** (`{dec['reason_code']}`, category: `{dec['decision_category']}`)"),
    ]
    for title, detail in steps:
        st.markdown(f"**{title}:** {detail}")

    if dec["selected_strategy"] == "Normal CUDA" or fallback_occurred:
        reason = fallback_code or dec["reason_code"]
        st.warning(f"**Why Normal CUDA was chosen / fallback occurred (`{reason}`):** {dec['human_explanation']}")
