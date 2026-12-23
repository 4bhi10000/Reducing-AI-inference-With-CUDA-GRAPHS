"""Page: Model Inference Lab — Pretrained Image Classification & Synthetic Workload Testing."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.config import BATCH_LIMITS, REPLAY_LIMITS, TRIAL_LIMITS, WARMUP_LIMITS, WORKLOAD_VARIANTS, style_plotly
from dashboard.services.hardware_service import LiveGPUStatus, NativeProfileMatch
from dashboard.services.inference_lab_service import (
    IMAGE_MODELS,
    check_torchvision_availability,
    run_image_classification_experiment,
    run_synthetic_lab_workload,
    validate_checkpoint_upload,
)
from dashboard.services.result_service import load_recent_dashboard_runs
from dashboard.utils.formatting import fmt_ms, fmt_num


def _style_plotly(fig):
    return style_plotly(fig, st.session_state.get("theme_mode", "Light Mode"))


def _render_perf_charts(ex: dict, label_throughput: str, tput_norm: float | None, tput_graph: float | None) -> None:
    st.subheader("Performance Comparison")
    norm_ms = ex.get("actual_normal_ms")
    cap_ms = ex.get("actual_capture_ms")
    rep_ms = ex.get("actual_graph_cached_ms")

    c1, c2 = st.columns(2)
    with c1:
        bars = []
        if norm_ms is not None:
            bars.append({"Strategy": "Normal Execution", "Component": "Execution", "Latency (ms)": norm_ms})
        if rep_ms is not None:
            bars.append({"Strategy": "CUDA Graph E2E", "Component": "Graph Replay", "Latency (ms)": rep_ms})
        if cap_ms is not None:
            bars.append({"Strategy": "CUDA Graph E2E", "Component": "Capture Overhead", "Latency (ms)": cap_ms})
        if bars:
            fig_lat = _style_plotly(
                px.bar(
                    pd.DataFrame(bars),
                    x="Strategy",
                    y="Latency (ms)",
                    color="Component",
                    barmode="stack",
                    title="Normal vs CUDA Graph End-to-End Latency & Capture Overhead",
                )
            )
            st.plotly_chart(fig_lat, width="stretch")
            st.caption("Stacked bars separate one-time Graph capture/setup cost from steady-state Graph replay latency.")

    with c2:
        t_rows = []
        if tput_norm is not None:
            t_rows.append({"Method": "Normal Execution", label_throughput: tput_norm})
        if tput_graph is not None:
            t_rows.append({"Method": "CUDA Graph E2E", label_throughput: tput_graph})
        if t_rows:
            fig_tp = _style_plotly(
                px.bar(
                    pd.DataFrame(t_rows),
                    x="Method",
                    y=label_throughput,
                    color="Method",
                    title=f"End-to-End Throughput ({label_throughput})",
                )
            )
            st.plotly_chart(fig_tp, width="stretch")
            st.caption("End-to-end throughput accounts for capture overhead when CUDA Graph is used.")


def render_model_inference_lab(gpu_status: LiveGPUStatus, profile_match: NativeProfileMatch) -> None:
    st.title("Model Inference Lab")
    st.caption(
        "Live interactive inference and benchmarking laboratory. Live runs are experimental and stored separately "
        "in `results/v5/dashboard_runs/` without modifying frozen research profiles."
    )

    tab_img, tab_syn = st.tabs(["Image Classification", "Synthetic Tensor Lab"])

    # ------------------------------------------------------------------
    # TAB A: PRETRAINED IMAGE CLASSIFICATION
    # ------------------------------------------------------------------
    with tab_img:
        tv = check_torchvision_availability()
        if not tv.available:
            st.error(f"torchvision / PIL unavailable ({tv.error_message}). Optional setup: `{tv.setup_command}`")
        else:
            st.info(f"Pretrained Vision Backend: `torchvision {tv.version}` ready. (Experimental live benchmark; not in calibrated adaptive registry.)")

            col_l, col_r = st.columns([1.1, 1.4])
            with col_l:
                uploaded_img = st.file_uploader("Upload Image (JPG, JPEG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
                if uploaded_img is not None:
                    st.image(uploaded_img, caption=f"Uploaded: {uploaded_img.name}", width=280)

                ckpt_file = st.file_uploader(
                    "Optional Checkpoint (.pt, .pth, .ckpt) — leave empty for official pretrained weights",
                    type=["pt", "pth", "ckpt"],
                )
                ckpt_bytes = None
                ckpt_name = None
                if ckpt_file is not None:
                    raw_b = ckpt_file.getvalue()
                    ok_ck, msg_ck = validate_checkpoint_upload(ckpt_file.name, raw_b)
                    if not ok_ck:
                        st.error(msg_ck)
                    else:
                        ckpt_bytes = raw_b
                        ckpt_name = ckpt_file.name
                        st.warning(f"Custom checkpoint `{ckpt_name}` staged (will load with `weights_only=True`; provenance unverified).")

            with col_r:
                model_label = st.selectbox("Pretrained Model", list(IMAGE_MODELS.keys()))
                arch_key = IMAGE_MODELS[model_label]
                dev_opts = ["cuda", "cpu"] if gpu_status.cuda_available else ["cpu"]
                device_choice = st.selectbox("Execution Device", dev_opts)
                mode_opts = ["Compare Both (Normal vs CUDA Graph)", "Normal", "CUDA Graph"] if device_choice == "cuda" else ["Normal"]
                exec_mode = st.selectbox("Execution Method", mode_opts)

                p1, p2, p3 = st.columns(3)
                img_reps = p1.number_input("Repetitions (N)", min_value=1, max_value=500, value=50, step=10, key="img_reps")
                img_warm = p2.number_input("Warmup", min_value=1, max_value=50, value=10, step=5, key="img_warm")
                img_trials = p3.number_input("Trials", min_value=1, max_value=10, value=3, step=1, key="img_trials")

                run_img = st.button(
                    "Run Image Classification",
                    type="primary",
                    disabled=(uploaded_img is None or (ckpt_file is not None and ckpt_bytes is None)),
                )

            if run_img and uploaded_img is not None:
                with st.spinner("Loading model, running warmup, validating outputs, and measuring inference..."):
                    try:
                        img_res = run_image_classification_experiment(
                            image_bytes=uploaded_img.getvalue(),
                            arch_key=arch_key,
                            device_choice=device_choice,
                            exec_mode=exec_mode,
                            repetitions=int(img_reps),
                            warmup_iterations=int(img_warm),
                            trials=int(img_trials),
                            gpu_status=gpu_status,
                            checkpoint_bytes=ckpt_bytes,
                            checkpoint_name=ckpt_name,
                        )
                        st.session_state["lab_img_result"] = img_res
                    except Exception as exc:
                        st.error(f"Image classification failed: {exc}")

            img_res = st.session_state.get("lab_img_result")
            if img_res is not None:
                st.divider()
                ex = img_res["execution"]
                wl = img_res["workload"]
                st.caption(f"Weight Status: `{wl['weight_status']}` | Confidence: `{img_res['decision']['confidence_level']}`")

                if ex["status"] != "COMPLETED":
                    st.error(f"Execution Status: **FAILED** (`{ex['error_message']}`)")
                else:
                    st.success(f"Execution Status: **COMPLETED** (`{ex['executed_strategy']}`)")
                    top1 = img_res["predictions"]["top1"]
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Top-1 Prediction", top1["label"] if top1 else "N/A")
                    m2.metric("Top-1 Confidence", f"{top1['confidence_pct']:.2f}%" if top1 else "N/A")
                    m3.metric("Normal Latency", fmt_ms(ex["actual_normal_ms"]))
                    m4.metric("Graph E2E Latency", fmt_ms(ex["actual_graph_e2e_ms"]))

                    m5, m6, m7, m8 = st.columns(4)
                    m5.metric("Graph Capture Cost", fmt_ms(ex["actual_capture_ms"]))
                    m6.metric("Speedup", f"{ex['speedup']:.3f}x" if ex["speedup"] else "N/A")
                    m7.metric("Peak VRAM", fmt_num(ex["peak_vram_mb"], " MiB", 2))
                    m8.metric("Output Equivalence", "Pass" if ex["output_validated"] else "Fail / N/A")

                    top5 = img_res["predictions"]["top5"]
                    if top5:
                        st.subheader("Top-5 Predictions")
                        t5_df = pd.DataFrame(top5)
                        st.dataframe(t5_df, width="stretch", hide_index=True)

                    _render_perf_charts(
                        ex,
                        "Throughput (images/s)",
                        ex.get("throughput_normal_ips"),
                        ex.get("throughput_graph_ips"),
                    )

    # ------------------------------------------------------------------
    # TAB B: SYNTHETIC TENSOR WORKLOAD TESTING
    # ------------------------------------------------------------------
    with tab_syn:
        st.info(
            "Uses the project's actual MLP, CNN, and Transformer baselines. "
            "Selecting **Adaptive Selection** delegates directly to the calibrated confidence-aware engine."
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            syn_arch_lbl = st.selectbox("Model Architecture", list(WORKLOAD_VARIANTS.keys()), key="syn_arch")
            syn_variant = WORKLOAD_VARIANTS[syn_arch_lbl]["variant_name"]
            exec_method = st.selectbox(
                "Execution Method",
                ["Adaptive Selection", "Normal CUDA", "CUDA Graph"],
                key="syn_method",
            )
        with c2:
            syn_batch = st.number_input(
                "Batch Size (B)",
                min_value=BATCH_LIMITS[0],
                max_value=min(BATCH_LIMITS[1], profile_match.max_safe_batch_size),
                value=16,
                step=1,
                key="syn_batch",
            )
            syn_reps = st.number_input(
                "Repetitions (N)",
                min_value=REPLAY_LIMITS[0],
                max_value=REPLAY_LIMITS[1],
                value=100,
                step=10,
                key="syn_reps",
            )
        with c3:
            syn_warm = st.number_input(
                "Warmup Iterations",
                min_value=WARMUP_LIMITS[0],
                max_value=WARMUP_LIMITS[1],
                value=20,
                step=5,
                key="syn_warm",
            )
            syn_trials = st.number_input(
                "Benchmark Trials",
                min_value=TRIAL_LIMITS[0],
                max_value=TRIAL_LIMITS[1],
                value=5,
                step=1,
                key="syn_trials",
            )

        run_syn = st.button("Run Synthetic Workload", type="primary", disabled=(not gpu_status.cuda_available))
        if not gpu_status.cuda_available:
            st.warning("CUDA is unavailable; synthetic CUDA workload testing is disabled.")

        if run_syn:
            with st.spinner("Running synthetic tensor workload..."):
                try:
                    syn_res = run_synthetic_lab_workload(
                        gpu_status=gpu_status,
                        profile_match=profile_match,
                        variant_name=syn_variant,
                        batch_size=int(syn_batch),
                        expected_replays=int(syn_reps),
                        warmup_iterations=int(syn_warm),
                        trials=int(syn_trials),
                        execution_method=exec_method,
                    )
                    st.session_state["lab_syn_result"] = syn_res
                except Exception as exc:
                    st.error(f"Synthetic workload failed: {exc}")

        syn_res = st.session_state.get("lab_syn_result")
        if syn_res is not None:
            st.divider()
            ex = syn_res["execution"]
            dec = syn_res["decision"]
            if ex["status"] == "FAILED":
                st.error(f"Execution Status: **FAILED** (`{ex['error_message']}`)")
            elif ex["status"] == "SAFE_FALLBACK":
                st.warning(f"Execution Status: **SAFE FALLBACK** (`{ex['fallback_reason_code']}`)")
            else:
                st.success(f"Execution Status: **COMPLETED** (`{ex['executed_strategy']}`)")

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Selected Method", dec["selected_strategy"])
            s2.metric("Confidence Level", dec["confidence_level"])
            s3.metric("Normal CUDA Latency", fmt_ms(ex["actual_normal_ms"]) if ex["status"] != "FAILED" else "N/A")
            s4.metric("Graph E2E Latency", fmt_ms(ex["actual_graph_e2e_ms"]) if ex["status"] != "FAILED" else "N/A")

            s5, s6, s7, s8 = st.columns(4)
            s5.metric("Graph Capture Cost", fmt_ms(ex["actual_capture_ms"]) if ex["status"] != "FAILED" else "N/A")
            s6.metric("Graph Replay Latency", fmt_ms(ex["actual_graph_cached_ms"]) if ex["status"] != "FAILED" else "N/A")
            s7.metric("Speedup", f"{ex['speedup']:.3f}x" if ex.get("speedup") else "N/A")
            s8.metric("Peak VRAM", fmt_num(ex.get("peak_vram_mb"), " MiB", 2))

            st.info(
                f"**Predicted Cost Bounds:** Normal `[{fmt_ms(dec.get('t_normal_lower_ms'))}, {fmt_ms(dec.get('t_normal_upper_ms'))}]` | "
                f"Graph E2E `[{fmt_ms(dec.get('t_graph_lower_ms'))}, {fmt_ms(dec.get('t_graph_upper_ms'))}]` | "
                f"Output Validated: `{ex.get('output_validated')}`"
            )
            st.markdown(f"**Decision Explanation:** {dec['human_explanation']}")

            if ex["status"] != "FAILED":
                _render_perf_charts(
                    ex,
                    "Throughput (samples/s)",
                    ex.get("throughput_normal_sps"),
                    ex.get("throughput_graph_sps"),
                )

    # ------------------------------------------------------------------
    # EXPERIMENT HISTORY (ISOLATED FROM FROZEN EVIDENCE)
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Experiment History (`results/v5/dashboard_runs/`)")
    hist_df = load_recent_dashboard_runs(limit=100)
    if hist_df.empty:
        st.caption("No live lab experiments recorded yet.")
    else:
        f1, f2, f3 = st.columns(3)
        models = ["All"] + sorted(hist_df["variant_name"].dropna().astype(str).unique().tolist())
        gpus = ["All"] + sorted(hist_df["gpu_name"].dropna().astype(str).unique().tolist())
        methods = ["All"] + sorted(hist_df["selected_strategy"].dropna().astype(str).unique().tolist())

        sel_m = f1.selectbox("Filter by Model", models, key="hist_m")
        sel_g = f2.selectbox("Filter by GPU", gpus, key="hist_g")
        sel_e = f3.selectbox("Filter by Execution Method", methods, key="hist_e")

        filt = hist_df.copy()
        if sel_m != "All":
            filt = filt[filt["variant_name"].astype(str) == sel_m]
        if sel_g != "All":
            filt = filt[filt["gpu_name"].astype(str) == sel_g]
        if sel_e != "All":
            filt = filt[filt["selected_strategy"].astype(str) == sel_e]
        st.dataframe(filt, width="stretch", hide_index=True)
