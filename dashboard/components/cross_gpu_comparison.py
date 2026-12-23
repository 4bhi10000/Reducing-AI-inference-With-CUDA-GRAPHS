"""Page 6: Cross-GPU Comparison (RTX 2050 vs RTX 5060 Ti Historical Held-Out D_eval)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.config import style_plotly
from dashboard.services.research_data_service import load_cross_gpu_comparison


def _style_plotly(fig):
    return style_plotly(fig, st.session_state.get("theme_mode", "Light Mode"))


def render_cross_gpu_comparison() -> None:
    st.title("GPU Performance Comparison: RTX 2050 vs RTX 5060 Ti")
    st.warning(
        "**Historical Held-Out `D_eval` Evaluation Comparison — Not Simultaneous Live Benchmarking.** "
        "Each GPU was calibrated and evaluated independently; raw latency distributions are never combined."
    )

    try:
        metrics, per_cfg_df, cg_graphs = load_cross_gpu_comparison()
    except Exception as exc:
        st.error(f"Failed to load cross-GPU comparison artifacts: {exc}")
        return

    m2050 = metrics["recalculated_metrics"]["rtx2050"]
    m5060 = metrics["recalculated_metrics"]["rtx5060ti"]

    st.subheader("Hardware & Headline Comparison")
    spec_df = pd.DataFrame(
        [
            {"Metric": "Architecture / CC", "RTX 2050": "Ampere (8.6)", "RTX 5060 Ti": "Blackwell (12.0)"},
            {"Metric": "Total VRAM", "RTX 2050": "4096 MiB", "RTX 5060 Ti": "16311 MiB"},
            {"Metric": "Decision Accuracy", "RTX 2050": f"{m2050['overall']['accuracy_pct']:.2f}% (26/36)", "RTX 5060 Ti": f"{m5060['overall']['accuracy_pct']:.2f}% (24/36)"},
            {"Metric": "Harmful Graph Selections", "RTX 2050": f"{m2050['overall']['harmful_graph']} (0.00%)", "RTX 5060 Ti": f"{m5060['overall']['harmful_graph']} (0.00%)"},
            {"Metric": "Conservative Normal", "RTX 2050": str(m2050["overall"]["conservative_normal"]), "RTX 5060 Ti": str(m5060["overall"]["conservative_normal"])},
            {"Metric": "Mean / Median Norm. Regret", "RTX 2050": f"{m2050['overall']['mean_normalized_regret_pct']:.2f}% / {m2050['overall']['median_normalized_regret_pct']:.2f}%", "RTX 5060 Ti": f"{m5060['overall']['mean_normalized_regret_pct']:.2f}% / {m5060['overall']['median_normalized_regret_pct']:.2f}%"},
            {"Metric": "Confidence (HIGH / MED / LOW)", "RTX 2050": "24 / 0 / 12", "RTX 5060 Ti": "24 / 0 / 12"},
            {"Metric": "HIGH Coverage (Normal / Graph E2E / Joint)", "RTX 2050": f"{m2050['high_confidence']['normal_cov_pct']:.2f}% / {m2050['high_confidence']['graph_cov_pct']:.2f}% / {m2050['high_confidence']['joint_cov_pct']:.2f}%", "RTX 5060 Ti": f"{m5060['high_confidence']['normal_cov_pct']:.2f}% / {m5060['high_confidence']['graph_cov_pct']:.2f}% / {m5060['high_confidence']['joint_cov_pct']:.2f}%"},
        ]
    )
    st.table(spec_df.set_index("Metric"))

    st.subheader("Interactive Workload & Metric Filters")
    f1, f2 = st.columns(2)
    with f1:
        selected_archs = st.multiselect(
            "Filter Workload Architectures",
            options=["mlp_baseline", "cnn_baseline", "transformer_baseline"],
            default=["mlp_baseline", "cnn_baseline", "transformer_baseline"],
        )
    with f2:
        metric_choice = st.selectbox(
            "Select Comparison Chart Metric",
            options=["Normalized Regret (%)", "Decision Accuracy (%)", "HIGH Interval Coverage (%)"],
        )

    filt_df = per_cfg_df[per_cfg_df["variant_name"].isin(selected_archs)].copy()
    if filt_df.empty:
        st.warning("Select at least one architecture to display charts.")
        return

    filt_df["normalized_regret_pct"] = 100.0 * filt_df["normalized_regret"]
    filt_df["gpu_label"] = filt_df["gpu"].map({"rtx2050": "RTX 2050 (4 GB)", "rtx5060ti": "RTX 5060 Ti (16 GB)"})

    if metric_choice == "Normalized Regret (%)":
        agg = filt_df.groupby(["gpu_label", "variant_name"], as_index=False)["normalized_regret_pct"].mean()
        fig = _style_plotly(
            px.bar(
                agg,
                x="variant_name",
                y="normalized_regret_pct",
                color="gpu_label",
                barmode="group",
                title="Mean Normalized Regret by Architecture (% of Oracle Cost)",
                labels={"normalized_regret_pct": "Mean Normalized Regret (%)", "variant_name": "Architecture", "gpu_label": "GPU"},
            )
        )
        st.plotly_chart(fig, width="stretch")
    elif metric_choice == "Decision Accuracy (%)":
        agg = filt_df.groupby(["gpu_label", "variant_name"], as_index=False)["decision_correct"].mean()
        agg["accuracy_pct"] = 100.0 * agg["decision_correct"]
        fig = _style_plotly(
            px.bar(
                agg,
                x="variant_name",
                y="accuracy_pct",
                color="gpu_label",
                barmode="group",
                title="Decision Accuracy by Architecture (%)",
                labels={"accuracy_pct": "Decision Accuracy (%)", "variant_name": "Architecture", "gpu_label": "GPU"},
            )
        )
        st.plotly_chart(fig, width="stretch")
    else:
        high_df = filt_df[filt_df["confidence"] == "HIGH"]
        rows = []
        for g_lbl, grp in high_df.groupby("gpu_label"):
            rows.append({"GPU": g_lbl, "Component": "Normal CUDA", "Coverage %": 100.0 * grp["normal_hit"].mean()})
            rows.append({"GPU": g_lbl, "Component": "Graph E2E", "Coverage %": 100.0 * grp["graph_hit"].mean()})
            rows.append({"GPU": g_lbl, "Component": "Joint", "Coverage %": 100.0 * grp["joint_hit"].mean()})
        cov_df = pd.DataFrame(rows)
        fig = _style_plotly(
            px.bar(
                cov_df,
                x="Component",
                y="Coverage %",
                color="GPU",
                barmode="group",
                title="HIGH-Confidence Interval Coverage (Filtered Architectures)",
            )
        )
        t = THEMES.get(st.session_state.get("theme_mode", "Light Mode"), THEMES["Light Mode"])
        fig.add_hline(y=90.0, line_dash="dash", line_color=t["text"])
        st.plotly_chart(fig, width="stretch")

    if cg_graphs:
        with st.expander(f"Verified Cross-GPU Charts ({len(cg_graphs)} charts)", expanded=False):
            sel = st.selectbox("Select Cross-GPU Chart", cg_graphs, format_func=lambda p: p.name)
            st.image(str(sel), caption=sel.name)
