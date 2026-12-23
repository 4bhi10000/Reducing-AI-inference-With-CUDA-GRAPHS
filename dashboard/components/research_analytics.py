"""Page 5: Research Analytics — Verified Stage 4C Evidence Viewer."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.config import style_plotly
from dashboard.services.research_data_service import load_gpu_evidence
from dashboard.utils.formatting import fmt_ms, fmt_pct


def _style_plotly(fig):
    return style_plotly(fig, st.session_state.get("theme_mode", "Light Mode"))


def render_research_analytics() -> None:
    st.title("Research Analytics")
    st.caption("Verified held-out evaluation evidence loaded read-only from preserved GPU evidence packages.")

    gpu_choice = st.radio(
        "Select GPU Evidence Package",
        options=["rtx2050", "rtx5060ti"],
        format_func=lambda s: "NVIDIA RTX 2050 (4 GB)" if s == "rtx2050" else "NVIDIA RTX 5060 Ti (16 GB)",
        horizontal=True,
    )

    try:
        bundle = load_gpu_evidence(gpu_choice)
    except Exception as exc:
        st.error(f"Failed to load evidence package for `{gpu_choice}`: {exc}")
        return

    st.info(
        f"**Dataset:** `{bundle.display_name}` | **Experiment:** Held-Out `D_eval` (`n=36` configs, `252` trials) | "
        f"**Source:** `{bundle.source_dir}` | **Profile SHA-256:** `{bundle.profile_sha256}`"
    )

    ov = bundle.summary["overall"]
    df = bundle.eval_results_df.copy()

    # Normalized regret from raw evaluation CSV
    df["best_cost_ms"] = df[["actual_normal_ms", "actual_graph_e2e_ms"]].min(axis=1)
    df["normalized_regret_pct"] = 100.0 * df["regret_ms"] / df["best_cost_ms"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Decision Accuracy", f"{ov['accuracy_pct']:.2f}% ({ov['correct']}/{ov['configs']})")
    c2.metric("Harmful Graph Selections", f"{ov['harmful_graph']} (0.00%)")
    c3.metric("Conservative Normal", str(ov["conservative_normal"]))
    c4.metric("Graph Sel / Win Rate", f"{ov['graph_selection_rate_pct']:.2f}% / {ov['actual_graph_win_rate_pct']:.2f}%")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Total Regret", fmt_ms(ov["total_regret_ms"], 4))
    c6.metric("Mean / Median Norm. Regret", f"{df['normalized_regret_pct'].mean():.2f}% / {df['normalized_regret_pct'].median():.2f}%")
    n_cov = 100.0 * df["pred_normal_interval_hit"].mean()
    g_cov = 100.0 * df["pred_graph_interval_hit"].mean()
    j_cov = 100.0 * (df["pred_normal_interval_hit"] & df["pred_graph_interval_hit"]).mean()
    c7.metric("Overall Coverage (N / G / Joint)", f"{n_cov:.1f}% / {g_cov:.1f}% / {j_cov:.1f}%")
    cd = ov["confidence_distribution"]
    c8.metric("Confidence (HIGH / LOW)", f"{cd.get('HIGH', 0)} / {cd.get('LOW', 0)}")

    fig_lat = _style_plotly(
        px.bar(
            df[df["expected_replays"] == 100],
            x="variant_name",
            y=["actual_normal_ms", "actual_graph_e2e_ms"],
            barmode="group",
            facet_col="batch_size",
            title=f"{bundle.display_name}: Normal vs Graph E2E Latency (N=100)",
            labels={"value": "Latency (ms)", "variant_name": "Architecture"},
        )
    )
    st.plotly_chart(fig_lat, width="stretch")

    cls_counts = df["classification"].value_counts().reset_index()
    cls_counts.columns = ["classification", "count"]
    fig_cls = _style_plotly(
        px.bar(
            cls_counts,
            x="classification",
            y="count",
            color="classification",
            title=f"{bundle.display_name}: Decision Classification Breakdown",
            labels={"count": "Configs (out of 36)", "classification": "Outcome"},
        )
    )
    st.plotly_chart(fig_cls, width="stretch")

    with st.expander("View Held-Out D_eval Results Table (`v5_deval_results.csv`)", expanded=False):
        st.dataframe(df, width="stretch")

    if bundle.graph_paths:
        with st.expander(f"Verified Analysis Charts ({len(bundle.graph_paths)} charts)", expanded=False):
            sel_png = st.selectbox("Select Chart", bundle.graph_paths, format_func=lambda p: p.name)
            st.image(str(sel_png), caption=f"{bundle.display_name} — {sel_png.name}")
