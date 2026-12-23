"""Streamlit entry point for the V5 Combined Live Execution and Research Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from dashboard.components.cross_gpu_comparison import render_cross_gpu_comparison
from dashboard.components.decision_explainer import render_decision_explainer
from dashboard.components.gpu_monitor import render_gpu_monitor
from dashboard.components.live_execution import render_live_execution
from dashboard.components.model_inference_lab import render_model_inference_lab
from dashboard.components.overview import render_overview
from dashboard.components.research_analytics import render_research_analytics
from dashboard.components.sidebar import render_sidebar
from dashboard.config import THEMES
from dashboard.services.hardware_service import find_matching_native_profile, get_live_gpu_status


def _inject_theme_css(theme_mode: str) -> None:
    t = THEMES.get(theme_mode, THEMES["Light Mode"])
    shadow = "0 1px 3px rgba(15, 23, 42, 0.08)" if theme_mode == "Light Mode" else "none"
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {t["bg"]};
            color: {t["text"]};
        }}
        [data-testid="stHeader"] {{
            background-color: {t["bg"]};
        }}
        [data-testid="stSidebar"] {{
            background-color: {t["sidebar"]};
            border-right: 1px solid {t["border"]};
        }}
        [data-testid="stSidebar"] * {{
            color: {t["text"]};
        }}
        h1, h2, h3, h4, h5, h6, p, li, label, span {{
            color: {t["text"]};
        }}
        .stCaption, [data-testid="stCaptionContainer"] p {{
            color: {t["muted"]} !important;
        }}
        [data-testid="stMetric"] {{
            background-color: {t["card"]};
            border: 1px solid {t["border"]};
            border-radius: 10px;
            padding: 10px 12px;
            box-shadow: {shadow};
        }}
        [data-testid="stMetricLabel"] p,
        [data-testid="stMetricLabel"] label,
        [data-testid="stMetricLabel"] div {{
            color: {t["muted"]} !important;
            font-weight: 600 !important;
            font-size: 0.78rem !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            word-break: normal !important;
            overflow-wrap: break-word !important;
        }}
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] div {{
            color: {t["text"]} !important;
            font-weight: 700 !important;
            font-size: 0.98rem !important;
            line-height: 1.25 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            word-break: normal !important;
            overflow-wrap: break-word !important;
        }}
        [data-testid="stMetricDelta"] div {{
            color: {t["accent"]} !important;
        }}
        [data-testid="stExpander"] {{
            background-color: {t["card"]};
            border: 1px solid {t["border"]};
            border-radius: 8px;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary span,
        [data-testid="stExpander"] summary p {{
            color: {t["text"]} !important;
        }}
        [data-testid="stAlert"],
        [data-testid="stAlert"] > div,
        [data-testid="stAlertContainer"],
        div[role="alert"],
        [data-baseweb="notification"] {{
            background-color: {t["card"]} !important;
            border: 1px solid {t["border"]} !important;
            color: {t["text"]} !important;
        }}
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] div,
        [data-testid="stAlertContainer"] p,
        div[role="alert"] p,
        [data-baseweb="notification"] p {{
            color: {t["text"]} !important;
        }}
        div[data-baseweb="select"] > div, input, textarea {{
            background-color: {t["input_bg"]} !important;
            color: {t["text"]} !important;
            border-color: {t["border"]} !important;
        }}
        div[data-baseweb="select"] > div > div:last-child {{
            background-color: transparent !important;
        }}
        div[data-baseweb="select"] svg,
        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploader"] span {{
            color: {t["muted"]} !important;
            fill: {t["muted"]} !important;
        }}
        [data-testid="stNumberInputStepDown"],
        [data-testid="stNumberInputStepUp"] {{
            background-color: {t["elevated"]} !important;
            color: {t["text"]} !important;
            border-color: {t["border"]} !important;
        }}
        span[data-baseweb="tag"] {{
            background-color: {t["elevated"]} !important;
            color: {t["text"]} !important;
            border: 1px solid {t["border"]} !important;
        }}
        [data-baseweb="tab-list"] button {{
            color: {t["muted"]} !important;
        }}
        [data-baseweb="tab-list"] button[aria-selected="true"] {{
            color: {t["accent"]} !important;
            border-bottom-color: {t["accent"]} !important;
        }}
        [data-baseweb="popover"] ul, [data-baseweb="menu"] {{
            background-color: {t["card"]} !important;
            color: {t["text"]} !important;
        }}
        [data-testid="stFileUploader"] section {{
            background-color: {t["card"]} !important;
            border: 1px dashed {t["border"]} !important;
            color: {t["text"]} !important;
        }}
        [data-testid="stTable"] table, .stDataFrame {{
            background-color: {t["card"]};
            color: {t["text"]};
        }}
        [data-testid="stTable"] th, [data-testid="stTable"] td {{
            color: {t["text"]} !important;
            border-color: {t["border"]} !important;
        }}
        button[kind="primary"] {{
            background-color: {t["accent"]} !important;
            color: {t["accent_text"]} !important;
            border: 1px solid {t["accent"]} !important;
            font-weight: 600 !important;
        }}
        button[kind="primary"] p, button[kind="primary"] span {{
            color: {t["accent_text"]} !important;
        }}
        button[kind="secondary"] {{
            background-color: {t["elevated"]} !important;
            color: {t["text"]} !important;
            border: 1px solid {t["border"]} !important;
        }}
        .block-container {{
            max-width: 100% !important;
            padding-left: 2rem;
            padding-right: 2rem;
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Adaptive CUDA Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    gpu_status = get_live_gpu_status()
    profile_match = find_matching_native_profile(gpu_status)
    page, theme_mode = render_sidebar(gpu_status, profile_match)
    _inject_theme_css(theme_mode)

    if page == "Overview":
        render_overview(gpu_status, profile_match)
    elif page == "Live Adaptive Execution":
        render_live_execution(gpu_status, profile_match)
    elif page == "Model Inference Lab":
        render_model_inference_lab(gpu_status, profile_match)
    elif page == "Adaptive Decision Engine":
        render_decision_explainer(gpu_status, profile_match)
    elif page == "GPU Monitor":
        render_gpu_monitor()
    elif page == "Research Analytics":
        render_research_analytics()
    elif page == "GPU Performance Comparison":
        render_cross_gpu_comparison()


if __name__ == "__main__":
    main()
