"""Configuration constants and paths for the V5 Combined Dashboard."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

ARTIFACTS_V5_DIR = BASE_DIR / "artifacts" / "v5"
PROFILES_DIR = BASE_DIR / "profiles"
DASHBOARD_RUNS_DIR = BASE_DIR / "results" / "v5" / "dashboard_runs"

NATIVE_PROFILES = {
    "rtx2050": {
        "gpu_match_substring": "RTX 2050",
        "label": "NVIDIA GeForce RTX 2050 (4 GB)",
        "profile_path": PROFILES_DIR / "rtx2050" / "v5_calibration_v2.json",
        "expected_sha256": "EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3",
        "max_safe_batch_size": 128,
    },
    "rtx5060ti": {
        "gpu_match_substring": "RTX 5060 Ti",
        "label": "NVIDIA GeForce RTX 5060 Ti (16 GB)",
        "profile_path": PROFILES_DIR / "rtx5060ti" / "v5_calibration_v2.json",
        "expected_sha256": "22280D5B800A9701532285C35BCDDC633D9F11CEC44D3E23E36A2D243132DDB5",
        "max_safe_batch_size": 256,
    },
}

WORKLOAD_VARIANTS = {
    "MLP (mlp_baseline)": {
        "variant_name": "mlp_baseline",
        "family": "mlp",
        "model_signature": "MLP:512->512->512->512->10",
        "description": "4-layer MLP (512->512->512->512->10, 793,098 params)",
    },
    "CNN (cnn_baseline)": {
        "variant_name": "cnn_baseline",
        "family": "cnn",
        "model_signature": "CNN:3x32x32->C32->10",
        "description": "Lightweight 2-conv CNN (3x32x32, C=32, 102,154 params)",
    },
    "Transformer (transformer_baseline)": {
        "variant_name": "transformer_baseline",
        "family": "transformer",
        "model_signature": "Transformer:L2_D128_H4_S64->10",
        "description": "2-layer Transformer Encoder (D=128, H=4, S=64, 402,698 params)",
    },
}

BATCH_LIMITS = (1, 256)
REPLAY_LIMITS = (1, 2000)
WARMUP_LIMITS = (5, 100)
TRIAL_LIMITS = (1, 15)

THEMES = {
    "Light Mode": {
        "bg": "#F8FAFC",
        "sidebar": "#F1F5F9",
        "card": "#FFFFFF",
        "elevated": "#F8FAFC",
        "border": "#CBD5E1",
        "text": "#0F172A",
        "muted": "#475569",
        "accent": "#0284C7",
        "accent_text": "#FFFFFF",
        "input_bg": "#FFFFFF",
        "plotly_template": "plotly_white",
        "plotly_bg": "#FFFFFF",
        "plotly_font": "#0F172A",
        "plotly_grid": "#E2E8F0",
    },
    "Dark Mode": {
        "bg": "#0B1120",
        "sidebar": "#111827",
        "card": "#172033",
        "elevated": "#1E293B",
        "border": "#334155",
        "text": "#F8FAFC",
        "muted": "#CBD5E1",
        "accent": "#38BDF8",
        "accent_text": "#0F172A",
        "input_bg": "#1E293B",
        "plotly_template": "plotly_dark",
        "plotly_bg": "#172033",
        "plotly_font": "#F8FAFC",
        "plotly_grid": "#334155",
    },
}

COLORS = {
    "bg": "#F8FAFC",
    "sidebar": "#F1F5F9",
    "card": "#FFFFFF",
    "elevated": "#F8FAFC",
    "border": "#CBD5E1",
    "normal": "#0284C7",
    "graph": "#16A34A",
    "warning": "#D97706",
    "danger": "#DC2626",
    "purple": "#7C3AED",
    "text": "#0F172A",
    "muted": "#475569",
}


def style_plotly(fig, theme_mode: str = "Light Mode"):
    """Apply consistent Light/Dark Mode colors to Plotly figures."""
    t = THEMES.get(theme_mode, THEMES["Light Mode"])
    font_color = t["plotly_font"]
    fig.update_layout(
        template=t["plotly_template"],
        paper_bgcolor=t["plotly_bg"],
        plot_bgcolor=t["plotly_bg"],
        font={"color": font_color},
        title={"font": {"color": font_color, "size": 14}},
        legend={"font": {"color": font_color}, "title": {"font": {"color": font_color}}},
    )
    fig.update_xaxes(
        gridcolor=t["plotly_grid"],
        tickfont={"color": font_color},
        title_font={"color": font_color},
    )
    fig.update_yaxes(
        gridcolor=t["plotly_grid"],
        tickfont={"color": font_color},
        title_font={"color": font_color},
    )
    fig.for_each_annotation(lambda a: a.update(font_color=font_color))
    return fig
