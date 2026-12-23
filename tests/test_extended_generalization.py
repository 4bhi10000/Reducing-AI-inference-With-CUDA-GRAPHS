"""Tests for extended architecture variants and profile-based generalizing selector."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine.generalizing_selector import (
    AnchorPoint,
    ProfileBasedGeneralizingSelector,
    extract_workload_features,
)
from models.variants import get_extended_variants


def test_all_variants_cpu_forward_and_features() -> None:
    variants = get_extended_variants()
    assert len(variants) == 10
    for v in variants:
        model = v.model_factory().eval()
        x = v.input_factory(2, torch.device("cpu"))
        with torch.inference_mode():
            out = model(x)
        assert out.shape == (2, 10)
        feats = extract_workload_features(model, x)
        assert feats.model_family == v.family
        assert feats.batch_size == 2
        assert feats.parameter_count > 0
        if v.family == "transformer":
            assert feats.sequence_length in (32, 64, 128)
        else:
            assert feats.sequence_length is None


def test_profile_based_selector_interpolation_extrapolation_and_uncertainty() -> None:
    sel = ProfileBasedGeneralizingSelector(min_improvement_pct=5.0)
    variants = {v.variant_name: v for v in get_extended_variants()}

    # No anchors -> uncertain fallback
    m_base = variants["mlp_baseline"].model_factory().eval()
    x_32 = variants["mlp_baseline"].input_factory(32, torch.device("cpu"))
    f_32 = extract_workload_features(m_base, x_32)
    pred_empty = sel.predict_from_anchors(f_32, expected_replays=100)
    assert pred_empty.selected_strategy == "Normal CUDA"
    assert pred_empty.confidence == "uncertain_no_anchors"

    # Register anchors at B=1, 16, 64
    for b in (1, 16, 64):
        sel.register_anchor("mlp", AnchorPoint(b, 0.7, 0.05, 4.0, f_32.parameter_count, b * 512))

    # Interpolated unseen batch B=32, N=1000 -> confident CUDA Graph
    pred_interp = sel.predict_from_anchors(f_32, expected_replays=1000, is_new_architecture=False)
    assert pred_interp.selected_strategy == "CUDA Graph"
    assert pred_interp.extrapolated is False
    assert pred_interp.confidence == "confident_graph"

    # Extrapolated unseen batch B=128 > 64 -> flags extrapolated uncertainty
    x_128 = variants["mlp_baseline"].input_factory(128, torch.device("cpu"))
    f_128 = extract_workload_features(m_base, x_128)
    pred_extrap = sel.predict_from_anchors(f_128, expected_replays=1000, is_new_architecture=False)
    assert pred_extrap.extrapolated is True
    assert "extrapolated" in pred_extrap.confidence

    # Unseen architecture -> flags unseen_arch uncertainty
    m_deep = variants["mlp_deep"].model_factory().eval()
    x_deep = variants["mlp_deep"].input_factory(16, torch.device("cpu"))
    f_deep = extract_workload_features(m_deep, x_deep)
    pred_arch = sel.predict_from_anchors(f_deep, expected_replays=1000, is_new_architecture=True)
    assert pred_arch.confidence == "uncertain_unseen_arch"
