"""V5 hierarchical latency predictor with exact anchors and validated local pooling.

Follows reports/V5_DESIGN.md §9 and reports/V5_DECISION_RECORD.md Decision 2:
- Hierarchical match: workload_family -> model_signature -> architecture_variant -> input_shape.
- Family-only similarity alone never qualifies for HIGH confidence.
- Exact anchor batches return exact measured values (no linear-regression distortion).
- Interpolation permitted only between bracketing anchors with validated local pooling range.
- Extrapolation outside calibrated batch range is flagged and forces LOW confidence.
- All predictions are strictly validated as finite and > 0.
"""

from __future__ import annotations

from typing import Optional

from engine.v5.contracts import (
    REQUIRED_COMPONENTS,
    CalibrationAnchor,
    CalibrationProfile,
    LatencyPrediction,
    ResidualDistribution,
    WorkloadDescriptor,
    is_valid_positive_finite,
)


def _group_prefix(workload_family: str, model_signature: str, architecture_variant: str) -> str:
    return f"{workload_family.lower()}:{model_signature}:{architecture_variant}:"


def _exact_group_key(workload_family: str, model_signature: str, architecture_variant: str) -> str:
    return f"{_group_prefix(workload_family, model_signature, architecture_variant)}exact"


def _select_interpolation_group(
    profile: CalibrationProfile,
    descriptor: WorkloadDescriptor,
) -> tuple[Optional[str], Optional[tuple[int, int]], tuple[int, ...]]:
    """Select the narrowest validated local interpolation residual group for `descriptor`.

    Pooling is allowed ONLY when the group key shares the same workload_family,
    canonical model_signature, and architecture_variant, and every component has a
    validated_batch_range covering descriptor.batch_size.
    """
    prefix = _group_prefix(
        descriptor.workload_family, descriptor.model_signature, descriptor.architecture_variant
    )
    b = descriptor.batch_size
    candidates: list[tuple[int, str, tuple[int, int], tuple[int, ...]]] = []

    for gkey, comps in profile.residual_distributions.items():
        if not gkey.startswith(prefix):
            continue
        if not all(c in comps for c in REQUIRED_COMPONENTS):
            continue
        ranges = [comps[c].validated_batch_range for c in REQUIRED_COMPONENTS]
        if any(r is None for r in ranges):
            continue
        # Require all 3 components to share a validated batch range containing b
        r0 = ranges[0]
        assert r0 is not None
        if not all(r == r0 for r in ranges):
            continue
        r_min, r_max = r0
        if not (r_min <= b <= r_max):
            continue
        all_batches: set[int] = set()
        for c in REQUIRED_COMPONENTS:
            all_batches.update(comps[c].residual_batch_sizes)
        span = r_max - r_min
        candidates.append((span, gkey, (r_min, r_max), tuple(sorted(all_batches))))

    if not candidates:
        return None, None, ()
    candidates.sort(key=lambda item: (item[0], item[1]))
    _, best_key, best_range, best_batches = candidates[0]
    return best_key, best_range, best_batches


def _validate_positive_prediction(l_normal: float, l_graph: float, c_setup: float) -> None:
    for name, val in (
        ("l_normal_ms", l_normal),
        ("l_graph_ms", l_graph),
        ("c_setup_ms", c_setup),
    ):
        if not is_valid_positive_finite(val):
            raise ValueError(f"Predicted {name} must be finite and > 0, got {val!r}")


def _interpolate_value(b: int, b_low: int, v_low: float, b_high: int, v_high: float) -> float:
    if b_high == b_low:
        return float(v_low)
    alpha = (b - b_low) / (b_high - b_low)
    return float(v_low + alpha * (v_high - v_low))


def predict_latency(
    descriptor: WorkloadDescriptor,
    profile: Optional[CalibrationProfile],
) -> Optional[LatencyPrediction]:
    """Generate point latency predictions for `descriptor` using `profile`.

    Returns None only when `profile` is None (missing calibration profile).
    Raises ValueError if computed predictions are non-finite or non-positive.
    """
    if profile is None:
        return None

    fam = descriptor.workload_family.lower()
    non_batch_shape = descriptor.input_shape[1:]
    n = descriptor.expected_replays

    # Level 1: Exact hierarchical match (family + signature + variant + non-batch shape)
    exact_arch_anchors: list[CalibrationAnchor] = [
        a
        for a in profile.anchors
        if a.workload_family.lower() == fam
        and a.model_signature == descriptor.model_signature
        and a.architecture_variant == descriptor.architecture_variant
        and a.input_shape[1:] == non_batch_shape
    ]
    exact_arch_anchors.sort(key=lambda a: a.batch_size)

    if exact_arch_anchors:
        b = descriptor.batch_size
        # Exact batch match -> return exact anchor values without regression distortion
        for a in exact_arch_anchors:
            if a.batch_size == b:
                _validate_positive_prediction(a.l_normal_ms, a.l_graph_ms, a.c_setup_ms)
                gkey = _exact_group_key(fam, descriptor.model_signature, descriptor.architecture_variant)
                if gkey not in profile.residual_distributions:
                    # Also allow an exact-batch validated pooling group if explicitly provided
                    interp_key, pool_range, pool_batches = _select_interpolation_group(profile, descriptor)
                    gkey_use = interp_key if interp_key is not None else gkey
                else:
                    gkey_use = gkey
                    pool_range = None
                    pool_batches = ()
                return LatencyPrediction(
                    l_normal_ms=float(a.l_normal_ms),
                    l_graph_ms=float(a.l_graph_ms),
                    c_setup_ms=float(a.c_setup_ms),
                    expected_replays=n,
                    t_normal_point_ms=float(n * a.l_normal_ms),
                    t_graph_point_ms=float(a.c_setup_ms + n * a.l_graph_ms),
                    match_level="exact",
                    residual_group_key=gkey_use,
                    anchor_batches_used=(int(a.batch_size),),
                    extrapolated=False,
                    is_unseen_architecture=False,
                    pooling_neighbourhood=pool_range,
                    pooled_batch_sizes=pool_batches,
                )

        min_b = exact_arch_anchors[0].batch_size
        max_b = exact_arch_anchors[-1].batch_size

        # Extrapolation outside calibrated anchor batch span -> strictly flagged
        if b < min_b or b > max_b:
            ref = exact_arch_anchors[0] if b < min_b else exact_arch_anchors[-1]
            _validate_positive_prediction(ref.l_normal_ms, ref.l_graph_ms, ref.c_setup_ms)
            return LatencyPrediction(
                l_normal_ms=float(ref.l_normal_ms),
                l_graph_ms=float(ref.l_graph_ms),
                c_setup_ms=float(ref.c_setup_ms),
                expected_replays=n,
                t_normal_point_ms=float(n * ref.l_normal_ms),
                t_graph_point_ms=float(ref.c_setup_ms + n * ref.l_graph_ms),
                match_level="extrapolated_batch",
                residual_group_key=None,
                anchor_batches_used=(int(ref.batch_size),),
                extrapolated=True,
                is_unseen_architecture=False,
            )

        # Piecewise linear interpolation between closest bracketing anchors
        low = exact_arch_anchors[0]
        high = exact_arch_anchors[-1]
        for a in exact_arch_anchors:
            if a.batch_size < b:
                low = a
            elif a.batch_size > b:
                high = a
                break
        l_norm = _interpolate_value(b, low.batch_size, low.l_normal_ms, high.batch_size, high.l_normal_ms)
        l_gr = _interpolate_value(b, low.batch_size, low.l_graph_ms, high.batch_size, high.l_graph_ms)
        c_set = _interpolate_value(b, low.batch_size, low.c_setup_ms, high.batch_size, high.c_setup_ms)
        _validate_positive_prediction(l_norm, l_gr, c_set)

        interp_key, pool_range, pool_batches = _select_interpolation_group(profile, descriptor)
        return LatencyPrediction(
            l_normal_ms=l_norm,
            l_graph_ms=l_gr,
            c_setup_ms=c_set,
            expected_replays=n,
            t_normal_point_ms=float(n * l_norm),
            t_graph_point_ms=float(c_set + n * l_gr),
            match_level="interpolated_batch",
            residual_group_key=interp_key,
            anchor_batches_used=(int(low.batch_size), int(high.batch_size)),
            extrapolated=False,
            is_unseen_architecture=False,
            pooling_neighbourhood=pool_range,
            pooled_batch_sizes=pool_batches,
        )

    # Level 2: Family-only match (unseen architecture / signature / non-batch shape)
    fam_anchors = sorted(
        (a for a in profile.anchors if a.workload_family.lower() == fam),
        key=lambda a: a.batch_size,
    )
    if fam_anchors:
        b = descriptor.batch_size
        nearest = min(fam_anchors, key=lambda a: abs(a.batch_size - b))
        _validate_positive_prediction(nearest.l_normal_ms, nearest.l_graph_ms, nearest.c_setup_ms)
        extrap = b < fam_anchors[0].batch_size or b > fam_anchors[-1].batch_size
        return LatencyPrediction(
            l_normal_ms=float(nearest.l_normal_ms),
            l_graph_ms=float(nearest.l_graph_ms),
            c_setup_ms=float(nearest.c_setup_ms),
            expected_replays=n,
            t_normal_point_ms=float(n * nearest.l_normal_ms),
            t_graph_point_ms=float(nearest.c_setup_ms + n * nearest.l_graph_ms),
            match_level="family_only",
            residual_group_key=None,
            anchor_batches_used=(int(nearest.batch_size),),
            extrapolated=extrap,
            is_unseen_architecture=True,
        )

    # Level 3: No family match at all (use NaN, never fabricated ms values)
    nan = float("nan")
    return LatencyPrediction(
        l_normal_ms=nan,
        l_graph_ms=nan,
        c_setup_ms=nan,
        expected_replays=n,
        t_normal_point_ms=nan,
        t_graph_point_ms=nan,
        match_level="no_match",
        residual_group_key=None,
        anchor_batches_used=(),
        extrapolated=True,
        is_unseen_architecture=True,
    )
