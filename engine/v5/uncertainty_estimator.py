"""V5 finite-sample split-conformal log-space uncertainty estimator.

Implements reports/V5_DESIGN.md §2–§3 and reports/V5_DECISION_RECORD.md Decision 1:
- r_i = ln(y_i / y_hat_i) for strictly finite, positive actual & predicted values.
- Sort ascending |r|_(1) <= ... <= |r|_(n).
- Rank k = ceil((n + 1) * 0.90); at n = 30, k = 28 -> sorted_abs_r[27].
- If k > n, DO NOT clamp k to n; return undefined quantile/expansion factor & invalid interval.
- F = exp(|r|_(k)), interval [y_hat / F, y_hat * F].

Marginal 90% coverage relies on exchangeability between calibration and future observations
and does NOT imply 90% simultaneous joint coverage across the three latency components.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

from engine.v5.contracts import (
    N_MIN,
    QUANTILE_METHOD,
    TARGET_MARGINAL_COVERAGE,
    PredictionInterval,
    ResidualDistribution,
    is_valid_finite_number,
    is_valid_positive_finite,
)


def compute_log_residual(actual_ms: float, predicted_ms: float) -> float:
    """Compute multiplicative log-space residual r = ln(actual / predicted)."""
    if not is_valid_positive_finite(actual_ms):
        raise ValueError(f"actual_ms must be finite and > 0, got {actual_ms!r}")
    if not is_valid_positive_finite(predicted_ms):
        raise ValueError(f"predicted_ms must be finite and > 0, got {predicted_ms!r}")
    r = math.log(float(actual_ms) / float(predicted_ms))
    if not math.isfinite(r):
        raise ValueError(f"Non-finite log residual computed from {actual_ms!r} / {predicted_ms!r}")
    return r


def compute_split_conformal_rank(n_observations: int, target_coverage: float = TARGET_MARGINAL_COVERAGE) -> int:
    """Return 1-indexed finite-sample split-conformal rank k = ceil((n + 1) * target_coverage)."""
    if isinstance(n_observations, bool) or not isinstance(n_observations, int) or n_observations < 0:
        raise ValueError(f"n_observations must be an integer >= 0, got {n_observations!r}")
    if not is_valid_positive_finite(target_coverage) or float(target_coverage) >= 1.0:
        raise ValueError(f"target_coverage must lie in (0, 1), got {target_coverage!r}")
    return int(math.ceil((n_observations + 1) * float(target_coverage)))


def build_residual_distribution_from_logs(
    component: str,
    group_key: str,
    partition_id: str,
    residuals_log: Sequence[float],
    residual_batch_sizes: tuple[int, ...] = (),
    validated_batch_range: Optional[tuple[int, int]] = None,
    observation_ids: tuple[str, ...] = (),
    quantile_level: float = TARGET_MARGINAL_COVERAGE,
    n_min: int = N_MIN,
) -> ResidualDistribution:
    """Construct a ResidualDistribution from validated finite log-space residuals."""
    cleaned: list[float] = []
    for r in residuals_log:
        if not is_valid_finite_number(r):
            raise ValueError(f"Non-finite residual in '{group_key}/{component}': {r!r}")
        cleaned.append(float(r))

    n = len(cleaned)
    k = compute_split_conformal_rank(n, target_coverage=quantile_level)

    q_abs_log: Optional[float]
    expansion_factor: Optional[float]
    if n == 0 or k > n:
        # Never clamp k to n when k > n: finite-sample conformal quantile is undefined (+inf).
        q_abs_log = None
        expansion_factor = None
        is_sufficient = False
    else:
        sorted_abs = sorted(abs(v) for v in cleaned)
        q_abs_log = sorted_abs[k - 1]
        exp_val = math.exp(q_abs_log)
        if not math.isfinite(exp_val) or exp_val < 1.0:
            q_abs_log = None
            expansion_factor = None
            is_sufficient = False
        else:
            expansion_factor = exp_val
            is_sufficient = (n >= n_min) and (k <= n)

    return ResidualDistribution(
        component=component,
        group_key=group_key,
        partition_id=partition_id,
        residuals_log=tuple(cleaned),
        n_observations=n,
        quantile_level=float(quantile_level),
        quantile_method=QUANTILE_METHOD,
        conformal_rank_k=k,
        q_abs_log=q_abs_log,
        expansion_factor=expansion_factor,
        is_sufficient=is_sufficient,
        residual_batch_sizes=tuple(residual_batch_sizes),
        validated_batch_range=validated_batch_range,
        observation_ids=tuple(observation_ids),
        marginal_coverage_only=True,
        empirically_bounded_only=True,
    )


def build_residual_distribution_from_pairs(
    component: str,
    group_key: str,
    partition_id: str,
    actual_predicted_pairs: Iterable[tuple[float, float]],
    residual_batch_sizes: tuple[int, ...] = (),
    validated_batch_range: Optional[tuple[int, int]] = None,
    observation_ids: tuple[str, ...] = (),
    quantile_level: float = TARGET_MARGINAL_COVERAGE,
    n_min: int = N_MIN,
) -> ResidualDistribution:
    """Compute r_i = ln(actual_i / predicted_i) for each pair and build a ResidualDistribution."""
    logs = [compute_log_residual(actual, pred) for actual, pred in actual_predicted_pairs]
    return build_residual_distribution_from_logs(
        component=component,
        group_key=group_key,
        partition_id=partition_id,
        residuals_log=logs,
        residual_batch_sizes=residual_batch_sizes,
        validated_batch_range=validated_batch_range,
        observation_ids=observation_ids,
        quantile_level=quantile_level,
        n_min=n_min,
    )


def estimate_interval(
    component: str,
    point_ms: float,
    distribution: Optional[ResidualDistribution],
    n_min: int = N_MIN,
) -> PredictionInterval:
    """Build a multiplicative split-conformal PredictionInterval [point / F, point * F].

    Does NOT manufacture an interval from insufficient or undefined residuals.
    """
    if not is_valid_positive_finite(point_ms):
        return PredictionInterval(
            component=component,
            point_ms=float(point_ms) if isinstance(point_ms, (int, float)) else math.nan,
            lower_ms=None,
            upper_ms=None,
            expansion_factor=None,
            n_residuals=(distribution.n_observations if distribution is not None else 0),
            valid=False,
            invalid_reason="INVALID_LATENCY",
        )

    p = float(point_ms)
    if distribution is None:
        return PredictionInterval(
            component=component,
            point_ms=p,
            lower_ms=None,
            upper_ms=None,
            expansion_factor=None,
            n_residuals=0,
            valid=False,
            invalid_reason="INSUFFICIENT_CALIBRATION",
        )

    if distribution.quantile_method != QUANTILE_METHOD:
        return PredictionInterval(
            component=component,
            point_ms=p,
            lower_ms=None,
            upper_ms=None,
            expansion_factor=None,
            n_residuals=distribution.n_observations,
            valid=False,
            invalid_reason="INVALID_INTERVAL",
        )

    if not math.isclose(float(distribution.quantile_level), TARGET_MARGINAL_COVERAGE, rel_tol=0.0, abs_tol=1e-9):
        return PredictionInterval(
            component=component,
            point_ms=p,
            lower_ms=None,
            upper_ms=None,
            expansion_factor=None,
            n_residuals=distribution.n_observations,
            valid=False,
            invalid_reason="INVALID_INTERVAL",
        )

    if distribution.conformal_rank_k > distribution.n_observations or distribution.n_observations == 0:
        return PredictionInterval(
            component=component,
            point_ms=p,
            lower_ms=None,
            upper_ms=None,
            expansion_factor=None,
            n_residuals=distribution.n_observations,
            valid=False,
            invalid_reason="INVALID_INTERVAL",
        )

    if distribution.n_observations < n_min:
        return PredictionInterval(
            component=component,
            point_ms=p,
            lower_ms=None,
            upper_ms=None,
            expansion_factor=None,
            n_residuals=distribution.n_observations,
            valid=False,
            invalid_reason="INSUFFICIENT_CALIBRATION",
        )

    factor = distribution.expansion_factor
    if factor is None or not is_valid_positive_finite(factor) or float(factor) < 1.0:
        return PredictionInterval(
            component=component,
            point_ms=p,
            lower_ms=None,
            upper_ms=None,
            expansion_factor=None,
            n_residuals=distribution.n_observations,
            valid=False,
            invalid_reason="INVALID_INTERVAL",
        )

    f = float(factor)
    lower = p / f
    upper = p * f
    if not (is_valid_positive_finite(lower) and is_valid_positive_finite(upper) and lower <= p <= upper):
        return PredictionInterval(
            component=component,
            point_ms=p,
            lower_ms=None,
            upper_ms=None,
            expansion_factor=f,
            n_residuals=distribution.n_observations,
            valid=False,
            invalid_reason="INVALID_INTERVAL",
        )

    return PredictionInterval(
        component=component,
        point_ms=p,
        lower_ms=lower,
        upper_ms=upper,
        expansion_factor=f,
        n_residuals=distribution.n_observations,
        valid=True,
        invalid_reason=None,
    )
