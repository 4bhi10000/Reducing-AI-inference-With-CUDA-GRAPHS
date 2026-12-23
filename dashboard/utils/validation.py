"""Input and workload validation helpers for live dashboard execution."""

from __future__ import annotations

from dataclasses import dataclass

from dashboard.config import BATCH_LIMITS, REPLAY_LIMITS, TRIAL_LIMITS, WARMUP_LIMITS, WORKLOAD_VARIANTS


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    reason: str = ""


def validate_live_workload_config(
    variant_name: str,
    batch_size: int,
    expected_replays: int,
    warmup_iterations: int,
    trials: int,
    max_gpu_batch: int = 128,
) -> ValidationResult:
    """Validate user-selected workload parameters against strict safety bounds."""
    valid_variants = {v["variant_name"] for v in WORKLOAD_VARIANTS.values()}
    if variant_name not in valid_variants:
        return ValidationResult(False, f"Unsupported workload variant: {variant_name!r}")

    if not isinstance(batch_size, int) or isinstance(batch_size, bool):
        return ValidationResult(False, "Batch size must be an integer.")
    if batch_size < BATCH_LIMITS[0] or batch_size > min(BATCH_LIMITS[1], max_gpu_batch):
        return ValidationResult(
            False,
            f"Batch size {batch_size} outside safe range [{BATCH_LIMITS[0]}, {min(BATCH_LIMITS[1], max_gpu_batch)}] for this GPU.",
        )

    if not isinstance(expected_replays, int) or isinstance(expected_replays, bool):
        return ValidationResult(False, "Expected repetitions N must be an integer.")
    if expected_replays < REPLAY_LIMITS[0] or expected_replays > REPLAY_LIMITS[1]:
        return ValidationResult(
            False,
            f"Expected repetitions N={expected_replays} outside safe range [{REPLAY_LIMITS[0]}, {REPLAY_LIMITS[1]}].",
        )

    if not isinstance(warmup_iterations, int) or warmup_iterations < WARMUP_LIMITS[0] or warmup_iterations > WARMUP_LIMITS[1]:
        return ValidationResult(
            False,
            f"Warmup count {warmup_iterations} outside safe range [{WARMUP_LIMITS[0]}, {WARMUP_LIMITS[1]}].",
        )

    if not isinstance(trials, int) or trials < TRIAL_LIMITS[0] or trials > TRIAL_LIMITS[1]:
        return ValidationResult(
            False,
            f"Trial count {trials} outside safe range [{TRIAL_LIMITS[0]}, {TRIAL_LIMITS[1]}].",
        )

    return ValidationResult(True, "OK")
