"""V5 calibration profile loader, validator, and provenance manager.

Supports:
- Native V5 schema_version=2 profiles with independent D_res residual distributions.
- Read-only loading of legacy schema_version=1 9-anchor profiles (always zero residuals -> LOW confidence).

Never modifies existing profiles and never treats historical A/B/C evaluation CSVs/JSONs
as calibration residuals.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from engine.v5.contracts import (
    LEGACY_SCHEMA_VERSION_V1,
    N_MIN,
    QUANTILE_METHOD,
    REQUIRED_COMPONENTS,
    SCHEMA_VERSION_V2,
    TARGET_MARGINAL_COVERAGE,
    CalibrationAnchor,
    CalibrationProfile,
    ResidualDistribution,
    V5HardwareFingerprint,
    is_valid_finite_number,
    is_valid_positive_finite,
    is_valid_positive_int,
)
from engine.v5.hardware_matcher import HardwareMatchResult, match_hardware
from engine.v5.uncertainty_estimator import build_residual_distribution_from_logs

_FORBIDDEN_EVAL_KEYS: frozenset[str] = frozenset(
    {"decision_correct", "miss_type", "actual_faster_strategy", "harmful_misprediction", "conservative_miss"}
)


@dataclass(frozen=True)
class LoadedCalibration:
    """Result of loading and matching a calibration profile against target hardware."""

    profile: Optional[CalibrationProfile]
    match_result: HardwareMatchResult
    schema_version: Optional[int]
    has_v5_residuals: bool
    is_legacy_profile: bool
    error_code: Optional[str] = None
    error_message: Optional[str] = None


def _reject_historical_eval_payload(payload: dict[str, Any], path: Path) -> None:
    """Guard against accidentally feeding historical A/B/C evaluation artifacts as V5 profiles."""
    norm_path = str(path).replace("\\", "/").lower()
    forbidden_segments = (
        "/comparison_b/",
        "/extended_workloads/",
        "/results/generalized/",
        "/version_3/",
        "/version_4/",
        "/version_4_1/",
    )
    if any(seg in norm_path for seg in forbidden_segments):
        raise ValueError(
            f"Refusing to load evaluation artifact '{path}' as a V5 calibration profile."
        )
    if _FORBIDDEN_EVAL_KEYS.intersection(payload.keys()):
        raise ValueError(
            f"Refusing to load '{path}': payload contains evaluation-result fields "
            f"{sorted(_FORBIDDEN_EVAL_KEYS.intersection(payload.keys()))}."
        )


_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _validate_sha256_hex(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_HEX_RE.match(value):
        raise ValueError(
            f"{field_name} must be a 64-character hexadecimal SHA-256 string, got {value!r}."
        )
    return value.upper()


def _validate_anchor_dict(raw: dict[str, Any], index: int) -> CalibrationAnchor:
    if not isinstance(raw, dict):
        raise ValueError(f"Anchor at index {index} must be a dict.")
    for k in ("workload_family", "model_signature", "architecture_variant", "input_shape", "batch_size", "l_normal_ms", "l_graph_ms", "c_setup_ms"):
        if k not in raw:
            raise ValueError(f"Anchor at index {index} missing required field '{k}'.")
    shape = raw["input_shape"]
    if not isinstance(shape, list) or not shape or not all(is_valid_positive_int(d) for d in shape):
        raise ValueError(f"Anchor {index} has invalid input_shape: {shape!r}")
    batch = raw["batch_size"]
    if not is_valid_positive_int(batch) or batch != shape[0]:
        raise ValueError(f"Anchor {index} batch_size ({batch!r}) must match input_shape[0] ({shape[0]}).")
    for lat_key in ("l_normal_ms", "l_graph_ms", "c_setup_ms"):
        if not is_valid_positive_finite(raw[lat_key]):
            raise ValueError(f"Anchor {index} '{lat_key}' must be finite and > 0, got {raw[lat_key]!r}")
    return CalibrationAnchor(
        workload_family=str(raw["workload_family"]).lower(),
        model_signature=str(raw["model_signature"]),
        architecture_variant=str(raw["architecture_variant"]),
        input_shape=tuple(int(d) for d in shape),
        batch_size=int(batch),
        l_normal_ms=float(raw["l_normal_ms"]),
        l_graph_ms=float(raw["l_graph_ms"]),
        c_setup_ms=float(raw["c_setup_ms"]),
        dtype=(str(raw["dtype"]) if raw.get("dtype") is not None else None),
        parameter_count=(int(raw["parameter_count"]) if raw.get("parameter_count") is not None else None),
        input_elements=(int(raw["input_elements"]) if raw.get("input_elements") is not None else None),
        expected_replays_calibration=(
            int(raw["expected_replays_calibration"]) if raw.get("expected_replays_calibration") is not None else None
        ),
        timestamp_utc=(str(raw["timestamp_utc"]) if raw.get("timestamp_utc") is not None else None),
    )


def _parse_residual_distribution(
    raw: dict[str, Any],
    expected_component: str,
    group_key: str,
    d_fit_partition_id: str,
    d_eval_partition_id: Optional[str],
    n_min: int,
) -> ResidualDistribution:
    if not isinstance(raw, dict):
        raise ValueError(f"Residual distribution for {group_key}/{expected_component} must be a dict.")
    comp = str(raw.get("component", ""))
    if comp != expected_component or comp not in REQUIRED_COMPONENTS:
        raise ValueError(f"Component mismatch in {group_key}: expected '{expected_component}', got '{comp}'.")
    part_id = str(raw.get("partition_id", "")).strip()
    if not part_id:
        raise ValueError(f"Residual distribution {group_key}/{comp} missing required partition_id.")
    if part_id == d_fit_partition_id:
        raise ValueError(
            f"Data leakage detected: residual partition_id '{part_id}' matches D_fit partition_id."
        )
    if d_eval_partition_id is not None and part_id == d_eval_partition_id:
        raise ValueError(
            f"Data leakage detected: residual partition_id '{part_id}' matches D_eval partition_id."
        )
    q_method = str(raw.get("quantile_method", ""))
    if q_method != QUANTILE_METHOD:
        raise ValueError(
            f"Unsupported quantile_method '{q_method}' in {group_key}/{comp}; required '{QUANTILE_METHOD}'."
        )
    q_level = raw.get("quantile_level", TARGET_MARGINAL_COVERAGE)
    if not is_valid_positive_finite(q_level) or not math.isclose(float(q_level), TARGET_MARGINAL_COVERAGE, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"quantile_level must be {TARGET_MARGINAL_COVERAGE}, got {q_level!r}")
    logs = raw.get("residuals_log")
    if not isinstance(logs, list) or not all(is_valid_finite_number(v) for v in logs):
        raise ValueError(f"residuals_log in {group_key}/{comp} must be a list of finite floats.")
    declared_n = raw.get("n_observations")
    if not isinstance(declared_n, int) or isinstance(declared_n, bool) or declared_n != len(logs):
        raise ValueError(
            f"n_observations ({declared_n!r}) does not match len(residuals_log) ({len(logs)}) in {group_key}/{comp}."
        )
    raw_batches = raw.get("residual_batch_sizes", [])
    if not isinstance(raw_batches, list) or not all(is_valid_positive_int(b) for b in raw_batches):
        raise ValueError(f"Invalid residual_batch_sizes in {group_key}/{comp}: {raw_batches!r}")
    vrange_raw = raw.get("validated_batch_range")
    vrange: Optional[tuple[int, int]] = None
    if vrange_raw is not None:
        if (
            not isinstance(vrange_raw, list)
            or len(vrange_raw) != 2
            or not all(is_valid_positive_int(b) for b in vrange_raw)
            or vrange_raw[0] > vrange_raw[1]
        ):
            raise ValueError(f"Invalid validated_batch_range in {group_key}/{comp}: {vrange_raw!r}")
        vrange = (int(vrange_raw[0]), int(vrange_raw[1]))
        if not all(vrange[0] <= int(b) <= vrange[1] for b in raw_batches):
            raise ValueError(
                f"residual_batch_sizes {raw_batches!r} contain batch outside validated_batch_range "
                f"{list(vrange)!r} in {group_key}/{comp}."
            )

    obs_ids_raw = raw.get("observation_ids", [])
    obs_ids: tuple[str, ...] = ()
    if obs_ids_raw:
        if not isinstance(obs_ids_raw, list) or not all(isinstance(x, str) and x.strip() for x in obs_ids_raw):
            raise ValueError(f"observation_ids in {group_key}/{comp} must be a list of non-empty strings.")
        if len(obs_ids_raw) != len(logs):
            raise ValueError(
                f"observation_ids length ({len(obs_ids_raw)}) must match residuals_log length ({len(logs)}) "
                f"in {group_key}/{comp}."
            )
        if len(set(obs_ids_raw)) != len(obs_ids_raw):
            raise ValueError(
                f"Duplicate observation_ids detected in {group_key}/{comp}: repeated observations "
                "must not be counted as independent out-of-sample residuals."
            )
        obs_ids = tuple(obs_ids_raw)

    return build_residual_distribution_from_logs(
        component=comp,
        group_key=group_key,
        partition_id=part_id,
        residuals_log=[float(v) for v in logs],
        residual_batch_sizes=tuple(sorted(set(int(b) for b in raw_batches))),
        validated_batch_range=vrange,
        observation_ids=obs_ids,
        quantile_level=float(q_level),
        n_min=n_min,
    )


def parse_v2_profile(payload: dict[str, Any], profile_sha256: Optional[str] = None) -> CalibrationProfile:
    """Validate and construct a CalibrationProfile from a schema_version=2 dict."""
    if payload.get("schema_version") != SCHEMA_VERSION_V2:
        raise ValueError(f"Expected schema_version={SCHEMA_VERSION_V2}, got {payload.get('schema_version')!r}.")
    for req in ("profile_id", "created_utc", "hardware_profile", "provenance", "anchors", "residual_distributions", "n_min_required"):
        if req not in payload:
            raise ValueError(f"V5 schema-v2 profile missing required field '{req}'.")

    n_min = payload["n_min_required"]
    if not is_valid_positive_int(n_min) or n_min != N_MIN:
        raise ValueError(f"n_min_required must equal {N_MIN}, got {n_min!r}.")

    hw = V5HardwareFingerprint.from_dict(payload["hardware_profile"])
    prov = payload["provenance"]
    if not isinstance(prov, dict):
        raise ValueError("provenance must be a dict.")
    for pkey in (
        "warmup_iterations",
        "calibration_trials",
        "post_capture_warmup_replays",
        "seed",
        "partition_id",
        "output_clone_policy",
        "raw_trials_sha256",
    ):
        if pkey not in prov or prov[pkey] is None:
            raise ValueError(f"provenance missing required field '{pkey}'.")
    _validate_sha256_hex(prov["raw_trials_sha256"], "provenance.raw_trials_sha256")
    d_fit_part = str(prov["partition_id"]).strip()
    if not d_fit_part:
        raise ValueError("provenance.partition_id must be non-empty.")
    d_eval_part_raw = prov.get("d_eval_partition_id")
    d_eval_part = str(d_eval_part_raw).strip() if d_eval_part_raw else None
    if d_eval_part is not None and d_eval_part == d_fit_part:
        raise ValueError(f"Data leakage detected: D_eval partition_id '{d_eval_part}' matches D_fit partition_id.")

    anchors_raw = payload["anchors"]
    if not isinstance(anchors_raw, list) or not anchors_raw:
        raise ValueError("anchors must be a non-empty list.")
    anchors = tuple(_validate_anchor_dict(a, i) for i, a in enumerate(anchors_raw))

    res_raw = payload["residual_distributions"]
    if not isinstance(res_raw, dict):
        raise ValueError("residual_distributions must be a dict.")
    parsed_res: dict[str, dict[str, ResidualDistribution]] = {}
    for gkey, comps_raw in res_raw.items():
        if not isinstance(comps_raw, dict):
            raise ValueError(f"residual_distributions['{gkey}'] must be a dict.")
        parsed_comps: dict[str, ResidualDistribution] = {}
        for comp_name, dist_raw in comps_raw.items():
            parsed_comps[comp_name] = _parse_residual_distribution(
                dist_raw, comp_name, gkey, d_fit_part, d_eval_part, n_min=n_min
            )
        parsed_res[str(gkey)] = parsed_comps

    return CalibrationProfile(
        schema_version=SCHEMA_VERSION_V2,
        profile_id=str(payload["profile_id"]),
        created_utc=str(payload["created_utc"]),
        hardware_profile=hw,
        provenance=dict(prov),
        anchors=anchors,
        residual_distributions=parsed_res,
        n_min_required=int(n_min),
        legacy_source_note=(str(payload["legacy_source_note"]) if payload.get("legacy_source_note") is not None else None),
        profile_sha256=profile_sha256,
    )


def parse_legacy_v1_profile(payload: dict[str, Any], profile_sha256: Optional[str] = None) -> CalibrationProfile:
    """Read-only adapter for legacy schema_version=1 9-anchor profiles.

    Always sets residual_distributions={} (zero residuals -> LOW confidence).
    Never fabricates residuals or modifies the file on disk.
    """
    hw_raw = payload.get("hardware_profile")
    if not isinstance(hw_raw, dict):
        raise ValueError("Legacy v1 profile missing hardware_profile dict.")
    src_prov = payload.get("source_provenance", {}) if isinstance(payload.get("source_provenance"), dict) else {}
    orig_hw = src_prov.get("original_hardware_fingerprint", {}) if isinstance(src_prov.get("original_hardware_fingerprint"), dict) else {}
    hw_merged = dict(hw_raw)
    if "driver_version" not in hw_merged and orig_hw.get("driver_version"):
        hw_merged["driver_version"] = orig_hw["driver_version"]
    if "python_version" not in hw_merged and orig_hw.get("python_version"):
        hw_merged["python_version"] = orig_hw["python_version"]
    hw = V5HardwareFingerprint.from_dict(hw_merged)

    anchors_map = payload.get("anchors")
    if not isinstance(anchors_map, dict):
        raise ValueError("Legacy v1 profile 'anchors' must be a dict keyed by family.")
    anchors: list[CalibrationAnchor] = []
    for fam, items in sorted(anchors_map.items()):
        if not isinstance(items, list):
            raise ValueError(f"Legacy v1 anchors['{fam}'] must be a list.")
        for idx, it in enumerate(items):
            if not isinstance(it, dict):
                raise ValueError(f"Legacy v1 anchor {fam}[{idx}] must be a dict.")
            for lat_key in ("l_normal_ms", "l_graph_ms", "c_setup_ms"):
                if not is_valid_positive_finite(it.get(lat_key)):
                    raise ValueError(f"Legacy v1 anchor {fam}[{idx}] invalid '{lat_key}': {it.get(lat_key)!r}")
            batch = it.get("batch_size")
            if not is_valid_positive_int(batch):
                raise ValueError(f"Legacy v1 anchor {fam}[{idx}] invalid batch_size: {batch!r}")
            shape_raw = it.get("input_shape")
            if isinstance(shape_raw, list) and shape_raw and all(is_valid_positive_int(d) for d in shape_raw):
                shape = tuple(int(d) for d in shape_raw)
            else:
                elems = int(it.get("input_elements", batch))
                per_sample = max(1, elems // int(batch))
                shape = (int(batch), per_sample)
            anchors.append(
                CalibrationAnchor(
                    workload_family=str(it.get("workload_type", fam)).lower(),
                    model_signature=str(it.get("model_signature", f"{fam}_legacy_unknown_sig")),
                    architecture_variant=str(it.get("architecture", f"{fam}_baseline")),
                    input_shape=shape,
                    batch_size=int(batch),
                    l_normal_ms=float(it["l_normal_ms"]),
                    l_graph_ms=float(it["l_graph_ms"]),
                    c_setup_ms=float(it["c_setup_ms"]),
                    dtype=(str(it["dtype"]) if it.get("dtype") is not None else None),
                    parameter_count=(int(it["parameter_count"]) if it.get("parameter_count") is not None else None),
                    input_elements=(int(it["input_elements"]) if it.get("input_elements") is not None else None),
                    expected_replays_calibration=(
                        int(it["expected_replays_calibration"]) if it.get("expected_replays_calibration") is not None else None
                    ),
                    timestamp_utc=(str(it["timestamp_utc"]) if it.get("timestamp_utc") is not None else None),
                )
            )
    if not anchors:
        raise ValueError("Legacy v1 profile contains no anchors.")

    return CalibrationProfile(
        schema_version=LEGACY_SCHEMA_VERSION_V1,
        profile_id=f"legacy_v1_{hw.slug}",
        created_utc=str(src_prov.get("created_utc", "unknown")),
        hardware_profile=hw,
        provenance={"legacy_schema_version": 1, "has_v5_residuals": False},
        anchors=tuple(anchors),
        residual_distributions={},
        n_min_required=N_MIN,
        legacy_source_note=(
            "Read-only legacy schema_version=1 9-anchor profile; contains ZERO independent "
            "out-of-sample residuals and therefore always yields LOW confidence."
        ),
        profile_sha256=profile_sha256,
    )


class CalibrationManager:
    """Loads and validates V5 calibration profiles with strict hardware & leakage guards."""

    def load_profile(
        self,
        profile_path: str | Path,
        target_hardware: V5HardwareFingerprint,
        allow_transfer: bool = False,
        allow_legacy_v1: bool = True,
    ) -> LoadedCalibration:
        """Load a V5 schema-v2 profile (or read-only legacy v1) without touching disk."""
        path = Path(profile_path)
        if not path.exists():
            return LoadedCalibration(
                profile=None,
                match_result=match_hardware(None, target_hardware, allow_transfer=False),
                schema_version=None,
                has_v5_residuals=False,
                is_legacy_profile=False,
                error_code="MISSING_PROFILE",
                error_message=f"Calibration profile not found: {path}",
            )

        raw_bytes = path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest().upper()
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid JSON in calibration profile '{path}': {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"Calibration profile '{path}' root must be a JSON object.")

        _reject_historical_eval_payload(payload, path)

        schema_ver = payload.get("schema_version")
        if schema_ver == SCHEMA_VERSION_V2:
            profile = parse_v2_profile(payload, profile_sha256=sha256)
            is_legacy = False
        elif schema_ver == LEGACY_SCHEMA_VERSION_V1:
            if not allow_legacy_v1:
                raise ValueError(f"Legacy schema_version=1 profile rejected: {path}")
            profile = parse_legacy_v1_profile(payload, profile_sha256=sha256)
            is_legacy = True
        else:
            raise ValueError(f"Unsupported profile schema_version={schema_ver!r} in '{path}'.")

        match = match_hardware(profile.hardware_profile, target_hardware, allow_transfer=allow_transfer)
        has_res = any(
            dist.n_observations > 0
            for comps in profile.residual_distributions.values()
            for dist in comps.values()
        )
        return LoadedCalibration(
            profile=profile,
            match_result=match,
            schema_version=profile.schema_version,
            has_v5_residuals=has_res,
            is_legacy_profile=is_legacy,
        )
