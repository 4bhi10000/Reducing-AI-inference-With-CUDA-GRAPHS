"""Shared synthetic fixtures for CPU-only V5 unit tests (no CUDA)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

from engine.v5.contracts import (
    COMPONENT_GRAPH,
    COMPONENT_NORMAL,
    COMPONENT_SETUP,
    N_MIN,
    OUTPUT_CLONE_POLICY,
    QUANTILE_METHOD,
    SCHEMA_VERSION_V2,
    TARGET_MARGINAL_COVERAGE,
    V5HardwareFingerprint,
    WorkloadDescriptor,
)


def make_rtx5060ti_hw(
    driver_version: Optional[str] = "610.88",
    python_version: Optional[str] = "3.12.10",
    pytorch_version: str = "2.14.1+cu130",
    cuda_runtime_version: str = "13.0",
) -> V5HardwareFingerprint:
    return V5HardwareFingerprint(
        gpu_name="NVIDIA GeForce RTX 5060 Ti",
        compute_capability="12.0",
        total_vram_mb=16311,
        pytorch_version=pytorch_version,
        cuda_runtime_version=cuda_runtime_version,
        device_index=0,
        device_type="cuda",
        driver_version=driver_version,
        python_version=python_version,
    )


def make_rtx2050_hw(
    driver_version: Optional[str] = "581.29",
    python_version: Optional[str] = "3.14.7",
) -> V5HardwareFingerprint:
    return V5HardwareFingerprint(
        gpu_name="NVIDIA GeForce RTX 2050",
        compute_capability="8.6",
        total_vram_mb=4096,
        pytorch_version="2.14.1+cu130",
        cuda_runtime_version="13.0",
        device_index=0,
        device_type="cuda",
        driver_version=driver_version,
        python_version=python_version,
    )


def make_mlp_descriptor(
    batch_size: int = 16,
    expected_replays: int = 100,
    model_signature: str = "MLP:512->512->512->512->10",
    architecture_variant: str = "mlp_baseline",
    workload_family: str = "mlp",
    features: int = 512,
) -> WorkloadDescriptor:
    return WorkloadDescriptor(
        workload_family=workload_family,
        model_signature=model_signature,
        architecture_variant=architecture_variant,
        input_shape=(batch_size, features),
        batch_size=batch_size,
        dtype="torch.float32",
        parameter_count=793098,
        input_elements=batch_size * features,
        expected_replays=expected_replays,
        sequence_length=None,
    )


def make_residual_dict(
    component: str,
    group_key: str,
    n: int = 30,
    magnitude: float = 0.05,
    partition_id: str = "rtx5060ti_dres_01",
    residual_batch_sizes: Optional[list[int]] = None,
    validated_batch_range: Optional[list[int]] = None,
) -> dict:
    # Alternating +/- logs with linearly spaced magnitudes so rank k=28 is exact and obvious
    logs = [((i + 1) / max(1, n)) * magnitude * (1.0 if i % 2 == 0 else -1.0) for i in range(n)]
    return {
        "component": component,
        "group_key": group_key,
        "partition_id": partition_id,
        "residuals_log": logs,
        "n_observations": len(logs),
        "quantile_level": TARGET_MARGINAL_COVERAGE,
        "quantile_method": QUANTILE_METHOD,
        "residual_batch_sizes": residual_batch_sizes if residual_batch_sizes is not None else [1, 16, 64],
        "validated_batch_range": validated_batch_range,
        "observation_ids": [f"{partition_id}:{group_key}:{component}:obs_{i}" for i in range(len(logs))],
    }


def make_v2_profile_dict(
    hw: Optional[V5HardwareFingerprint] = None,
    n_residuals: int = 30,
    magnitude: float = 0.05,
    include_interp_group: bool = False,
    d_fit_partition: str = "rtx5060ti_dfit_01",
    d_res_partition: str = "rtx5060ti_dres_01",
    d_eval_partition: str = "rtx5060ti_deval_01",
    normal_latencies: tuple[float, float, float] = (1.0, 1.0, 1.0),
    graph_latencies: tuple[float, float, float] = (0.1, 0.1, 0.1),
    setup_latencies: tuple[float, float, float] = (2.0, 2.0, 2.0),
) -> dict:
    hw_obj = hw if hw is not None else make_rtx5060ti_hw()
    exact_key = "mlp:MLP:512->512->512->512->10:mlp_baseline:exact"
    anchors = []
    for b, ln, lg, cs in zip((1, 16, 64), normal_latencies, graph_latencies, setup_latencies):
        anchors.append(
            {
                "workload_family": "mlp",
                "model_signature": "MLP:512->512->512->512->10",
                "architecture_variant": "mlp_baseline",
                "input_shape": [b, 512],
                "batch_size": b,
                "l_normal_ms": ln,
                "l_graph_ms": lg,
                "c_setup_ms": cs,
                "dtype": "torch.float32",
                "parameter_count": 793098,
                "input_elements": b * 512,
                "expected_replays_calibration": 100,
                "timestamp_utc": "2026-12-20T08:00:00+00:00",
            }
        )
    res_dists = {
        exact_key: {
            COMPONENT_NORMAL: make_residual_dict(COMPONENT_NORMAL, exact_key, n=n_residuals, magnitude=magnitude, partition_id=d_res_partition),
            COMPONENT_GRAPH: make_residual_dict(COMPONENT_GRAPH, exact_key, n=n_residuals, magnitude=magnitude, partition_id=d_res_partition),
            COMPONENT_SETUP: make_residual_dict(COMPONENT_SETUP, exact_key, n=n_residuals, magnitude=magnitude, partition_id=d_res_partition),
        }
    }
    if include_interp_group:
        interp_key = "mlp:MLP:512->512->512->512->10:mlp_baseline:interp_1_64"
        res_dists[interp_key] = {
            COMPONENT_NORMAL: make_residual_dict(COMPONENT_NORMAL, interp_key, n=n_residuals, magnitude=magnitude, partition_id=d_res_partition, residual_batch_sizes=[2, 6, 8, 12, 24, 48], validated_batch_range=[1, 64]),
            COMPONENT_GRAPH: make_residual_dict(COMPONENT_GRAPH, interp_key, n=n_residuals, magnitude=magnitude, partition_id=d_res_partition, residual_batch_sizes=[2, 6, 8, 12, 24, 48], validated_batch_range=[1, 64]),
            COMPONENT_SETUP: make_residual_dict(COMPONENT_SETUP, interp_key, n=n_residuals, magnitude=magnitude, partition_id=d_res_partition, residual_batch_sizes=[2, 6, 8, 12, 24, 48], validated_batch_range=[1, 64]),
        }
    return {
        "schema_version": SCHEMA_VERSION_V2,
        "profile_id": "synthetic_v5_profile",
        "created_utc": "2026-12-20T08:00:00+00:00",
        "hardware_profile": hw_obj.to_dict(),
        "provenance": {
            "warmup_iterations": 50,
            "calibration_trials": 7,
            "post_capture_warmup_replays": 3,
            "seed": 42,
            "partition_id": d_fit_partition,
            "d_eval_partition_id": d_eval_partition,
            "output_clone_policy": OUTPUT_CLONE_POLICY,
            "raw_trials_sha256": "A" * 64,
        },
        "anchors": anchors,
        "residual_distributions": res_dists,
        "n_min_required": N_MIN,
        "legacy_source_note": None,
    }


def write_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
