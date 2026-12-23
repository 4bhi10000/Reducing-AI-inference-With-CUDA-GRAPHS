"""CPU-only validation tests for the V5 Combined Live Execution and Research Dashboard."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from dashboard.services.hardware_service import LiveGPUStatus, find_matching_native_profile, get_live_gpu_status
from dashboard.services.research_data_service import load_cross_gpu_comparison, load_gpu_evidence
from dashboard.services.result_service import load_recent_dashboard_runs, save_dashboard_run
from dashboard.services.v5_adapter import plan_workload
from dashboard.utils.validation import validate_live_workload_config
from engine.v5.contracts import V5HardwareFingerprint


def test_dashboard_modules_import_cleanly():
    import dashboard.app
    import dashboard.config
    import dashboard.components.cross_gpu_comparison
    import dashboard.components.decision_explainer
    import dashboard.components.gpu_monitor
    import dashboard.components.live_execution
    import dashboard.components.overview
    import dashboard.components.research_analytics
    import dashboard.components.sidebar
    assert hasattr(dashboard.app, "main")


def test_research_analytics_load_both_gpus():
    b2050 = load_gpu_evidence("rtx2050")
    b5060 = load_gpu_evidence("rtx5060ti")
    assert len(b2050.eval_results_df) == 36
    assert len(b2050.eval_raw_trials_df) == 252
    assert len(b2050.graph_paths) == 15
    assert b2050.summary["overall"]["accuracy_pct"] == 72.22

    assert len(b5060.eval_results_df) == 36
    assert len(b5060.eval_raw_trials_df) == 252
    assert len(b5060.graph_paths) == 15
    assert b5060.summary["overall"]["accuracy_pct"] == 66.67


def test_cross_gpu_comparison_loads_correctly():
    metrics, df, graphs = load_cross_gpu_comparison()
    assert len(df) == 72
    assert set(df["gpu"].unique()) == {"rtx2050", "rtx5060ti"}
    assert len(graphs) == 7
    assert metrics["recalculated_metrics"]["rtx2050"]["overall"]["harmful_graph"] == 0
    assert metrics["recalculated_metrics"]["rtx5060ti"]["overall"]["harmful_graph"] == 0


def test_missing_evidence_raises_clear_error():
    with pytest.raises(ValueError):
        load_gpu_evidence("rtx9999")


def test_hardware_mismatch_handled_safely():
    fake_fp = V5HardwareFingerprint(
        gpu_name="NVIDIA GeForce RTX 9999",
        compute_capability="99.0",
        total_vram_mb=24576,
        pytorch_version="2.14.1+cu130",
        cuda_runtime_version="13.0",
        device_index=0,
        device_type="cuda",
    )
    fake_status = LiveGPUStatus(
        cuda_available=True,
        gpu_name="NVIDIA GeForce RTX 9999",
        architecture_label="Unknown",
        compute_capability="99.0",
        total_vram_mb=24576,
        free_vram_mb=20000.0,
        used_vram_mb=4576.0,
        cuda_runtime_version="13.0",
        pytorch_version="2.14.1+cu130",
        python_version="3.14.7",
        driver_version="999.99",
        gpu_util_pct=0.0,
        temperature_c=40.0,
        power_draw_w=10.0,
        sm_clock_mhz=210.0,
        mem_clock_mhz=405.0,
        telemetry_available=True,
        timestamp_utc="2026-12-22T00:00:00Z",
        fingerprint=fake_fp,
    )
    match = find_matching_native_profile(fake_status)
    assert match.found is False
    assert match.profile_path is None
    assert "will NOT be loaded" in match.message

    pre = plan_workload(fake_status, match, "mlp_baseline", 16, 100, 20, 5)
    assert pre.valid is True
    assert pre.plan_record is not None
    assert pre.plan_record.decision.confidence.level == "LOW"
    assert pre.plan_record.decision.selected_strategy == "Normal CUDA"


def test_invalid_workload_configurations_rejected():
    r1 = validate_live_workload_config("unknown_model", 16, 100, 20, 5)
    assert r1.valid is False
    r2 = validate_live_workload_config("mlp_baseline", 0, 100, 20, 5)
    assert r2.valid is False
    r3 = validate_live_workload_config("mlp_baseline", 256, 100, 20, 5, max_gpu_batch=128)
    assert r3.valid is False
    r4 = validate_live_workload_config("mlp_baseline", 16, 0, 20, 5)
    assert r4.valid is False


def test_low_confidence_extrapolation_forces_normal_fallback():
    rtx2050_fp = V5HardwareFingerprint(
        gpu_name="NVIDIA GeForce RTX 2050",
        compute_capability="8.6",
        total_vram_mb=4096,
        pytorch_version="2.14.1+cu130",
        cuda_runtime_version="13.0",
        device_index=0,
        device_type="cuda",
        driver_version="581.29",
        python_version="3.14.7",
    )
    status = LiveGPUStatus(
        cuda_available=True,
        gpu_name="NVIDIA GeForce RTX 2050",
        architecture_label="Ampere",
        compute_capability="8.6",
        total_vram_mb=4096,
        free_vram_mb=3000.0,
        used_vram_mb=1096.0,
        cuda_runtime_version="13.0",
        pytorch_version="2.14.1+cu130",
        python_version="3.14.7",
        driver_version="581.29",
        gpu_util_pct=0.0,
        temperature_c=45.0,
        power_draw_w=10.0,
        sm_clock_mhz=210.0,
        mem_clock_mhz=405.0,
        telemetry_available=True,
        timestamp_utc="2026-12-22T00:00:00Z",
        fingerprint=rtx2050_fp,
    )
    match = find_matching_native_profile(status)
    assert match.found is True and match.checksum_valid is True

    pre = plan_workload(status, match, "mlp_baseline", 128, 1000, 20, 5)
    assert pre.valid is True
    assert pre.plan_record.decision.confidence.level == "LOW"
    assert pre.plan_record.decision.selected_strategy == "Normal CUDA"
    assert pre.plan_record.decision.reason_code == "BATCH_EXTRAPOLATED"


def test_dashboard_run_saved_separately(tmp_path: Path):
    rec = {
        "run_id": "test_run_001",
        "timestamp_utc": "2026-12-22T00:00:00Z",
        "gpu_fingerprint": {"gpu_name": "NVIDIA GeForce RTX 2050"},
        "workload": {"architecture_variant": "mlp_baseline", "batch_size": 16, "expected_replays": 100},
        "decision": {"confidence_level": "HIGH", "selected_strategy": "Normal CUDA"},
        "execution": {"executed_strategy": "Normal CUDA", "actual_normal_ms": 1.23, "actual_graph_e2e_ms": None, "speedup": None, "status": "SUCCESS"},
    }
    saved = save_dashboard_run(rec, runs_dir=tmp_path)
    assert saved.exists()
    df = load_recent_dashboard_runs(runs_dir=tmp_path)
    assert len(df) == 1
    assert df.iloc[0]["run_id"] == "test_run_001"


def test_frozen_profiles_and_packages_unmodified():
    p2050 = hashlib.sha256(Path("profiles/rtx2050/v5_calibration_v2.json").read_bytes()).hexdigest().upper()
    p5060 = hashlib.sha256(Path("profiles/rtx5060ti/v5_calibration_v2.json").read_bytes()).hexdigest().upper()
    assert p2050 == "EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3"
    assert p5060 == "22280D5B800A9701532285C35BCDDC633D9F11CEC44D3E23E36A2D243132DDB5"
    # Also ensure get_live_gpu_status works safely under CUDA_VISIBLE_DEVICES=""
    st_cpu = get_live_gpu_status()
    assert st_cpu.pytorch_version != ""
