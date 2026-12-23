"""CPU-only unit tests for the Model Inference Lab."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
import torch

from dashboard.services.inference_lab_service import (
    _build_tv_model_and_meta,
    check_torchvision_availability,
    validate_checkpoint_upload,
)
from dashboard.services.result_service import load_recent_dashboard_runs, save_dashboard_run


def test_lab_imports_cleanly():
    import dashboard.components.model_inference_lab
    import dashboard.services.inference_lab_service
    assert hasattr(dashboard.components.model_inference_lab, "render_model_inference_lab")


def test_torchvision_availability_check():
    tv = check_torchvision_availability()
    assert tv.available is True
    assert tv.version != "N/A"


def test_checkpoint_upload_validation():
    assert validate_checkpoint_upload("model.pt", b"123")[0] is True
    assert validate_checkpoint_upload("model.pth", b"123")[0] is True
    assert validate_checkpoint_upload("model.ckpt", b"123")[0] is True
    assert validate_checkpoint_upload("evil.py", b"print(1)")[0] is False
    assert validate_checkpoint_upload("empty.pt", b"")[0] is False
    oversized = b"x" * (250 * 1024 * 1024 + 1)
    assert validate_checkpoint_upload("huge.pt", oversized)[0] is False


def test_malformed_and_wrong_arch_checkpoints_rejected():
    import torchvision.models as tv_models

    # Malformed bytes
    with pytest.raises(ValueError, match="Failed to safely load checkpoint"):
        _build_tv_model_and_meta("resnet18", checkpoint_bytes=b"not a valid torch zip", checkpoint_name="corrupt.pt")

    # Wrong architecture (MobileNetV3 weights into ResNet18)
    m_mob = tv_models.mobilenet_v3_small(weights=None)
    buf = io.BytesIO()
    torch.save(m_mob.state_dict(), buf)
    with pytest.raises(ValueError, match="Checkpoint incompatible with resnet18"):
        _build_tv_model_and_meta("resnet18", checkpoint_bytes=buf.getvalue(), checkpoint_name="mobilenet.pt")

    # Valid compatible checkpoint
    m_res = tv_models.resnet18(weights=None)
    buf_ok = io.BytesIO()
    torch.save(m_res.state_dict(), buf_ok)
    loaded_model, _, _, status = _build_tv_model_and_meta("resnet18", checkpoint_bytes=buf_ok.getvalue(), checkpoint_name="res_ok.pt")
    assert "Custom Uploaded Checkpoint" in status
    assert loaded_model is not None


def test_incompatible_checkpoint_produces_useful_error():
    buf = io.BytesIO()
    torch.save({"wrong_layer.weight": torch.zeros(2, 2)}, buf)
    with pytest.raises(ValueError, match="Checkpoint incompatible with resnet18"):
        _build_tv_model_and_meta("resnet18", checkpoint_bytes=buf.getvalue(), checkpoint_name="bad.pt")


def test_experiment_history_roundtrip(tmp_path: Path):
    rec = {
        "run_id": "img_test_01",
        "timestamp_utc": "2026-12-22T00:00:00Z",
        "lab_mode": "image_classification",
        "gpu_fingerprint": {"gpu_name": "NVIDIA GeForce RTX 2050"},
        "workload": {"architecture_variant": "mobilenet_v3_small", "batch_size": 1, "expected_replays": 50},
        "decision": {"confidence_level": "Uncalibrated (Experimental)", "selected_strategy": "Compare Both"},
        "execution": {
            "executed_strategy": "Compare Both",
            "actual_normal_ms": 10.0,
            "actual_graph_e2e_ms": 5.0,
            "speedup": 2.0,
            "peak_vram_mb": 25.0,
            "output_validated": True,
            "status": "COMPLETED",
        },
    }
    save_dashboard_run(rec, runs_dir=tmp_path)
    df = load_recent_dashboard_runs(runs_dir=tmp_path)
    assert len(df) == 1
    assert df.iloc[0]["run_id"] == "img_test_01"
    assert df.iloc[0]["lab_mode"] == "image_classification"
