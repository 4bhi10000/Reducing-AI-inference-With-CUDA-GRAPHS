"""Automated tests for V4.1 Shared Calibration & Extended GPU Monitor."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from models.mlp import InferenceMLP
from scripts.adaptive_executor_v41 import AdaptiveCUDAExecutorV41
from scripts.gpu_monitor_v41 import GPUMonitorV41, parse_nvidia_smi_line


def test_v41_gpu_telemetry_fallback_parsing() -> None:
    line = "NVIDIA GeForce RTX 2050, 42 %, 1200 MiB, 4096 MiB, [N/A], 1455 MHz, [Not Supported], 55, P0"
    sample = parse_nvidia_smi_line(line, phase="test", elapsed_s=1.25)
    assert sample is not None
    assert sample.utilization_gpu_pct == 42.0
    assert sample.memory_used_mib == 1200.0
    assert sample.power_draw_w is None
    assert sample.sm_clock_mhz == 1455.0
    assert sample.mem_clock_mhz is None
    assert sample.temperature_c == 55.0
    assert sample.pstate == "P0"

    assert parse_nvidia_smi_line("malformed,line") is None


def test_v41_gpu_monitor_csv_logging(tmp_path: Path) -> None:
    mon = GPUMonitorV41(interval_s=0.2)
    sample = parse_nvidia_smi_line(
        "NVIDIA GeForce RTX 2050, 10 %, 500 MiB, 4096 MiB, 15.0 W, 1200 MHz, 6000 MHz, 45, P0",
        phase="unit_test",
        elapsed_s=0.5,
    )
    assert sample is not None
    mon.samples.append(sample)
    out_csv = mon.save_csv(tmp_path / "mon_v41.csv")
    text = out_csv.read_text(encoding="utf-8")
    assert "sm_clock_mhz" in text
    assert "pstate" in text
    assert "1200.0" in text


def test_v41_shared_calibration_and_cache_invalidation_cpu() -> None:
    model = InferenceMLP().eval()
    x = torch.randn(4, 512)
    executor = AdaptiveCUDAExecutorV41(warmup_iterations=2, calibration_trials=3, setup_trials=2)

    res1 = executor.calibrate_shared(model, x, expected_repetitions=10)
    assert executor.calibration_call_count == 1
    assert res1.get_decision("first_use")[0] == "Normal CUDA"
    assert res1.get_decision("cached")[0] == "Normal CUDA"

    # Second call hits cache
    res2 = executor.calibrate_shared(model, x, expected_repetitions=10)
    assert res2 is res1
    assert executor.calibration_call_count == 1

    # Changing threshold invalidates cache
    executor.min_improvement_pct = 12.0
    res3 = executor.calibrate_shared(model, x, expected_repetitions=10)
    assert res3 is not res1
    assert executor.calibration_call_count == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_v41_cuda_shared_calibration_first_use_vs_cached() -> None:
    device = torch.device("cuda")
    model = InferenceMLP().to(device).eval()
    executor = AdaptiveCUDAExecutorV41(
        min_improvement_pct=5.0,
        warmup_iterations=10,
        post_capture_warmup_replays=2,
        calibration_trials=5,
        setup_trials=3,
        clone_outputs=True,
    )

    x = torch.randn(1, 512, device=device)
    cal = executor.calibrate_shared(model, x, expected_repetitions=100)
    assert executor.calibration_call_count == 1
    assert cal.graph_capture_succeeded is True
    assert cal.output_validated is True

    # First-use includes C_setup, cached excludes C_setup
    assert cal.first_use_graph_total_ms == pytest.approx(
        cal.graph_setup_wall_ms + cal.cached_graph_total_ms, rel=1e-5
    )
    assert cal.first_use_selected_method == "CUDA Graph"
    assert cal.cached_selected_method == "CUDA Graph"

    # Calling execute_sequence for both scenarios reuses the single shared calibration
    inputs = [torch.randn(1, 512, device=device) for _ in range(4)]
    g_outs, cal_g, _, _ = executor.execute_sequence(
        model, inputs, expected_repetitions=100, scenario="cached", force_method="CUDA Graph"
    )
    n_outs, cal_n, _, _ = executor.execute_sequence(
        model, inputs, expected_repetitions=100, scenario="cached", force_method="Normal CUDA"
    )
    assert cal_g is cal and cal_n is cal
    assert executor.calibration_call_count == 1
    assert not torch.allclose(g_outs[0], g_outs[1])
    for go, no in zip(g_outs, n_outs):
        torch.testing.assert_close(go, no, rtol=1e-4, atol=1e-5)
