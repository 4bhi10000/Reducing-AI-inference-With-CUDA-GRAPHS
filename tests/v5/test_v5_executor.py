"""CPU-only mocked integration tests for engine/v5/v5_executor.py."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from engine.v5.v5_executor import (
    OutputValidationEvidence,
    V5AdaptiveExecutor,
    V5ExecutionError,
    make_validation_key,
)
from tests.v5.helpers import make_mlp_descriptor, make_rtx5060ti_hw, make_v2_profile_dict, write_json


def _register_passing_evidence(executor: V5AdaptiveExecutor, desc) -> None:
    key = make_validation_key(desc, executor.target_hardware)
    executor.register_validation_evidence(
        OutputValidationEvidence(
            workload_key=key,
            rtol=1e-4,
            atol=1e-5,
            max_abs_diff=1e-6,
            max_rel_diff=1e-6,
            passed=True,
            validated_utc="2026-12-20T08:00:00+00:00",
        )
    )


@dataclass
class _CompatOK:
    compatible: bool = True
    reason: str = "ok"


@dataclass
class _CompatFail:
    compatible: bool = False
    reason: str = "data-dependent branch"


def _make_exec_with_mocks(compat=None, capture_err=None, replay_err=None):
    normal_exec = MagicMock()
    normal_exec.run_once.return_value = "normal_out"

    graph_exec = MagicMock()
    if capture_err is not None:
        graph_exec.capture.side_effect = capture_err
    else:
        graph_exec.capture.return_value = "graph_handle"

    if replay_err is not None:
        graph_exec.replay_once.side_effect = replay_err
    else:
        graph_exec.replay_once.return_value = "graph_out"

    compat_checker = MagicMock()
    compat_checker.check.return_value = compat if compat is not None else _CompatOK()

    executor = V5AdaptiveExecutor(
        target_hardware=make_rtx5060ti_hw(),
        compat_checker=compat_checker,
        normal_executor=normal_exec,
        graph_executor=graph_exec,
    )
    return executor, compat_checker, normal_exec, graph_exec


def test_graph_execution_path_high_confidence(tmp_path: Path) -> None:
    p = write_json(tmp_path / "v2.json", make_v2_profile_dict(n_residuals=30, magnitude=0.05))
    desc = make_mlp_descriptor(batch_size=16, expected_replays=100)
    executor, _, normal_exec, graph_exec = _make_exec_with_mocks()
    _register_passing_evidence(executor, desc)
    outcome = executor.execute(object(), object(), desc, p)
    assert outcome.selected_strategy == "CUDA Graph"
    assert outcome.executed_strategy == "CUDA Graph"
    assert outcome.runtime_fallback_occurred is False
    assert outcome.output_tensor == "graph_out"
    assert outcome.expected_replays == 100
    normal_exec.run_once.assert_not_called()
    graph_exec.capture.assert_called_once()
    graph_exec.replay_once.assert_called_once()

    # Explainability record is cleanly JSON-serializable without tensor payload
    payload = json.loads(json.dumps(outcome.to_dict()))
    assert payload["explainability"]["decision"]["reason_code"] == "GRAPH_HIGH_CONF_DOMINATES"
    assert "output_tensor" not in payload


def test_normal_execution_path_when_insufficient_residuals(tmp_path: Path) -> None:
    p = write_json(tmp_path / "n10.json", make_v2_profile_dict(n_residuals=10))
    executor, _, normal_exec, graph_exec = _make_exec_with_mocks()
    outcome = executor.execute(object(), object(), make_mlp_descriptor(batch_size=16, expected_replays=100), p)
    assert outcome.selected_strategy == "Normal CUDA"
    assert outcome.executed_strategy == "Normal CUDA"
    assert outcome.runtime_fallback_occurred is False
    assert outcome.explainability.decision.reason_code == "INSUFFICIENT_CALIBRATION"
    assert outcome.output_tensor == "normal_out"
    normal_exec.run_once.assert_called_once()
    graph_exec.capture.assert_not_called()


def test_capture_failure_safely_falls_back_to_normal(tmp_path: Path) -> None:
    p = write_json(tmp_path / "v2.json", make_v2_profile_dict(n_residuals=30))
    desc = make_mlp_descriptor(batch_size=16, expected_replays=100)
    executor, _, normal_exec, graph_exec = _make_exec_with_mocks(capture_err=RuntimeError("capture failed"))
    _register_passing_evidence(executor, desc)
    outcome = executor.execute(object(), object(), desc, p)
    assert outcome.selected_strategy == "CUDA Graph"
    assert outcome.executed_strategy == "Normal CUDA"
    assert outcome.runtime_fallback_occurred is True
    assert outcome.fallback_reason_code == "GRAPH_CAPTURE_FAILURE"
    assert "capture failed" in (outcome.fallback_error_message or "")
    normal_exec.run_once.assert_called_once()
    graph_exec.replay_once.assert_not_called()


def test_replay_failure_repeatable_falls_back_to_normal(tmp_path: Path) -> None:
    p = write_json(tmp_path / "v2.json", make_v2_profile_dict(n_residuals=30))
    desc = make_mlp_descriptor(batch_size=16, expected_replays=100)
    executor, _, normal_exec, _ = _make_exec_with_mocks(replay_err=RuntimeError("replay glitch"))
    _register_passing_evidence(executor, desc)
    outcome = executor.execute(object(), object(), desc, p, is_repeatable=True)
    assert outcome.selected_strategy == "CUDA Graph"
    assert outcome.executed_strategy == "Normal CUDA"
    assert outcome.runtime_fallback_occurred is True
    assert outcome.fallback_reason_code == "GRAPH_REPLAY_FAILURE"
    normal_exec.run_once.assert_called_once()


def test_replay_failure_non_repeatable_does_not_blindly_retry(tmp_path: Path) -> None:
    p = write_json(tmp_path / "v2.json", make_v2_profile_dict(n_residuals=30))
    desc = make_mlp_descriptor(batch_size=16, expected_replays=100)
    executor, _, normal_exec, _ = _make_exec_with_mocks(replay_err=RuntimeError("partial side effect"))
    _register_passing_evidence(executor, desc)
    with pytest.raises(V5ExecutionError) as exc_info:
        executor.execute(object(), object(), desc, p, is_repeatable=False)
    err = exc_info.value
    assert err.outcome.selected_strategy == "CUDA Graph"
    assert err.outcome.executed_strategy is None
    assert err.outcome.runtime_fallback_occurred is False
    assert err.outcome.fallback_reason_code == "GRAPH_REPLAY_FAILURE"
    assert err.outcome.output_validated is False
    normal_exec.run_once.assert_not_called()


def test_incompatible_workload_falls_back_safely(tmp_path: Path) -> None:
    p = write_json(tmp_path / "v2.json", make_v2_profile_dict(n_residuals=30))
    desc = make_mlp_descriptor(batch_size=16, expected_replays=100)
    executor, _, normal_exec, graph_exec = _make_exec_with_mocks(compat=_CompatFail())
    _register_passing_evidence(executor, desc)
    outcome = executor.execute(object(), object(), desc, p)
    assert outcome.selected_strategy == "CUDA Graph"
    assert outcome.executed_strategy == "Normal CUDA"
    assert outcome.runtime_fallback_occurred is True
    assert outcome.fallback_reason_code == "GRAPH_INCOMPATIBLE"
    graph_exec.capture.assert_not_called()
    normal_exec.run_once.assert_called_once()
