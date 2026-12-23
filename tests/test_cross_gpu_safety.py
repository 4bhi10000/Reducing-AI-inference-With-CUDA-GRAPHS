"""Pre-benchmark safety tests for hardware isolation, output roots, and raw-trial metrics.

Written with stdlib `unittest` so it runs cleanly under both `python -m unittest` and `pytest`.
Does NOT execute any benchmarks or modify historical RTX 2050 files.
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from benchmarks import run_cross_gpu_validation as xgpu
from benchmarks import run_extended_experiments as ext_exp
from engine.adaptive_executor import AdaptiveExecutor
from engine.generalizing_selector import (
    AnchorPoint,
    ProfileBasedGeneralizingSelector,
    extract_workload_features,
)
from engine.hardware_profile import (
    HardwareFingerprint,
    ensure_output_matches_hardware,
    make_gpu_slug,
    resolve_profile_dir,
)
from models.mlp import InferenceMLP


def _make_rtx2050() -> HardwareFingerprint:
    return HardwareFingerprint(
        gpu_name="NVIDIA GeForce RTX 2050",
        compute_capability="8.6",
        total_vram_mb=4096,
        pytorch_version="2.14.1+cu130",
        cuda_runtime_version="13.0",
        device_index=0,
        device_type="cuda",
    )


def _make_rtx5060ti() -> HardwareFingerprint:
    return HardwareFingerprint(
        gpu_name="NVIDIA GeForce RTX 5060 Ti",
        compute_capability="12.0",
        total_vram_mb=16311,
        pytorch_version="2.14.1+cu130",
        cuda_runtime_version="13.0",
        device_index=0,
        device_type="cuda",
    )


class TestHardwareProfileIsolation(unittest.TestCase):
    def test_slug_generation_and_profile_dir(self) -> None:
        hw2050 = _make_rtx2050()
        hw5060 = _make_rtx5060ti()
        self.assertEqual(make_gpu_slug(hw2050.gpu_name), "rtx2050")
        self.assertEqual(make_gpu_slug(hw5060.gpu_name), "rtx5060ti")
        self.assertNotEqual(
            resolve_profile_dir("profiles", hw2050),
            resolve_profile_dir("profiles", hw5060),
        )

    def test_adaptive_executor_cache_keys_distinguish_gpus_on_same_cuda_index(self) -> None:
        hw2050 = _make_rtx2050()
        hw5060 = _make_rtx5060ti()
        self.assertNotEqual(hw2050.key(), hw5060.key())

        ex_a = AdaptiveExecutor(
            model=InferenceMLP(),
            device="cpu",
            warmup_iterations=1,
            calibration_trials=1,
            hardware_profile=hw2050,
        )
        ex_b = AdaptiveExecutor(
            model=InferenceMLP(),
            device="cpu",
            warmup_iterations=1,
            calibration_trials=1,
            hardware_profile=hw5060,
        )
        x = torch.randn(2, 512)
        ex_a.select_execution(expected_replays=10, batch_size=2, sample_input=x)
        ex_b.select_execution(expected_replays=10, batch_size=2, sample_input=x)
        key_a = next(iter(ex_a._cache.keys()))
        key_b = next(iter(ex_b._cache.keys()))
        self.assertEqual(key_a.device, key_b.device)
        self.assertNotEqual(key_a, key_b)

    def test_selector_profile_save_load_strict_no_fallback(self) -> None:
        hw2050 = _make_rtx2050()
        hw5060 = _make_rtx5060ti()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            profiles_root = tmp_root / "profiles"

            # Saving without hardware fingerprint must fail
            sel_untagged = ProfileBasedGeneralizingSelector()
            with self.assertRaises(ValueError):
                sel_untagged.save_profile(profiles_root / "untagged.json")

            # Save authentic-shaped mock profile strictly inside tmp dir for RTX 2050
            sel2050 = ProfileBasedGeneralizingSelector(min_improvement_pct=5.0, hardware_profile=hw2050)
            for b in (1, 16, 64):
                sel2050.register_anchor("mlp", AnchorPoint(b, 0.7, 0.05, 4.0, 793098, b * 512))
            p2050 = resolve_profile_dir(profiles_root, hw2050) / "extended_anchors.json"
            sel2050.save_profile(p2050)

            # Missing RTX 5060 Ti profile must raise FileNotFoundError (no fallback to rtx2050)
            with self.assertRaises(FileNotFoundError):
                ProfileBasedGeneralizingSelector.load_profile_for_hardware(
                    profiles_root, "extended_anchors.json", hw5060
                )

            # Loading RTX 2050 profile as RTX 5060 Ti with allow_transfer=False must raise ValueError
            with self.assertRaises(ValueError):
                ProfileBasedGeneralizingSelector.load_profile(
                    p2050, expected_hardware=hw5060, allow_transfer=False
                )

            # Explicit allow_transfer=True works and tags prediction clearly
            transferred = ProfileBasedGeneralizingSelector.load_profile(
                p2050, expected_hardware=hw5060, allow_transfer=True
            )
            self.assertTrue(transferred.is_cross_gpu_transfer)
            model = InferenceMLP().eval()
            feats = extract_workload_features(model, torch.randn(16, 512))
            pred = transferred.predict_from_anchors(feats, expected_replays=1000)
            self.assertTrue(pred.is_cross_gpu_transfer)
            self.assertIn("[CROSS-GPU TRANSFER:", pred.reason)

            # Matching hardware loads with allow_transfer=False
            local = ProfileBasedGeneralizingSelector.load_profile_for_hardware(
                profiles_root, "extended_anchors.json", hw2050
            )
            self.assertFalse(local.is_cross_gpu_transfer)


class TestOutputPathSafetyAndMetrics(unittest.TestCase):
    def test_gpu_mismatch_overwrite_guard_legacy_and_fingerprint(self) -> None:
        hw2050 = _make_rtx2050()
        hw5060 = _make_rtx5060ti()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "mlp_config.json"
            # Legacy RTX 2050 config format
            cfg.write_text(json.dumps({"gpu": hw2050.gpu_name}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                ensure_output_matches_hardware(cfg, hw5060, allow_overwrite=False)
            # Same GPU succeeds
            ensure_output_matches_hardware(cfg, hw2050, allow_overwrite=False)
            # Explicit override succeeds
            ensure_output_matches_hardware(cfg, hw5060, allow_overwrite=True)

            # New hardware_profile format
            cfg.write_text(json.dumps({"hardware_profile": hw2050.to_dict()}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                ensure_output_matches_hardware(cfg, hw5060, allow_overwrite=False)

    def test_configurable_output_root_cli_and_cross_gpu_path_isolation(self) -> None:
        # Cross-GPU graphs must ONLY target graphs/rtx5060ti/cross_gpu
        self.assertEqual(xgpu.CROSS_GPU_GRAPHS, BASE_DIR / "graphs" / "rtx5060ti" / "cross_gpu")
        self.assertFalse((BASE_DIR / "graphs" / "cross_gpu").exists())

        # Historical defaults preserved
        self.assertEqual(ext_exp.DEFAULT_RESULTS_DIR, BASE_DIR / "results" / "extended_workloads")
        self.assertEqual(ext_exp.DEFAULT_GRAPHS_DIR, BASE_DIR / "graphs" / "extended_workloads")

        # Verify benchmark_mlp/cnn/transformer CLI passes --output-root & --raw-dir cleanly
        for mod_name, workload in (
            ("benchmarks.benchmark_mlp", "mlp"),
            ("benchmarks.benchmark_cnn", "cnn"),
            ("benchmarks.benchmark_transformer", "transformer"),
        ):
            mod = __import__(mod_name, fromlist=["main"])
            with mock.patch("benchmarks.benchmark_runner.run_workload_benchmark") as m_run:
                with mock.patch.object(mod, "run_workload_benchmark", m_run):
                    with mock.patch.object(
                        sys,
                        "argv",
                        [mod_name, "--output-root", "results/rtx5060ti/generalized", "--raw-dir", "results/rtx5060ti/raw"],
                    ):
                        mod.main()
                    m_run.assert_called_once_with(
                        workload,
                        output_root=Path("results/rtx5060ti/generalized"),
                        raw_dir=Path("results/rtx5060ti/raw"),
                        allow_overwrite=False,
                    )

    def test_recalculate_metrics_from_raw_trials_synthetic_and_historical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res_csv = Path(tmp) / "res.csv"
            tri_csv = Path(tmp) / "tri.csv"
            with open(res_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["workload", "batch_size", "expected_replays", "graph_capture_ms", "selected_strategy"])
                w.writeheader()
                # Config 1: correct Graph
                w.writerow({"workload": "mlp", "batch_size": 1, "expected_replays": 100, "graph_capture_ms": 4.0, "selected_strategy": "CUDA Graph"})
                # Config 2: harmful misprediction (chose Graph when Normal faster)
                w.writerow({"workload": "mlp", "batch_size": 1, "expected_replays": 1, "graph_capture_ms": 4.0, "selected_strategy": "CUDA Graph"})
                # Config 3: conservative miss (chose Normal when Graph faster)
                w.writerow({"workload": "mlp", "batch_size": 16, "expected_replays": 100, "graph_capture_ms": 4.0, "selected_strategy": "Normal CUDA"})
            with open(tri_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["batch_size", "expected_replays", "normal_wall_ms", "graph_e2e_wall_ms", "graph_cached_wall_ms"])
                w.writeheader()
                w.writerow({"batch_size": 1, "expected_replays": 100, "normal_wall_ms": 50.0, "graph_e2e_wall_ms": 10.0, "graph_cached_wall_ms": 6.0})
                w.writerow({"batch_size": 1, "expected_replays": 1, "normal_wall_ms": 1.0, "graph_e2e_wall_ms": 5.0, "graph_cached_wall_ms": 1.0})
                w.writerow({"batch_size": 16, "expected_replays": 100, "normal_wall_ms": 20.0, "graph_e2e_wall_ms": 18.0, "graph_cached_wall_ms": 14.0})

            rows, summary = xgpu.recalculate_metrics_from_raw_trials(res_csv, tri_csv)
            self.assertEqual(summary["configs"], 3)
            self.assertEqual(summary["correct"], 1)
            self.assertEqual(summary["harmful_mispredictions"], 1)
            self.assertEqual(summary["conservative_misses"], 1)
            self.assertAlmostEqual(summary["total_regret_ms"], 6.0)
            self.assertAlmostEqual(summary["graph_selection_frequency_pct"], 200.0 / 3.0, places=4)
            self.assertAlmostEqual(rows[0]["latency_reduction_pct"], 80.0, places=4)

        # Read-only check against historical RTX 2050 raw trials (48 configs total)
        for workload, expected_acc, expected_harmful, expected_cons in (
            ("mlp", 100.0, 0, 0),
            ("cnn", 93.75, 0, 1),
            ("transformer", 87.5, 0, 2),
        ):
            _, s = xgpu.recalculate_metrics_from_raw_trials(
                BASE_DIR / "results" / "generalized" / workload / f"{workload}_results.csv",
                BASE_DIR / "results" / "generalized" / workload / f"{workload}_trials.csv",
            )
            self.assertAlmostEqual(s["decision_accuracy_pct"], expected_acc, places=4)
            self.assertEqual(s["harmful_mispredictions"], expected_harmful)
            self.assertEqual(s["conservative_misses"], expected_cons)

    def test_missing_rtx2050_transfer_profile_is_reported_not_fabricated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_path = Path(tmp) / "profiles" / "rtx2050" / "extended_anchors.json"
            with mock.patch.object(xgpu, "RTX2050_ANCHOR_PROFILE", missing_path):
                status = xgpu.check_rtx2050_transfer_profile_status()
            self.assertFalse(status["available"])
            self.assertGreater(len(status["missing_fields"]), 0)
            self.assertEqual(status["path"], str(missing_path))
            self.assertFalse(missing_path.exists())

    def test_authentic_rtx2050_v1_transfer_profile_detected_with_nine_anchors(self) -> None:
        v1_path = BASE_DIR / "profiles" / "rtx2050" / "extended_anchors_v1.json"
        self.assertTrue(v1_path.exists(), f"Expected authentic schema-v1 profile at {v1_path}")

        with mock.patch.object(xgpu, "RTX2050_ANCHOR_PROFILE", v1_path):
            status = xgpu.check_rtx2050_transfer_profile_status()
        self.assertTrue(status["available"])
        self.assertEqual(status["missing_fields"], [])

        hw5060 = _make_rtx5060ti()
        with self.assertRaises(ValueError):
            ProfileBasedGeneralizingSelector.load_profile(
                v1_path, expected_hardware=hw5060, allow_transfer=False
            )

        transferred = ProfileBasedGeneralizingSelector.load_profile(
            v1_path, expected_hardware=hw5060, allow_transfer=True
        )
        self.assertTrue(transferred.is_cross_gpu_transfer)
        self.assertEqual(transferred.source_hardware_profile.gpu_name, "NVIDIA GeForce RTX 2050")
        self.assertEqual(transferred.target_hardware_profile.gpu_name, "NVIDIA GeForce RTX 5060 Ti")
        counts = {fam: len(pts) for fam, pts in transferred._family_anchors.items()}
        self.assertEqual(counts, {"mlp": 3, "cnn": 3, "transformer": 3})
        self.assertEqual(sum(counts.values()), 9)


if __name__ == "__main__":
    unittest.main()
