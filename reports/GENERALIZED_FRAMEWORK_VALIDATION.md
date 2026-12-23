# Generalized Adaptive CUDA Execution Framework — Scientific & Implementation Validation Report

**Audit Scope:** `engine/`, `models/`, `benchmarks/`, `results/generalized/`, and `tests/test_generalized_framework.py`.  
**Hardware Audited:** NVIDIA GeForce RTX 2050 (4 GB VRAM), Python 3.14.7, PyTorch 2.14.1+cu130, CUDA 13.0 (Windows).  
**Preservation Guarantee:** All V1–V4.1 files and experimental results remain untouched.

---

## 1. Architecture Audit
The generalized framework cleanly separates model definitions (`models/`), execution/profiling logic (`engine/`), and multi-workload benchmarking (`benchmarks/`):
- `models/base.py`, `models/mlp.py`, `models/cnn.py`, `models/transformer.py`: Provide `InferenceMLP`, `InferenceCNN`, `InferenceTransformer`, and metadata helpers (`count_parameters`, `infer_model_type`, `infer_sequence_length`).
- `engine/`:
  - `CompatibilityChecker`: Performs a side-stream capture dry run with `graph.reset()` cleanup on failure.
  - `NormalCUDAExecutor`: Runs eager inference and provides synchronized `time.perf_counter()` + `torch.cuda.Event` timing.
  - `CUDAGraphExecutor`: Captures on a persistent side stream, executes 3 post-capture warmup replays, and replays with `static_input.copy_()`.
  - `WorkloadProfiler` & `WorkloadRegistry`: Record workload metadata (`model_name`, `model_type`, `input_dimensions`, `batch_size`, `sequence_length`, `dtype`, `parameter_count`, `expected_replays`) and register `mlp`, `cnn`, `transformer`, or custom workloads.
  - `AdaptiveExecutor`: Ties compatibility checking, calibration, cost-based selection, decision caching, and execution together.
- **Custom Model Support (Verified):** `AdaptiveExecutor` accepts any `nn.Module` + `input_factory(batch_size, device)` (tested with `IncompatibleModel` in `tests/test_generalized_framework.py`).

## 2. Decision Logic Explanation
`AdaptiveExecutor.select_execution()` is a **cost-based adaptive predictor** (`decision_type="cost_based_adaptive_prediction"`), **not** a trained machine-learning model:
1. Warms up `self.model` for `warmup_iterations` (20 default, 50 in benchmarks).
2. Checks CUDA Graph compatibility and validates numerical output (`torch.testing.assert_close(rtol=1e-4, atol=1e-5)`).
3. Measures per-replay latencies (`l_normal`, `l_graph`) over `calibration_trials=7` alternating trials using `inner_reps = max(1, min(expected_replays, 50))`.
4. Computes estimated total costs and selects `CUDA Graph` only if:
   - `est_graph_total < est_normal_total`,
   - relative improvement `>= min_improvement_pct` (`5.0%`), and
   - `time_saved > noise_sigma_factor * expected_replays * sqrt(std_normal^2 + std_graph^2)`.
   Otherwise it selects `Normal CUDA` (`confident_normal` or `uncertain`).
5. **No Data Leakage (Verified):** In `benchmarks/benchmark_runner.py`, `select_execution()` runs *before* the 7 timed benchmark trials and never accesses benchmark trial outputs.

## 3. Cost-Model Equations
- **Normal Total Cost:** $T_{\text{normal}}(N) = N \times L_{\text{normal}}$
- **CUDA Graph Total Cost:** $T_{\text{graph}}(N) = C_{\text{setup}} + N \times L_{\text{graph}}$ (where $C_{\text{setup}}$ is `handle.capture_time_ms` and $L_{\text{graph}}$ includes `static_input.copy_()`).
- **Break-Even:** $N^* = \dfrac{C_{\text{setup}}}{L_{\text{normal}} - L_{\text{graph}}}$ when $L_{\text{normal}} > L_{\text{graph}}$, else `None`.
- **Difference from V4.1:** V4.1 `execute_sequence()` includes symmetric `.clone()` on outputs for both paths, whereas `AdaptiveExecutor.select_execution()` and `benchmark_runner.py` measure in-place `run_n` / `replay_n` without `.clone()`.

## 4. Benchmark Methodology Audit
- **Verified:**
  - `WARMUP_ITERATIONS = 50` before capture, plus `post_capture_warmup_replays = 3` after capture (excluded from `capture_time_ms`).
  - Proper `torch.cuda.synchronize(device)` before/after timed regions and `end_ev.synchronize()` for CUDA events.
  - Both host wall-clock (`time.perf_counter()`) and CUDA-event timings recorded.
  - `TIMED_TRIALS = 7` with alternating order (`normal->graph` on odd trials, `graph->normal` on even trials).
  - Median, mean, sample std (`ddof=1`), and P95 computed from raw trials (`max_trial_diff = 0.000000` verified against `*_trials.csv`).
  - Numerical equivalence validated via `torch.testing.assert_close(..., rtol=1e-4, atol=1e-5)` for every workload and batch size.
  - Results stored in separate directories (`results/generalized/{mlp,cnn,transformer}/`).

## 5. Independent Recalculation of Decision Accuracy (48 Configurations)
Recomputed directly from `*_trials.csv` and `*_results.csv`:

| Workload | Configs | Correct | Accuracy | Conservative Misses | Harmful Mispredictions | Peak Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **MLP** | 16 | 16 | **100.0%** | 0 | **0** | 10.04x (`B=1, N=1000`) |
| **CNN** | 16 | 15 | **93.8%** | 1 (`B=64, N=1000`) | **0** | 11.41x (`B=1, N=100`) |
| **Transformer** | 16 | 14 | **87.5%** | 2 (`B=64, N=1000`; `B=256, N=1000`) | **0** | 12.30x (`B=1, N=100`) |
| **Total** | **48** | **45** | **93.8%** | **3** | **0** | **12.30x** |

## 6. Harmful Misprediction Analysis
- **0 / 48 harmful mispredictions** across MLP, CNN, and Transformer.
- All 3 misses were **conservative** (`selected="Normal CUDA"`, `actual_faster="CUDA Graph"`), occurring where actual speedups were `1.01x–1.02x` (below the `5.0%` minimum improvement threshold):
  - `CNN B=64, N=1000`: `pred=1.01x` (`1.29% < 5.0%`), `act=1.01x`.
  - `Transformer B=64, N=1000`: `pred=1.05x` (`4.37% < 5.0%`), `act=1.01x`.
  - `Transformer B=256, N=1000`: `pred=1.00x` (`0.22% < 5.0%`), `act=1.02x`.

## 7. Bugs & Methodological Weaknesses Found
1. **Bug Fixed — `AdaptiveExecutor.execute()` Default `expected_replays`:** Previously defaulted to `100`, so calling `executor.select_execution(expected_replays=1000)` followed by `executor.execute(x)` silently recalibrated for `100` instead of reusing the `1000` decision. **Fixed** by storing `self._last_expected_replays` in `select_execution()` and defaulting `execute(..., expected_replays=None)` to `self._last_expected_replays`.
2. **Duplicate Graph Capture During Selection:** `select_execution()` runs `CompatibilityChecker.check()` (1 capture) and then `CUDAGraphExecutor.capture()` (1 capture). Safe, but doubles setup work during calibration.
3. **Extrapolation from `inner_reps <= 50`:** `select_execution()` measures up to `50` reps and extrapolates linearly to `N=1000`, which assumes constant per-replay cost at `N=1000`.
4. **Weight Mutation Not Tracked:** `ExecutionProfileKey` assumes `self.model` weights/structure are static for a given `AdaptiveExecutor` instance (call `clear_cache()` if mutated).

## 8. Recommended Corrections
- **Implemented:** Fixed `AdaptiveExecutor.execute()` `expected_replays=None` default (`engine/adaptive_executor.py`).
- **Optional Future:** Merge `CompatibilityChecker.check()` and `CUDAGraphExecutor.capture()` into one try/except capture to reduce calibration time.

## 9. RTX 2050 Results & Limitations
- **Fixed-Shape & CUDA-Resident Assumption:** Graph capture binds to fixed tensor shapes and memory addresses; dynamic shapes trigger a new `ExecutionProfileKey` and new graph capture.
- **Compatibility Restrictions:** Models with host-device sync or data-dependent control flow fail capture and safely fall back to `Normal CUDA`.
- **Hardware & Memory Scope:** Tested on RTX 2050 (4 GB VRAM) up to `batch_size=256`. Large CNN/Transformer batches (`B >= 64`) saturate GPU compute so CUDA Graphs yield `0.80x–1.02x`, confirming that CUDA Graphs do not benefit every batch size.
- **Per-Workload & Per-GPU Calibration:** Decisions are calibrated per `(model, input_shape, dtype, device, expected_replays)` and are not transferable across GPUs without recalibration.

## 10. Checklist for RTX 5060 Ti (16 GB) Validation
- [ ] Verify environment (`nvidia-smi`, `torch.cuda.get_device_name(0)` -> RTX 5060 Ti).
- [ ] Run `python -m pytest tests/test_generalized_framework.py -v`.
- [ ] Run `python benchmarks/benchmark_mlp.py`, `benchmark_cnn.py`, and `benchmark_transformer.py` (keep results separate from RTX 2050).
- [ ] Run `python benchmarks/generate_generalized_graphs.py`.
- [ ] Compare `B=64` and `B=256` crossover points between RTX 2050 (4 GB) and RTX 5060 Ti (16 GB).
