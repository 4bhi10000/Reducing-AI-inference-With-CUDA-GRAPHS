# V5 Stage 1 — Read-Only Architecture Audit & Implementation Plan

**Phase:** V5 — Confidence-Aware, Hardware-Specific Adaptive CUDA Execution  
**Scope:** Read-only architecture audit and planning only. Zero existing Python files modified, zero V5 modules created, zero benchmarks/calibrations executed, zero CUDA initialization performed.

> **Note on external V5 specification:** No V5 specification markdown document exists inside the repository (`docs/` contains only `architecture.md`, `experiment_analysis.md`, `final_v3_v4_v41_comparison.md`, `methodology.md`, and `v4_vs_v41_comparison.md`). Therefore, the V5 mathematical audit below evaluates every contract listed in the Stage 1 brief and explicitly flags design ambiguities to confirm prior to Stage 2 coding.

---

## 1. Existing Architecture Overview

| Directory | Contents | Role in Current Pipeline |
|---|---|---|
| `models/` | `base.py`, `mlp.py`, `cnn.py`, `transformer.py`, `variants.py` | Defines `InferenceMLP`, `InferenceCNN`, `InferenceTransformer`, 10 extended `ArchitectureVariant` entries (`get_extended_variants()`), and metadata helpers (`count_parameters`, `infer_model_type`, `infer_sequence_length`). |
| `engine/` | `workload_registry.py`, `workload_profiler.py`, `hardware_profile.py`, `compatibility_checker.py`, `normal_cuda_executor.py`, `cuda_graph_executor.py`, `adaptive_executor.py`, `generalizing_selector.py` | Workload registration, hardware fingerprinting (`HardwareFingerprint`), CUDA Graph compatibility dry-run, eager/graph execution & synchronized timing, online cost-based `AdaptiveExecutor`, and anchor-based `ProfileBasedGeneralizingSelector`. |
| `benchmarks/` | `benchmark_runner.py`, `benchmark_{mlp,cnn,transformer}.py`, `generate_generalized_graphs.py`, `run_extended_experiments.py`, `run_cross_gpu_validation.py` | Orchestrates 48-config generalized runs, 156-config extended generalization runs (with `--anchor-profile` / `--allow-transfer` / isolated output roots), and cross-GPU raw-trial metric recalculation. |
| `profiles/` | `rtx2050/{extended_anchors.json, extended_anchors.csv, extended_anchors_v1.json}`, `rtx5060ti/extended_anchors.json` | Isolated per-GPU 9-anchor calibration profiles (`mlp`, `cnn`, `transformer` × `B ∈ {1, 16, 64}`). |
| `tests/` | 7 files (`33` pytest tests passing as of last verified run) | Unit tests for V3–V4.1, generalized framework, extended generalization, model equivalence, and cross-GPU safety isolation. |
| `results/` | Root V1–V2, `version_3/`, `version_4/`, `version_4_1/`, `generalized/`, `extended_workloads/`, `rtx5060ti/` (incl. `comparison_b/`) | Historical RTX 2050 results, RTX 5060 Ti Comparison C, and Comparison B transfer results. |
| `reports/` | `GENERALIZED_FRAMEWORK_VALIDATION.md`, `EXTENDED_WORKLOAD_EXPERIMENTS.md`, `RTX5060TI_VALIDATION.md`, `RTX2050_VS_RTX5060TI.md`, `comparison_b/COMPARISON_B_RESULTS.md`, `UNIFIED_ABC_CROSS_GPU_SYNTHESIS.md`, `UNIFIED_ABC_INTEGRITY.md` | Full scientific record across A, B, and C. |

### Observed Implementation Quirks (Existing Code — NOT Modified)

1. **`engine/workload_profiler.py` line 56:** Calls `describe_mlp(model)` unconditionally regardless of workload family (`cnn`, `transformer`, custom).
2. **Double graph capture (`engine/adaptive_executor.py` lines 143–150):** `CompatibilityChecker.check()` captures once on a side stream, and `CUDAGraphExecutor.capture()` immediately captures a second time.
3. **Capture timing convention (`engine/cuda_graph_executor.py` lines 40–67):** `capture_time_ms` includes one initial `graph.replay()` and excludes `post_capture_warmup_replays=3`; `replay_once()` calls `static_output.clone()`, whereas `replay_n()` does not.
4. **Boundary linear fit (`engine/generalizing_selector.py` lines 215–221):** Even at exact anchor batches `B=1` and `B=64`, `predict_from_anchors()` evaluates `np.polyfit(batches, ..., 1)` instead of returning the exact measured anchor.
5. **Unseen-architecture scaling (`engine/generalizing_selector.py` lines 228–236):** Uses `launch_saving = max(0.0, normals[0] - graphs[0])` (`B=1` anchor only) as an additive invariant gap.
6. **Hardware fingerprint scope (`engine/hardware_profile.py` lines 53–67):** Checks `device_type`, `gpu_name`, `compute_capability`, `total_vram_mb`, `pytorch_version`, `cuda_runtime_version`, but **omits** `driver_version` and `python_version`.
7. **Parameter naming:** `load_profile()` uses `allow_transfer` (CLI `--allow-transfer`), not `allow_cross_gpu_transfer`.
8. **Existence-only status check (`benchmarks/run_cross_gpu_validation.py` lines 198–201):** `check_rtx2050_transfer_profile_status()` checks only file existence, not schema validity or residual availability.

---

## 2. Existing Selector Decision Flow

Two distinct paths exist today:

### Path A — Online Per-Workload Calibration (`AdaptiveExecutor.select_execution`)
1. **Registration & Input:** Model registered via `WorkloadRegistry` (or passed directly) + `input_factory(batch_size, device)` → `x`.
2. **Cache Key:** `ExecutionProfileKey(input_shape, dtype, device, expected_replays, min_improvement_pct, noise_sigma_factor, hardware_fingerprint.key())`.
3. **Warmup & Compatibility:** Runs `warmup_iterations`, then `CompatibilityChecker.check()` (side-stream capture dry run).
4. **Capture & Equivalence:** `CUDAGraphExecutor.capture()`, single eager vs graph output check via `torch.testing.assert_close(rtol=1e-4, atol=1e-5)`. Failure falls back safely to `Normal CUDA`.
5. **Online Timing:** `calibration_trials` alternating runs of `inner_reps = max(1, min(expected_replays, 50))` measuring `l_normal`, `std_normal`, `l_graph`, `std_graph`, and `c_setup = handle.capture_time_ms`.
6. **Cost Model & Selection:**
   - `est_normal_total = N * l_normal`
   - `est_graph_total = c_setup + N * l_graph`
   - `noise_margin = noise_sigma_factor * N * sqrt(std_normal^2 + std_graph^2)`
   - Selects `Normal CUDA` if `est_graph_total >= est_normal_total` (`confident_normal`), improvement `< min_improvement_pct` (`5.0%`, `uncertain`), or `time_saved <= noise_margin` (`uncertain`); else `CUDA Graph` (`confident_graph`).
7. **Execution:** `execute()` uses `self._last_expected_replays` if omitted and runs `replay_once()` or `run_once().clone()`.
8. **Logging:** Returns `ExecutionDecision` containing `WorkloadRecord`; benchmark runners serialize CSVs/JSONs.

### Path B — Offline Anchor-Based Generalization (`ProfileBasedGeneralizingSelector.predict_from_anchors`)
1. **Loading:** `load_profile(path, expected_hardware, allow_transfer)` validates `hardware_profile` strictly; raises `ValueError` on mismatch unless `allow_transfer=True`, which sets `is_cross_gpu_transfer=True`.
2. **Feature Extraction:** `extract_workload_features(model, x)` → `WorkloadFeatures(model_family, parameter_count, module_count, batch_size, input_elements, sequence_length)`.
3. **Prediction:** If no family anchors → `Normal CUDA` (`uncertain_no_anchors`). Else `np.interp` inside `(min_b, max_b)` or `np.polyfit(..., 1)` + median `c_setup` at/outside boundaries. For `is_new_architecture=True`, scales compute cost by mean parameter/element ratio with invariant `launch_saving`.
4. **Selection:** Uses point estimates only (**zero uncertainty interval, zero residual modeling, zero transfer-aware confidence cap!**): `Normal CUDA` if `pred_g >= pred_n` or `imp_pct < 5.0%`; else `CUDA Graph`. Labels `confident_graph` on baseline anchors even when `is_cross_gpu_transfer=True` — directly explaining the **6 `confident_graph` harmful misses** observed in Comparison B (`14.3%` error rate)!

---

## 3. Calibration Data Availability & Residual Audit

### Direct Inspection of Existing Profiles

| Attribute | RTX 2050 Raw (`extended_anchors.json` + `.csv`) | RTX 2050 Schema-v1 (`extended_anchors_v1.json`) | RTX 5060 Ti (`extended_anchors.json`) |
|---|---|---|---|
| Schema Version | Custom export (`hardware_fingerprint`, flat list) | `schema_version: 1` (lossless conversion) | `schema_version: 1` |
| Anchor Count | `9` (`mlp`, `cnn`, `transformer` × `B ∈ {1, 16, 64}`) | `9` (grouped by family) | `9` (grouped by family) |
| Measured `l_normal_ms`, `l_graph_ms`, `c_setup_ms` | Yes (median floats only) | Yes (bit-exact copy) | Yes (median floats only) |
| Per-Trial Observations / `std` | **No** | **No** | **No** |
| **Independent Prediction Residuals** | **No** | **No** | **No** |
| Calibration Replay Count | `N = 100` only | `N = 100` only | `N = 100` only |
| Unseen Batch Sizes (`4, 32, 128`) | **No** | **No** | **No** |
| Non-Baseline Architectures | **No** | **No** | **No** |
| Hardware Fingerprint | GPU, CC `[8,6]`, VRAM bytes, driver `581.29`, CUDA `13.0`, PyTorch `2.14.1+cu130`, Python `3.14.7` | Mapped `HardwareFingerprint` + full `source_provenance` | Full `HardwareFingerprint` (`12.0`, `16311` MB, `cuda:0`) |
| Methodology / Provenance | `warmup=50`, `trials=7`, `post_capture=3`, `seed=42`, UTC timestamps | Preserved under `source_provenance` | **Not embedded** in profile JSON (only in `run_extended_experiments.py` / `extended_config.json`) |

### Crucial Scientific Distinction

- **Existing measured calibration data:** Median `(l_normal_ms, l_graph_ms, c_setup_ms)` at 9 baseline anchor points per GPU (`N=100`).
- **Existing predicted values:** Present only inside *evaluation* CSVs (`results/extended_workloads/`, `results/rtx5060ti/extended_workloads/`, `results/rtx5060ti/comparison_b/`), **not** inside calibration profiles.
- **Missing information required for V5 uncertainty estimation:**
  - Independent out-of-sample `(predicted, actual, residual)` calibration tuples **per GPU, per workload family, and per regime** (in-distribution vs unseen batch vs unseen architecture vs transfer).
  - Per-trial dispersion (`std` / IQR) for `l_normal_ms`, `l_graph_ms`, and `c_setup_ms`.
  - Multi-`N` calibration residuals (especially near the crossover `N ∈ [5, 50]` — remember Comparison B hit `53.85%` at `N=10`!).
  - Full methodology/driver/python provenance inside RTX 5060 Ti's profile.
- **Leakage warning:** Do **not** fabricate residuals from the 9 anchors, and do **not** treat the existing 156-config A/B/C evaluation CSVs as both calibration residuals and V5 test ground truth. Either collect a dedicated held-out residual calibration set per GPU in a future approved phase, or enforce a strict disjoint calibration/test split on separately collected data.

---

## 4. RTX 2050 vs RTX 5060 Ti Profile Comparison

| Metric / Field | RTX 2050 (`extended_anchors_v1.json`) | RTX 5060 Ti (`extended_anchors.json`) | Implication for V5 |
|---|---|---|---|
| Architecture / CC | Ampere / `8.6` | Blackwell / `12.0` | Strict mismatch must prevent `HIGH` confidence |
| VRAM | `4096` MB (`4,294,443,008` B) | `16311` MB | Exact match fails cross-GPU |
| PyTorch / CUDA Runtime | `2.14.1+cu130` / `13.0` | `2.14.1+cu130` / `13.0` | Software versions match; hardware drives `5.14×` bias |
| Anchor `l_normal_ms` (MLP B=16) | `0.9887 ms` | `0.1027 ms` (`9.63×` faster) | Extreme launch-overhead asymmetry |
| Anchor `l_graph_ms` (MLP B=16) | `0.0957 ms` | `0.0302 ms` (`3.17×` faster) | Shrinks less than Normal → `~3×` speedup inflation |
| Anchor `c_setup_ms` (CNN B=64) | `10.6179 ms` | `2.5591 ms` (`4.15×` faster) | Capture cost also shifts break-even `N*` |
| Calibration Residuals Present? | No | No | Both profiles trigger `LOW` confidence in V5 until residual data exists |

---

## 5. V5 Requirement-to-Module Mapping (`engine/v5/`)

| Proposed V5 Module | Existing Equivalent | Reuse Strategy | Integration Interfaces | Dependencies & Risks |
|---|---|---|---|---|
| `engine/v5/hardware_matcher.py` | `engine/hardware_profile.py` (`HardwareFingerprint`) | **Reuse `HardwareFingerprint` unmodified**; wrap matching classification (`EXACT_NATIVE`, `SAME_GPU_DIFF_SW`, `CROSS_GPU_TRANSFER`, `UNKNOWN`) in new isolated module | `HardwareFingerprint.from_device()`, `.mismatch_reasons()`, `.key()` | Add optional `driver_version` / `python_version` metadata check without breaking v1 profiles |
| `engine/v5/calibration_manager.py` | `ProfileBasedGeneralizingSelector.load_profile()` / `save_profile()` | **New isolated V5 module** (do not mutate v1 loader); supports schema v2 (`residuals`, `provenance`) and read-only loading of legacy schema v1 (marking residuals missing!) | `hardware_matcher`, `profiles/<slug>/`, `AnchorPoint` | Must never silently fall back across GPUs or fabricate missing residuals |
| `engine/v5/latency_predictor.py` | `ProfileBasedGeneralizingSelector.predict_from_anchors()` | **New isolated V5 module** (reuse `WorkloadFeatures` & `AnchorPoint` types or mirror cleanly) | `calibration_manager`, `models/base.py` metadata helpers | Resolve boundary fit at `B=1, 64` (exact anchor lookup vs linear fit) and document `is_new_architecture` scaling |
| `engine/v5/uncertainty_estimator.py` | *None* | **Brand-new module** | `calibration_manager` residual sets, `latency_predictor` point predictions | Cannot produce valid intervals from current 9-anchor profiles; must flag `insufficient_residuals` cleanly |
| `engine/v5/confidence_estimator.py` | Ad-hoc strings in `generalizing_selector.py` & `adaptive_executor.py` | **Brand-new module** | `hardware_matcher` status, `uncertainty_estimator` validity/sample count, novelty flags (unseen arch / out-of-range batch) | Enforces hard caps: transferred profile, missing residuals, unseen arch, or extrapolation cannot yield `HIGH` |
| `engine/v5/decision_engine.py` | Threshold rules inside `adaptive_executor.py` / `generalizing_selector.py` | **Brand-new module** | `latency_predictor`, `uncertainty_estimator`, `confidence_estimator` | Must enforce: only `HIGH` + conservative interval inequality selects `CUDA Graph`; distinguish `cost_based_normal` vs `uncertainty_fallback` |
| `engine/v5/v5_executor.py` | `engine/adaptive_executor.py` | **New isolated wrapper** reusing `CompatibilityChecker`, `NormalCUDAExecutor`, `CUDAGraphExecutor` unmodified | All `engine/v5/*` modules + existing executors | Preserve `expected_replays`, handle capture **and** replay failures with safe `Normal CUDA` fallback, emit structured explainability log |

---

## 6. Missing Information & Technical Limitations

1. **No V5 spec document in repo** — exact formulas (e.g. conformal quantile vs empirical percentile vs Student-t, exact `n_min`, exact margin) must be pinned down in V5 Stage 2 contracts.
2. **No calibration residuals in existing profiles** — blocks `HIGH` confidence on current profiles without new residual collection.
3. **No continuous telemetry / driver metadata** in RTX 5060 Ti anchor profile.
4. **No `replay_n` fallback isolation** — `CUDAGraphExecutor.replay_once()` / `replay_n()` do not wrap runtime replay exceptions; `v5_executor.py` must catch both capture and replay errors.
5. **Existing `WorkloadProfiler.create_record()` bug** (`describe_mlp(model)`) should be bypassed in V5 explainability records rather than modifying the legacy module.

---

## 7. Mathematical Design Audit (9 Contract Checks)

| # | Contract Requirement | Audit Finding / Ambiguity to Resolve |
|---|---|---|
| 1 | Total cost includes capture/setup overhead | Verified pattern: `T_graph(N) = C_setup + N * L_graph`, `T_normal(N) = N * L_normal`. Clarify whether `C_setup` has its own uncertainty interval (`[L_setup, U_setup]`) or uses a conservative upper quantile. |
| 2 | `expected_replays` preserved end-to-end | Must be validated (`N >= 1`, integer), threaded into predictor, uncertainty interval scaling, decision record, cache key, and `execute()`. Avoid silent default `100` bugs. |
| 3 | Prediction intervals use independent calibration residuals | **Critical:** Confirm residual type (relative/multiplicative vs additive ms) because latencies span `0.03 ms` (`MLP B=1`) to `800+ ms` (`Transformer B=128, N=1000`). Multiplicative/log-space residuals generalize far better across `N` and batch size than constant additive ms! |
| 4 | Insufficient residual samples → `LOW` confidence | Need explicit `n_min` constant (e.g., `n_min >= 20` or `>= 30` independent samples per slice) defined in config/contract; invalid/NaN/negative counts must also yield `LOW`. |
| 5 | Transferred profiles cannot produce `HIGH` | Hard cap inside `confidence_estimator.py`: if `match_status != EXACT_NATIVE` (or `is_cross_gpu_transfer=True`), max allowed confidence is `MEDIUM` (or `LOW` when residuals are absent/out-of-domain). |
| 6 | Unseen arch & out-of-range batch trigger conservative fallback | Must detect strictly: `batch < min(anchor_batches) or batch > max(anchor_batches)` (extrapolation) and `architecture not in calibrated_architectures` (unseen arch — note `mlp_wide` vs `mlp_baseline` share `model_family="mlp"`!). |
| 7 | Only `HIGH` + conservative interval inequality selects `CUDA Graph` | Formalize exact inequality: e.g., `U_graph(N) < L_normal(N)` (or with safety margin `U_graph(N) <= (1 - m) * L_normal(N)`). Clarify whether `N` multiplies per-replay bounds (`N * U_graph_per_replay`) or uses total-cost residuals directly. |
| 8 | Capture/replay failure → safe `Normal CUDA` fallback | Wrap both `capture()` and `replay()` in `try/except`, reset failed graph handle, record `fallback_reason="capture_failure" | "replay_failure"`, and execute eager `Normal CUDA`. |
| 9 | Explainability distinguishes cost-based Normal vs uncertainty fallback | Introduce explicit `decision_code` enum, e.g., `GRAPH_HIGH_CONF_DOMINATES`, `NORMAL_COST_FASTER`, `NORMAL_BELOW_MARGIN`, `NORMAL_FALLBACK_LOW_CONFIDENCE`, `NORMAL_FALLBACK_MEDIUM_CONFIDENCE`, `NORMAL_FALLBACK_INVALID_INTERVAL`, `NORMAL_FALLBACK_TRANSFER_CAP`, `NORMAL_FALLBACK_UNSEEN_ARCH`, `NORMAL_FALLBACK_EXTRAPOLATED`, `NORMAL_FALLBACK_MISSING_PROFILE`, `NORMAL_FALLBACK_CAPTURE_ERROR`, `NORMAL_FALLBACK_REPLAY_ERROR`. |

---

## 8. Proposed V5 Test Matrix (Proposed Only — NOT Executed)

| # | Test Case | Environment | Key Assertion |
|---|---|---|---|
| 1 | Native RTX 2050 profile exact match | CPU (mock `HardwareFingerprint`) | `EXACT_NATIVE`, `is_transfer=False` |
| 2 | Native RTX 5060 Ti profile exact match | CPU | `EXACT_NATIVE`, `is_transfer=False` |
| 3 | Transferred RTX 2050 profile on RTX 5060 Ti | CPU | `CROSS_GPU_TRANSFER`, confidence capped `< HIGH`, selects `Normal CUDA` |
| 4 | Missing calibration profile | CPU (`tmp_path`) | No cross-GPU fallback; `LOW` confidence + `NORMAL_FALLBACK_MISSING_PROFILE` |
| 5 | Hardware mismatch (`allow_transfer=False`) | CPU | Raises explicit error or falls back safely per contract without loading wrong profile |
| 6 | Known workload + known batch + sufficient valid residuals + winning interval | CPU (synthetic) | `HIGH`, `CUDA Graph` selected (`GRAPH_HIGH_CONF_DOMINATES`) |
| 7 | Unseen workload architecture (same family, e.g. `mlp_wide`) | CPU (synthetic) | Flagged unseen arch, confidence `< HIGH`, conservative `Normal CUDA` fallback |
| 8 | Known batch size (`1, 16, 64`) | CPU (synthetic) | Exact anchor hit (no unintended regression distortion) |
| 9 | Unseen interpolated (`4, 32`) & extrapolated (`128`) batch size | CPU (synthetic) | Extrapolated triggers conservative fallback; interpolated checks contract rule |
| 10 | Insufficient residual observations (`n < n_min`, `n = 0`) | CPU (synthetic) | `LOW` confidence, `NORMAL_FALLBACK_LOW_CONFIDENCE` |
| 11 | Invalid prediction intervals (NaN, Inf, `L > U`, negative bound) | CPU (synthetic) | Rejected safely → `LOW` + `NORMAL_FALLBACK_INVALID_INTERVAL` |
| 12 | `HIGH` confidence Graph selection (with `U_graph < L_normal`) | CPU (synthetic) | Selects `CUDA Graph`, logs full bounds & provenance |
| 13 | `MEDIUM` confidence fallback (even when point estimate favors Graph) | CPU (synthetic) | Selects `Normal CUDA` (`NORMAL_FALLBACK_MEDIUM_CONFIDENCE`) |
| 14 | `LOW` confidence fallback (even when point estimate favors Graph) | CPU (synthetic) | Selects `Normal CUDA` (`NORMAL_FALLBACK_LOW_CONFIDENCE`) |
| 15 | Graph capture failure | CPU (mocked executor) + optional GPU | Resets handle, falls back to `Normal CUDA` (`NORMAL_FALLBACK_CAPTURE_ERROR`) |
| 16 | Graph replay failure | CPU (mocked executor) + optional GPU | Catches runtime error, falls back to `Normal CUDA` (`NORMAL_FALLBACK_REPLAY_ERROR`) |
| 17 | Explainability record schema & distinction check | CPU | JSON-serializable, distinguishes `NORMAL_COST_FASTER` vs `NORMAL_FALLBACK_*`, preserves `expected_replays` |

---

## 9. Recommended Implementation Sequence

All modules **1–7 and 9–10** (with mocked executors) can be developed and unit-tested **100% on CPU with synthetic data** before touching any GPU!

1. **Data contracts & V5 schema v2** (`engine/v5/types.py` or dataclasses inside module files) — *CPU-only*
2. **`hardware_matcher.py`** — *CPU-only*
3. **`calibration_manager.py`** (supports v2 + read-only legacy v1 detection) — *CPU-only*
4. **`latency_predictor.py`** — *CPU-only*
5. **`uncertainty_estimator.py`** — *CPU-only*
6. **`confidence_estimator.py`** — *CPU-only*
7. **`decision_engine.py`** — *CPU-only*
8. **`v5_executor.py`** (wraps existing `CompatibilityChecker`, `NormalCUDAExecutor`, `CUDAGraphExecutor`) — *CPU-testable via mocks, GPU integration optional*
9. **Explainability structured logging** (JSONL/CSV writer integrated cleanly into `v5_executor` / decision record) — *CPU-only*
10. **Unit & mocked integration tests** (`tests/test_v5_*.py`) — *CPU-only; GPU timing/residual collection only in a separately approved phase*

---

## 10. Risks & Unresolved Decisions (Confirm Before Stage 2)

1. **Residual form:** Multiplicative/log-space vs additive ms vs conformal quantiles on total cost `T(N)`.
2. **Exact `n_min` threshold** for `HIGH` vs `MEDIUM` vs `LOW` residual sufficiency.
3. **Exact conservative inequality:** `U_graph(N) < L_normal(N)` vs margin-buffered `U_graph(N) <= (1 - m) * L_normal(N)`.
4. **Interpolated unseen batches (`B=4, 32`) vs extrapolated (`B=128`):** Can interpolated batches with sufficient residuals reach `HIGH`, or are all unseen batches capped at `MEDIUM`?
5. **Architecture identity:** Match by `model_signature` / `variant_name` (exact) rather than `model_family` (`mlp`/`cnn`/`transformer`).
6. **Fresh residual collection protocol:** Needs explicit approval in a later stage to avoid leaking existing A/B/C evaluation CSVs into V5 calibration.
7. **Legacy profile compatibility:** Confirm whether V5 should read existing schema-v1 profiles in read-only mode (forcing `LOW` confidence due to missing residuals) while keeping `profiles/rtx2050/` and `profiles/rtx5060ti/` untouched.
