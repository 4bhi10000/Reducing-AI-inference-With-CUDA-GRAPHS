# V5 Stage 4A — Calibration Readiness Audit (READ-ONLY)

**Phase:** V5 — Confidence-Aware, Hardware-Specific Adaptive CUDA Execution  
**Scope:** Read-only audit prior to Stage 4B (fresh RTX 2050 calibration collection).  
**Modifications:** Zero Python files, test files, profiles, reports, or results modified. Zero CUDA initialization, benchmarks, or calibrations executed.

---

## 1. Executive Summary

**Final Readiness Verdict: `READY WITH CONDITIONS`**

The isolated `engine/v5/` implementation matches the core mathematical design (`split_conformal` $k = \lceil (n+1)\times 0.90\rceil$, $k=28$ at $n=30$, no clamping when $k > n$, `N_MIN = 30`, conservative inequality $T_{\text{graph\_upper}} + 0.05\,T_{\text{normal\_lower}} < T_{\text{normal\_lower}}$, strict transfer/extrapolation/family-only caps, replay-safe `is_repeatable` fallback) and passes **`60/60` CPU-only tests**.

However, **Stage 4B calibration collection must NOT begin until the following conditions are satisfied:**
- **No `Critical` defects** block the math or safety logic.
- **`3` `High` findings** must be resolved (no V5 collector script exists yet; `v5_executor.py` marks `output_validated=True` without running eager-vs-graph equivalence check; `calibration_manager.py` lacks `raw_trials_sha256` enforcement and per-observation `config_ids` independence auditing).
- **`5` `Medium` findings** and **`3` `Low` findings** should be tracked or tightened prior to Stage 4B/Stage 5 GPU validation.

---

## 2. V5 Implementation Audit

All 9 files in `engine/v5/` and 9 files in `tests/v5/` were audited against `V5_DESIGN.md`, `V5_DATA_CONTRACTS.md`, `V5_CALIBRATION_PROTOCOL.md`, and `V5_DECISION_RECORD.md`.

### Verification Matrix

| Contract Requirement | Status | Code Reference |
|---|---|---|
| Exact `split_conformal` rank ($k = \lceil(n+1)\times 0.90\rceil$, `k=28` → index `27` at `n=30`) | **Pass** | `engine/v5/uncertainty_estimator.py::compute_split_conformal_rank`, `build_residual_distribution_from_logs` |
| No clamping when `k > n` (returns `None` / `valid=False`) | **Pass** | `engine/v5/uncertainty_estimator.py::build_residual_distribution_from_logs` |
| `N_MIN = 30` enforced separately per component | **Pass** | `engine/v5/confidence_estimator.py::assess_confidence`, `uncertainty_estimator.py::estimate_interval` |
| Transferred profiles never achieve `HIGH` | **Pass** | `engine/v5/hardware_matcher.py::match_hardware`, `confidence_estimator.py::assess_confidence` |
| Extrapolation always yields `LOW` | **Pass** | `engine/v5/latency_predictor.py::predict_latency`, `confidence_estimator.py::assess_confidence` |
| Family-only match never yields `HIGH` | **Pass** | `engine/v5/latency_predictor.py::predict_latency`, `confidence_estimator.py::assess_confidence` |
| Exact anchor lookup (no `polyfit` distortion) | **Pass** | `engine/v5/latency_predictor.py::predict_latency` |
| Strict inequality `<` with `0.05 * T_normal_lower` margin | **Pass** | `engine/v5/decision_engine.py::decide_execution` |
| Planned vs executed strategy separated | **Pass** | `engine/v5/contracts.py::ExecutionOutcome`, `v5_executor.py::execute` |
| Replay failure refuses blind retry if `is_repeatable=False` | **Pass** | `engine/v5/v5_executor.py::execute` (`V5ExecutionError`) |
| Explainability record emitted for every decision | **Pass** | `engine/v5/decision_engine.py::build_explainability_record` |
| Legacy 9-anchor profiles stay `LOW` (`0` residuals) | **Pass** | `engine/v5/calibration_manager.py::parse_legacy_v1_profile` |
| Eager-vs-graph output equivalence validated in executor | **Gap (High)** | `engine/v5/v5_executor.py::execute` sets `output_validated=True` without checking outputs |
| `provenance.raw_trials_sha256` enforced on v2 load | **Gap (High)** | `engine/v5/calibration_manager.py::parse_v2_profile` omits check |
| Residual observation independence (`config_ids`) tracked | **Gap (Medium)** | `engine/v5/contracts.py::ResidualDistribution` |

### Detailed Findings Table

| ID | Severity | File & Function | Finding & Recommended Fix |
|---|---|---|---|
| **F-01** | **High** | *(missing script)* `benchmarks/` | **No V5 calibration collector exists.** Existing `benchmarks/run_extended_experiments.py` uses `WARMUP_ITERATIONS=30`, `calibration_trials=5`, writes legacy `schema_version=1`, and collects no `D_res` residuals. **Fix:** Create an isolated `benchmarks/collect_v5_calibration.py` (do not modify legacy runners) implementing `D_fit`/`D_res`/`D_eval` disjoint execution, `warmup=50`, `trials=7`, `symmetric_no_clone`, 1 Hz telemetry, and SHA-256 manifest. |
| **F-02** | **High** | `engine/v5/v5_executor.py::execute` (lines 220–282) | **Unverified `output_validated=True` on CUDA Graph path.** `GRAPH_OUTPUT_MISMATCH` is defined in `contracts.py::REASON_CODES`, yet `execute()` never validates the captured graph output against a reference eager output before returning `output_validated=True`. **Fix:** Validate `torch.testing.assert_close(ref, got)` once after capture when `validate_output=True`, catching mismatches and falling back safely to `Normal CUDA` with `GRAPH_OUTPUT_MISMATCH`. |
| **F-03** | **High** | `engine/v5/calibration_manager.py::parse_v2_profile` (lines 187–189) | **Missing `raw_trials_sha256` provenance enforcement.** `V5_DATA_CONTRACTS.md §3` requires `raw_trials_sha256` in `provenance`, but `parse_v2_profile()` only checks `("warmup_iterations", "calibration_trials", "post_capture_warmup_replays", "seed", "partition_id", "output_clone_policy")`. **Fix:** Add `"raw_trials_sha256"` (64-char hex) to the required provenance validation list. |
| **F-04** | **Medium** | `engine/v5/contracts.py::ResidualDistribution` & `calibration_manager.py::_parse_residual_distribution` | **No per-observation uniqueness / independence tracking.** Schema stores `residuals_log` without `observation_ids` or `config_ids`, so 30 repeated rows of the same configuration cannot be programmatically distinguished from 30 independent out-of-sample residuals. **Fix:** Add optional/required `observation_ids` in `ResidualDistribution` and validate uniqueness (no duplicates). |
| **F-05** | **Medium** | `engine/v5/calibration_manager.py::_parse_residual_distribution` | **`residual_batch_sizes ⊆ validated_batch_range` not checked.** A malformed v2 profile could declare `validated_batch_range=[4, 32]` while pooling residuals from `B=128`. **Fix:** Validate `all(vrange[0] <= b <= vrange[1] for b in residual_batch_sizes)` when `validated_batch_range` is set. |
| **F-06** | **Medium** | `engine/v5/uncertainty_estimator.py::estimate_interval` | **Direct-call check gap.** `calibration_manager.py` enforces `quantile_method == "split_conformal"` and `quantile_level == 0.90` on JSON load, but calling `estimate_interval()` directly with a manually constructed `ResidualDistribution` skips re-validating those fields. **Fix:** Re-check both fields inside `estimate_interval()`. |
| **F-07** | **Medium** | `engine/v5/latency_predictor.py::_select_interpolation_group` | **String-key coupling for pooling identity.** Relies on `gkey.startswith(f"{fam}:{sig}:{var}:")` rather than structured identity fields on `ResidualDistribution`. **Fix:** Add explicit `workload_family`, `model_signature`, and `architecture_variant` validation on pooled groups. |
| **F-08** | **Medium** | `engine/v5/v5_executor.py::execute` (lines 189, 239) | **Single-call clone asymmetry (inherited from existing executors).** `NormalCUDAExecutor.run_once()` returns `model(inputs)` without `.clone()`, whereas `CUDAGraphExecutor.replay_once()` returns `static_output.clone()`. Acceptable for single-call safety (to prevent static buffer aliasing), **but** future V5 batched timing collection (`D_fit`/`D_res`/`D_eval`) must call `run_n()` / `replay_n()` with `symmetric_no_clone`. |
| **F-09** | **Low** | `engine/v5/contracts.py::WorkloadDescriptor` | **No non-empty validation on `dtype`.** Empty string `""` passes `__post_init__`. **Fix:** Require non-empty `dtype`. |
| **F-10** | **Low** | `engine/v5/calibration_manager.py::_reject_historical_eval_payload` | **Path guard omits legacy dirs.** Checks `/comparison_b/`, `/extended_workloads/`, `/results/generalized/`, but omits `/version_3/`, `/version_4/`, `/version_4_1/`. **Fix:** Add those path fragments to the deny list. |
| **F-11** | **Low** | `engine/v5/calibration_manager.py::parse_legacy_v1_profile` | **Synthetic placeholder metadata for RTX 5060 Ti v1 profile.** Because `profiles/rtx5060ti/extended_anchors.json` omits `model_signature`/`input_shape`, the read-only adapter generates `f"{fam}_legacy_unknown_sig"` and `(batch, per_sample)`. Safe because legacy v1 always stays `LOW`, but document clearly. |

---

## 3. Benchmark Measurement Methodology Audit

Inspected: `benchmarks/benchmark_runner.py`, `benchmarks/run_extended_experiments.py`, `engine/normal_cuda_executor.py`, `engine/cuda_graph_executor.py`, `engine/compatibility_checker.py`, `models/{mlp,cnn,transformer,variants,base}.py`.

| Timing Aspect | Current Existing Code Behavior | Matches V5 Protocol (`V5_CALIBRATION_PROTOCOL.md`)? |
|---|---|---|
| Normal CUDA timing | `torch.cuda.synchronize()` → `start_ev.record()` + `perf_counter()` → `N × model(x)` (`inference_mode`) → `end_ev.record()` → `end_ev.synchronize()` | **Yes** |
| CUDA Graph replay timing | Same synchronized boundary wrapping `N × (static_input.copy_(x); graph.replay())` | **Yes** |
| Graph capture/setup cost | Measured separately in `CUDAGraphExecutor.capture()`: `synchronize()` → `perf_counter()` → `empty_like` + `copy_` + side-stream `torch.cuda.graph` capture + `wait_stream` + **1 initial `graph.replay()`** + `synchronize()` | **Yes** (matches documented protocol) |
| Post-capture warmup | `post_capture_warmup_replays = 3`, **excluded** from `capture_time_ms` and timed replay loops | **Yes** |
| Pre-measurement warmup | `benchmark_runner.py`: **`50`** · `run_extended_experiments.py`: **`30`** | **Mismatch** — V5 collector must use **`50`** |
| Trial count | `benchmark_runner.py`: **`7` cal / `7` eval** · `run_extended_experiments.py`: **`5` cal / `7` eval** | **Mismatch** — V5 collector must use **`7`** |
| Timing source | Records both `time.perf_counter()` wall-clock ms and `torch.cuda.Event` ms (wall-clock is primary) | **Yes** |
| Output cloning (batched) | `run_n()` and `replay_n()` both omit `.clone()` | **Yes (`symmetric_no_clone`)** |
| Model init & input alloc | Outside timed loops for both Normal and Graph (`static_input` alloc/copy inside `capture_time_ms`, representing real setup cost) | **Yes** |
| Telemetry | `run_extended_experiments.py` does **not** record 1 Hz `nvidia-smi` telemetry | **Gap** — V5 collector must add 1 Hz telemetry |

---

## 4. Calibration Data Leakage & Independence Audit

- **Disjointness:** `parse_v2_profile()` enforces `D_res.partition_id != D_fit.partition_id` and `!= D_eval.partition_id`, and `D_eval != D_fit`.
- **No A/B/C reuse:** `_reject_historical_eval_payload()` blocks evaluation-key JSONs (`decision_correct`, `miss_type`, `actual_faster_strategy`, etc.) and A/B/C evaluation paths.
- **Definition of an independent residual observation:**
  - **Valid:** `1` configuration `(architecture_variant, batch_size, expected_replays)` in `D_res` measured as a single median across `7` alternating trials, compared against the frozen `D_fit` point prediction → yields **`1`** independent residual observation per component (`normal_per_replay`, `graph_per_replay`, `graph_capture_setup`).
  - **INVALID:** Counting `7` repeated trials of the **same** configuration as `7` independent observations (would artificially inflate `n` by `7×` and underestimate cross-config prediction error!).
- **Three-component independence:** `D_fit`, `D_res`, and `D_eval` must independently record and validate all three components (`normal_per_replay`, `graph_per_replay`, `graph_capture_setup`); achieving `n >= 30` on only one component still leaves `confidence = LOW`.

---

## 5. RTX 2050 Readiness Assessment (Immediate Priority — 4 GB VRAM)

| Dimension | Status / Evidence | Risk & Mitigation |
|---|---|---|
| VRAM (`4 GB` / `4,096 MiB`) | Historical `156`-config extended suite (up to `B=128` across all 10 variants) completed with **`0` OOMs**. Baseline models are tiny: `mlp_baseline` (`793,098` params, ~`3.2 MB` fp32 weights), `cnn_baseline` (`102,154` params, ~`0.4 MB`), `transformer_baseline` (`402,698` params, ~`1.6 MB`). | **Low–Medium** (WDDM desktop reserves ~`500–1,000 MiB`). Keep `max B = 64` for `D_fit`, `max B = 48` for `D_res` interpolation, `max B = 128` for `D_eval`, and call `torch.cuda.empty_cache()` between variants. |
| Python / PyTorch env | Previous RTX 2050 export recorded **Python `3.14.7`, PyTorch `2.14.1+cu130`, CUDA `13.0`, driver `581.29`**. | Verify live on the laptop before Stage 4B (do not assume unchanged). |
| Thermal / power throttling | Laptop GPU throttles under sustained load if cooling is constrained. | Use `5 s` cooldown between families, alternating `normal <-> graph` order, and 1 Hz `nvidia-smi` logging (`temp_c`, `power_w`, `clocks.sm`, `util_gpu_pct`). |
| Background GPU interference | Windows laptop apps (browsers, IDE, Discord) consume VRAM and cause launch jitter. | Close GPU-heavy apps; verify idle util `< 5%` before starting. |
| Metadata completeness | Capture full `V5HardwareFingerprint` + `driver_version` + `python_version` + `cudnn_version` + OS build + `raw_trials_sha256`. | Enforced once **F-03** is implemented. |

---

## 6. RTX 5060 Ti Readiness Assessment (Lab PC — 16 GB VRAM)

| Dimension | Status / Evidence | Risk & Mitigation |
|---|---|---|
| VRAM (`16,311 MiB`) | Historical 156-config runs peaked at **`1,857 MiB` total GPU VRAM** (`~1,058 MiB` idle baseline + `~800 MiB` peak workload). | **Very Low** OOM risk. |
| Python / PyTorch env | Separate venv: `C:\Users\admin\Desktop\CUDA-GPU-Environment\.venv\Scripts\python.exe`, **Python `3.12.10`, PyTorch `2.14.1+cu130`, CUDA `13.0`, cuDNN `92400`, driver `610.88`**. | Completely isolated from RTX 2050 profile; never share/transfer for `HIGH`. |
| Metadata completeness | Same collector script produces separate `profiles/rtx5060ti/v5_calibration_v2.json`. | Must be collected in a separate lab session (never reuse RTX 2050 residuals). |

---

## 7. Proposed RTX 2050 Calibration Collection Matrix (`D_fit` / `D_res` / `D_eval`)

All 3 baseline architectures (`mlp_baseline`, `cnn_baseline`, `transformer_baseline`), `WARMUP_ITERATIONS = 50`, `post_capture_warmup_replays = 3`, `TRIALS = 7`, `output_clone_policy = "symmetric_no_clone"`, `seed = 42`.

| Partition | Scope (per baseline architecture) | Batch Sizes (`B`) | Replay Counts (`N`) | Configs / Arch | Total Configs (3 Archs) | Independent Obs / Group |
|---|---|---|---:|---:|---:|---:|
| **`D_fit`** | Anchor fitting | `{1, 16, 64}` | `{100}` | `3` | **`9`** | Point anchors only (`0` residuals) |
| **`D_res` (exact)** | Out-of-sample exact-batch residuals *(separate randomized rounds disjoint from `D_fit`)* | `{1, 16, 64}` | `{1, 5, 10, 15, 20, 30, 50, 100, 300, 1000}` | `30` | **`90`** | **`30` per arch & component** (meets `N_MIN=30`) |
| **`D_res` (interp)** | Out-of-sample local interpolation residuals (`[1, 64]`, disjoint from `D_fit` & `D_eval`) | `{2, 6, 8, 12, 24, 48}` | `{1, 10, 20, 100, 1000}` | `30` | **`90`** | **`30` per arch & component** (meets `N_MIN=30`) |
| **`D_eval`** | Final held-out V5 evaluation (strictly disjoint) | `{4, 32, 128}` (+ `{1, 16, 64}` fresh test round if desired) | `{1, 10, 100, 1000}` | `12` (or `24`) | **`36`** (or `72`) | Evaluation only (`0` calibration use) |
| **Total (minimal full)** | — | — | — | **`75`** | **`225`** (`1,575` raw trials) | Meets `N_MIN=30` for all 6 groups! |

*Why this works:* Every residual group (`3 archs × {exact, interp_1_64} = 6 groups`) receives **exactly `30` distinct `(B, N)` independent out-of-sample observations** per component (`normal_per_replay`, `graph_per_replay`, `graph_capture_setup`), with **zero** overlap across `D_fit`, `D_res`, and `D_eval`.  
*(Note: To keep `D_res (exact)` genuinely independent from `D_fit`, execute `D_res` in a separate pass after cooling and freezing `D_fit` — and clearly note that `10` distinct `N` values × `3` anchor batches = `30` distinct `(B, N)` configurations; if strict batch-level independence across only `N=100` were desired, separate independent model-init/session rounds would be needed.)*

---

## 8. Estimated Execution Time & VRAM *(ESTIMATES ONLY — NOT MEASURED)*

*Assumptions:* Grounded strictly in the observed RTX 5060 Ti Comparison B run (`156` configs × `7` trials = `3m 50s` ≈ `1.47 s/config` including warmup/capture/eval), scaling RTX 2050 conservatively by `2.5–4.5×` per config (accounting for slower compute + `warmup=50` vs `30` + `5 s` cooldowns), with `N ∈ {1, 5, 10, 15, 20, 30, 50, 100, 300, 1000}` having slightly lower average `N` than `{1, 10, 100, 1000}`.

| Partition | Configs | RTX 2050 Est. Runtime | RTX 5060 Ti Est. Runtime | Est. Peak Total GPU VRAM |
|---|---:|---:|---:|---:|
| `D_fit` | `9` | `~30–60 s` | `~15–25 s` | `~1.0–1.5 GiB` |
| `D_res` (exact + interp) | `180` | `~8–16 min` | `~3–5 min` | `~1.0–1.8 GiB` |
| `D_eval` (core held-out) | `36` | `~2–4 min` | `~45–90 s` | `~1.0–2.0 GiB` |
| **Total** | **`225`** | **`~11–21 min` (est.)** | **`~4–7 min` (est.)** | **Well within `4 GB` / `16 GB`** |

*Disclaimer:* Actual runtimes depend on laptop thermal state, power mode (plugged in vs battery), and background processes.

---

## 9. Operational Reproducibility & Interrupted-Run Checklist

### Required Per-Run Metadata Checklist
- [ ] `gpu_name`, `compute_capability`, `total_vram_bytes`, `total_vram_mb`, `device_index`, `device_type`
- [ ] `driver_version` (KMD), CUDA driver (UMD), `cuda_runtime_version`, `cudnn_version`
- [ ] `pytorch_version`, `python_version`, OS version & driver model (`WDDM`/`TCC`/Linux)
- [ ] 1 Hz `nvidia-smi` telemetry: `temp_c`, `util_gpu_pct`, `mem_used_mib`, `power_w`, `clocks.sm`, `clocks.mem`
- [ ] UTC start/end timestamps & `idle_util_pct < 5%` preflight check
- [ ] Per-config: `workload_family`, `model_signature`, `architecture_variant`, `input_shape`, `batch_size`, `expected_replays`, `dtype`, `parameter_count`
- [ ] Protocol fields: `warmup_iterations=50`, `post_capture_warmup_replays=3`, `calibration_trials=7`, `output_clone_policy="symmetric_no_clone"`, `seed=42`, measurement method (`wall_clock` + `cuda_event`)
- [ ] Source-file SHA-256 hashes (or git commit if available)
- [ ] Explicit `partition_id` (`D_fit`, `D_res`, `D_eval`) + disjointness assertion
- [ ] SHA-256 hashes of all raw trial CSVs, residuals CSV, and frozen `v5_calibration_v2.json`

### Preventing Partial/Interrupted Runs from Looking Complete
1. Write outputs to a temporary `.in_progress` marker file (e.g., `status.json` with `"state": "IN_PROGRESS"` and `"completed_configs": k, "expected_configs": 225`).
2. Append raw trials incrementally with `flush()` so crashes preserve diagnostics without corrupting prior archives.
3. Promote `v5_calibration_v2.json` **only via atomic write + rename** after: (a) all expected configs finished or are explicitly recorded in `skipped_configs.csv`, (b) `D_fit ∩ D_res ∩ D_eval = ∅` verified, (c) `sha256_manifest.txt` written, and (d) `"state": "COMPLETE"` committed.
4. `CalibrationManager` refuses to load any directory containing `.in_progress` or missing `sha256_manifest.txt` (add check in collector/loader during Stage 4B).

---

## 10. Identified Blockers & Recommended Fixes (Before Stage 4B)

1. **[High — Blocker F-01]** Implement isolated `benchmarks/collect_v5_calibration.py` following `V5_CALIBRATION_PROTOCOL.md` (no edits to existing runners).
2. **[High — Blocker F-02]** Add optional eager-vs-graph `assert_close` validation in `engine/v5/v5_executor.py::execute()` so `output_validated=True` is truthful and `GRAPH_OUTPUT_MISMATCH` triggers safely.
3. **[High — Blocker F-03]** Enforce `provenance.raw_trials_sha256` (64-char hex) in `engine/v5/calibration_manager.py::parse_v2_profile()`.
4. **[Medium — Recommended F-04 to F-08]** Add `observation_ids` uniqueness check, `residual_batch_sizes ⊆ validated_batch_range` check, `estimate_interval()` quantile re-check, structured group-identity fields, and document `run_n`/`replay_n` usage for batched timing.
5. **[Low — Optional F-09 to F-11]** Non-empty `dtype` validation, legacy dir deny-list expansion (`version_3`/`version_4`/`version_4_1`), and doc note for RTX 5060 Ti v1 placeholder signature.

---

## 11. Files Inspected (Read-Only)

- `engine/v5/`: `__init__.py`, `contracts.py`, `hardware_matcher.py`, `calibration_manager.py`, `latency_predictor.py`, `uncertainty_estimator.py`, `confidence_estimator.py`, `decision_engine.py`, `v5_executor.py`
- `engine/`: `hardware_profile.py`, `compatibility_checker.py`, `normal_cuda_executor.py`, `cuda_graph_executor.py`, `adaptive_executor.py`, `generalizing_selector.py`, `workload_profiler.py`, `workload_registry.py`
- `models/`: `base.py`, `mlp.py`, `cnn.py`, `transformer.py`, `variants.py`
- `benchmarks/`: `benchmark_runner.py`, `run_extended_experiments.py`, `run_cross_gpu_validation.py`
- `profiles/`: `rtx2050/extended_anchors_v1.json`, `rtx5060ti/extended_anchors.json`
- `reports/`: `V5_DESIGN.md`, `V5_DATA_CONTRACTS.md`, `V5_CALIBRATION_PROTOCOL.md`, `V5_DECISION_RECORD.md`, `V5_STAGE3_IMPLEMENTATION.md`, `RTX5060TI_VALIDATION.md`, `EXTENDED_WORKLOAD_EXPERIMENTS.md`
- `tests/v5/`: all `9` files inspected during Stage 3 creation & verification.

---

## 12. Final Integrity Confirmation

- **Only new file created:** `reports/V5_STAGE4A_READINESS_AUDIT.md`
- **Python / test / profile / result / graph / historical files modified:** **No.**
- **CUDA initialized / benchmarks / calibration executed:** **No.**
- **Ready for Stage 4B?** **READY WITH CONDITIONS** (resolve F-01, F-02, F-03 first upon explicit approval).
