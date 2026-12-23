# V5 RTX 2050 — Post-Calibration Profile Compatibility and Migration Audit

**Audit Date:** 2026-12-20  
**Mode:** Read-Only Compatibility & Migration Audit (no calibration, GPU benchmarks, evaluation, or data modifications performed)  
**Final Verdict:** **`COMPATIBLE WITH CONDITIONS`**  

---

## 1. Profile Schema Comparison (`results/v5/rtx2050/v5_calibration_v2.json` vs `profiles/rtx5060ti/v5_calibration_v2.json`)

| Schema Layer | RTX 2050 (`results/v5/rtx2050/v5_calibration_v2.json`) | RTX 5060 Ti (`profiles/rtx5060ti/v5_calibration_v2.json`) | Compatibility |
|---|---|---|---|
| **Top-level keys (9)** | `anchors`, `created_utc`, `hardware_profile`, `legacy_source_note`, `n_min_required`, `profile_id`, `provenance`, `residual_distributions`, `schema_version` | Identical 9 keys (`diff = ∅`) | **Exact Match** |
| **`schema_version`** | `2` | `2` | **Exact Match** |
| **`anchors` (9)** | 9 anchors (`mlp_baseline`, `cnn_baseline`, `transformer_baseline` × `B ∈ {1, 16, 64}`), 13 keys each | Identical 9 anchors × 13 keys | **Exact Match** |
| **`residual_distributions` (12 × 3 = 36)** | 12 group keys × 3 components (`normal_per_replay`, `graph_per_replay`, `graph_capture_setup`), 16 keys each | Identical 12 group keys × 3 components × 16 keys | **Exact Match** |
| **`hardware_profile`** | `gpu_name`, `compute_capability`, `total_vram_mb`, `pytorch_version`, `cuda_runtime_version`, `device_index`, `device_type`, `driver_version`, `python_version` | Same 9 keys + optional `slug`, `key` | **Compatible** (`V5HardwareFingerprint.from_dict()` derives `key` automatically) |
| **`provenance`** | `mode: "exact_per_batch"`, `warmup_iterations: 50`, `calibration_trials: 7`, `post_capture_warmup_replays: 3`, `exact_rounds: 3`, `seed: 42`, `partition_id: "rtx2050_dfit_v5"`, `d_eval_partition_id: "rtx2050_deval_v5"`, `output_clone_policy: "symmetric_no_clone"`, `raw_trials_sha256` (64 hex chars), `elapsed_seconds` | Same core provenance + Stage 4C-2 freeze metadata (`frozen: true`, `source_dataset_dir`, `source_manifest_sha256`, `source_profile_path`, `source_profile_sha256`, `d_fit_config_count`, `d_res_config_count`, `d_eval_excluded_config_count`, `pooling_modes`, `matrix_mode`) | **Compatible** (additive freeze metadata only) |

---

## 2. Calibration Data Integrity

- **`results/v5/rtx2050/raw/v5_raw_trials.csv`:** `2,835` trial rows (`405` configurations × `7` trials), SHA-256 `ae9e219de22f0226910b6a62618295de1698a5733b32fea4b3575c52d80fbbfa`.
- **`provenance.raw_trials_sha256`:** Matches `raw/v5_raw_trials.csv` SHA-256 exactly (`True`, 64 hex characters).
- **`results/v5/rtx2050/sha256_manifest.txt`:** All `9 / 9` files verified (`0` mismatches, `0` missing).
- **Raw CSV Schema Note:** `results/v5/rtx2050/raw/v5_raw_trials.csv` uses the pre-sync 15-column layout (`observation_id, partition_id, group, round_idx, workload_family, architecture_variant, batch_size, expected_replays, trial, execution_order, normal_wall_ms, graph_wall_ms, normal_cuda_event_ms, graph_cuda_event_ms, c_setup_ms`), whereas the updated `benchmarks/collect_v5_calibration.py` writes a 19-column layout (`partition, group_key, pooling_mode, ...`). Because `parse_v2_profile()` parses `v5_calibration_v2.json` directly (and does not parse raw CSV columns), this does **not** break profile loading, and the 15-column CSV contains all measurements needed for independent `D_fit` / `D_res` recomputation during freeze.

---

## 3. Residual Sufficiency

Verified across all **`36 / 36`** residual distributions (`12` groups × `3` components) in `results/v5/rtx2050/v5_calibration_v2.json`:
- `n_observations == 30` (`>= N_MIN = 30`, `is_sufficient == True`)
- `quantile_method == "split_conformal"`
- `quantile_level == 0.9`
- `conformal_rank_k == 28`
- `marginal_coverage_only == True`, `empirically_bounded_only == True`
- `30` unique `observation_id`s per group, strictly belonging to `D_res` (`0` `D_fit` or `D_eval` leakage)
- `validated_batch_range`: `[1, 1]` (`exact_b1`), `[16, 16]` (`exact_b16`), `[64, 64]` (`exact_b64`), `[1, 64]` (`interp_1_64`).

---

## 4. Hardware Fingerprint Validation

Tested `CalibrationManager().load_profile("results/v5/rtx2050/v5_calibration_v2.json", target_hardware=...)` against `results/v5/rtx2050/environment_fingerprint.json`:
- `error_code`: `None`
- `schema_version`: `2`
- `has_v5_residuals`: `True`
- `match_result.status`: **`EXACT_NATIVE`**
- `match_result.high_confidence_eligible`: `True`

---

## 5. Output Validation Evidence Status (F-02)

- `results/v5/rtx2050/validation/` contains only `v5_skipped_configs.csv` (`0` failure rows); it **does not contain** `eager_vs_graph_validation.json` (which the post-sync collector writes during `D_fit`).
- **Reconstructability:** **Not reconstructable** from existing RTX 2050 calibration artifacts (`v5_raw_trials.csv`, `v5_observations.csv`, `v5_calibration.log`, and `v5_calibration_v2.json` do not store `max_abs_diff`, `max_rel_diff`, `rtol`, or `atol`). Per project rules, this evidence must **not** be fabricated.
- **Operational Impact:** **Non-blocking for Stage 4C-3 evaluation.** In `engine/v5/v5_executor.py`, `V5AdaptiveExecutor.validate_graph_output()` generates controlled one-time `OutputValidationEvidence` (`rtol=1e-4, atol=1e-5`) per `(variant, batch)` configuration during evaluation (matching RTX 5060 Ti Stage 4C-3, which produced `results/v5/rtx5060ti/evaluation/validation_evidence.json` for `9/9` pairs).

---

## 6. Parser & Runtime Decision Pipeline Compatibility

Verified on CPU (`parse_v2_profile()`, `CalibrationManager.load_profile()`, `predict_latency()`, `estimate_interval()`, `assess_confidence()`, `decide_execution()`):
- `parse_v2_profile()` succeeded (`rtx2050_v5_exact_per_batch_20261220T163528Z`, `schema_version = 2`).
- Probed `mlp_baseline`, `cnn_baseline`, and `transformer_baseline` across `B ∈ {1, 4, 16, 32, 64, 128}` (`N = 100`):
  - `B ∈ {1, 16, 64}` → `match_level = "exact"` (`exact_b1/b16/b64`), `confidence = HIGH`
  - `B ∈ {4, 32}` → `match_level = "interpolated_batch"` (`interp_1_64`), `confidence = HIGH`
  - `B = 128` → `match_level = "extrapolated_batch"`, `confidence = LOW`, `selected_strategy = "Normal CUDA"`, `reason_code = "BATCH_EXTRAPOLATED"`.

---

## 7. Profile Freeze & Output Layout Status

- **Profile Generation & Freeze:** Collector profile generation already occurred (`results/v5/rtx2050/v5_calibration_v2.json`), **but** no frozen profile exists yet at `profiles/rtx2050/v5_calibration_v2.json` or `profiles/rtx2050/v5_calibration_v2.sha256.txt` (`provenance.frozen` is not set).
- **Output Layout vs Updated Collector Contract:**
  - Existing RTX 2050 layout: `residuals/v5_observations.csv`, `telemetry/v5_telemetry_1hz.csv`, root `sha256_manifest.txt`, `validation/v5_skipped_configs.csv`.
  - Updated RTX 5060 Ti collector layout: `residuals/v5_d_res_residuals.csv`, `telemetry/gpu_telemetry_1hz.csv`, `manifests/sha256_manifest.txt`, `validation/eager_vs_graph_validation.json`, plus `profiles/<gpu>/v5_calibration_v2.json`.

---

## 8. Non-Destructive Freeze / Migration Plan (Proposed Only — Not Executed)

No calibration rerun is needed. Before running `D_eval` evaluation on RTX 2050, execute this non-destructive Stage 4C-2 freeze step:

1. **Preserve `results/v5/rtx2050/` untouched:** Do not modify `raw/v5_raw_trials.csv`, `residuals/v5_observations.csv`, `v5_calibration_v2.json`, or `sha256_manifest.txt`.
2. **Create Frozen Profile (`profiles/rtx2050/v5_calibration_v2.json` + `.sha256.txt`) on CPU:**
   - Read `results/v5/rtx2050/v5_calibration_v2.json` and `results/v5/rtx2050/raw/v5_raw_trials.csv` (excluding `D_eval` rows).
   - Independently recompute and assert `D_fit` anchor medians and `D_res` `q_abs_log` / `expansion_factor` match within `1e-12`.
   - Enrich `hardware_profile` with `slug: "rtx2050"` and `key`, and `provenance` with `frozen: true`, `source_dataset_dir: "results/v5/rtx2050"`, `source_profile_path`, `source_profile_sha256`, `source_manifest_sha256`, `d_fit_config_count: 9`, `d_res_config_count: 360`, `d_eval_excluded_config_count: 36`, `d_eval_excluded_trial_count: 252`, `d_eval_batches_excluded: [4, 32, 128]`, and `pooling_modes`.
   - Write `profiles/rtx2050/v5_calibration_v2.json` and `profiles/rtx2050/v5_calibration_v2.sha256.txt`, then validate via `parse_v2_profile()` and `CalibrationManager().load_profile()`.
3. **Generate Output Validation Evidence During Stage 4C-3 `D_eval` Evaluation:**
   - Have the RTX 2050 `D_eval` runner invoke `V5AdaptiveExecutor.validate_graph_output()` once per `(variant_name, batch_size)` pair (`9` pairs) before timing, saving authentic `results/v5/rtx2050/evaluation/validation_evidence.json` alongside `v5_deval_results.csv`, `v5_deval_raw_trials.csv`, and `results/v5/rtx2050/evaluation/sha256_manifest.txt`.

---

## 9. Exact Commands for Future Stages (Explicit RTX 2050 Paths)

> **Warning:** Never run `benchmarks/collect_v5_calibration.py` without explicit `--output-dir` and `--profile-out` flags, as its defaults point to `rtx5060ti`.

- **Pre-evaluation CPU-only test check:**
  ```powershell
  $env:CUDA_VISIBLE_DEVICES=""; python -m pytest tests/v5 -v
  ```
- **Stage 4C-2 (CPU-only freeze — upon approval):**
  ```powershell
  $env:CUDA_VISIBLE_DEVICES=""; python <approved_rtx2050_freeze_script>.py --source-dir results/v5/rtx2050 --profile-out profiles/rtx2050/v5_calibration_v2.json --sha-out profiles/rtx2050/v5_calibration_v2.sha256.txt
  ```
- **Stage 4C-3 (Held-out `D_eval` evaluation — upon approval):**
  ```powershell
  python <approved_rtx2050_deval_script>.py --profile profiles/rtx2050/v5_calibration_v2.json --output-dir results/v5/rtx2050/evaluation
  ```
- *(Only if a full post-sync collector rerun were ever explicitly requested):*
  ```powershell
  python benchmarks/collect_v5_calibration.py --output-dir results/v5/rtx2050 --profile-out profiles/rtx2050/v5_calibration_v2.json --mode exact_per_batch
  ```

---

## 10. Final Verdict

**`COMPATIBLE WITH CONDITIONS`**

The existing RTX 2050 calibration (`results/v5/rtx2050/v5_calibration_v2.json`) is **fully compatible** with `parse_v2_profile()`, `CalibrationManager.load_profile()`, and the entire `engine/v5` decision pipeline without rerunning calibration, provided:
1. A non-destructive CPU-only freeze step generates `profiles/rtx2050/v5_calibration_v2.json` (+ `.sha256.txt`) from the existing `results/v5/rtx2050/` dataset, and
2. Controlled `validate_graph_output()` evidence is recorded in `results/v5/rtx2050/evaluation/validation_evidence.json` during Stage 4C-3 `D_eval` execution.
