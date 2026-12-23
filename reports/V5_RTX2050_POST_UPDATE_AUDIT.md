# V5 RTX 2050 — Post-Update Workspace and Calibration Integrity Audit

**Audit Date:** 2026-12-20  
**Mode:** Audit Only (no GPU calibration, benchmarks, or evaluation executed)  
**Final Verdict:** **`READY WITH CONDITIONS`**  

---

## 1. Current Environment Fingerprint

Verified live on the RTX 2050 laptop:

| Field | Value |
|---|---|
| Active Project Directory | `E:\AISD theory\Reducing AI inference With CUDA-GRAPHS` |
| Git Commit (`HEAD`) | `f4717268db5169a8be4983fe6cde46a876ad89e9` |
| Operating System | `Windows-11-10.0.26300-SP0` |
| GPU Name | `NVIDIA GeForce RTX 2050` |
| Compute Capability | `8.6` |
| Total VRAM | `4096 MiB` (`4095.5 MiB` via `torch.cuda.mem_get_info`) |
| Available Free VRAM | `2922 MiB` (`nvidia-smi`) / `3301.4 MiB` (`torch.cuda.mem_get_info`) |
| NVIDIA Driver Version | `581.29` |
| CUDA Availability | `True` |
| CUDA Runtime Version | `13.0` |
| PyTorch Version | `2.14.1+cu130` |
| Python Version | `3.14.7` |
| Target RTX 2050 Output Directory | `results/v5/rtx2050/` |

---

## 2. Updated Implementation Compatibility

Inspected `engine/v5/` (`__init__.py`, `calibration_manager.py`, `confidence_estimator.py`, `contracts.py`, `decision_engine.py`, `hardware_matcher.py`, `latency_predictor.py`, `uncertainty_estimator.py`, `v5_executor.py`), `benchmarks/collect_v5_calibration.py`, and `tests/v5/`.

`benchmarks/collect_v5_calibration.py` implements all finalized V5 protocol requirements:
- **Matrix (`--mode exact_per_batch`):** `405` configurations, `2,835` raw trials (`D_fit`: `9`, `D_res` exact-batch: `270` across 3 independent rounds, `D_res` locally pooled `interp_1_64`: `90`, `D_eval`: `36`).
- **Execution & Timing Protocol:** `WARMUP_ITERATIONS = 50`, `POST_CAPTURE_WARMUP_REPLAYS = 3`, `TRIALS = 7` alternating `normal->graph` / `graph->normal`, `OUTPUT_CLONE_POLICY = "symmetric_no_clone"`, `N_MIN = 30`, `SEED = 42`, `COOLDOWN_SECONDS = 5.0`.
- **Component Separation:** Records Normal per-replay latency, Graph per-replay latency, and Graph capture/setup cost separately.
- **Data Isolation & Staging:** Unique `observation_id`s, strict `D_fit` / `D_res` / `D_eval` disjointness (including disjoint batch sizes for `D_eval`), no historical A/B/C leakage, atomic `.in_progress` staging, and `manifests/sha256_manifest.txt` generation.

---

## 3. Previous Run and `task-547` Status

- **First Run (interrupted ~325/405 by server restart):** No `.in_progress` directory remains on disk; it was superseded by `task-547`.
- **Second Run (`task-547`):** **Completed cleanly** (`results/v5/rtx2050/status.json`):
  - `state`: `"COMPLETE"`
  - `mode`: `"exact_per_batch"`
  - `completed_configs`: `405` / `405`
  - `expected_trials`: `2835` (verified `2835` rows in `results/v5/rtx2050/raw/v5_raw_trials.csv`)
  - `skipped_configs`: `0` (`results/v5/rtx2050/validation/v5_skipped_configs.csv` has 0 failure rows)
  - `elapsed_seconds`: `1483.39`
  - `observation_id`s: `405` unique IDs across `raw/v5_raw_trials.csv`, `residuals/v5_observations.csv`, and `manifests/partition_manifest.csv`
  - `results/v5/rtx2050/v5_calibration_v2.json`: loads cleanly via `CalibrationManager().load_profile(...)` (`schema_version = 2`, `EXACT_NATIVE`, `36` component residual distributions each with `n_observations = 30` and `0` `D_eval`/`D_fit` leakage)
  - `results/v5/rtx2050/sha256_manifest.txt`: `9 / 9` files verified (`0` mismatches, `0` missing).

---

## 4. Existing Partial Data and Recoverability

- There is **no partial or `.in_progress` data** on disk; `results/v5/rtx2050/` contains a complete 405-configuration / 2,835-trial dataset from `task-547`.
- No partial-run recovery or merging is needed.

---

## 5. Matrix Verification

Dry-run output (`--mode exact_per_batch --dry-run`) confirmed:
- `d_fit_configs`: `9`
- `d_res_configs`: `360` (`270` `exact_batch` + `90` `locally_pooled` across `interp_1_64`)
- `d_eval_configs`: `36`
- `total_configs`: `405`
- `total_raw_trials_at_7_per_config`: `2835`
- `12` residual signature groups × `3` components (`normal_per_replay`, `graph_per_replay`, `graph_capture_setup`) = `36` component groups, all with `independent_obs_count = 30` (`meets_n_min_30: true`).

---

## 6. Historical Integrity Results

All existing manifests and checksums passed with **0 mismatches and 0 missing files**:

| Artifact Set | Manifest / Baseline Checked | Files Checked | Mismatches | Missing |
|---|---|---|---|---|
| Historical V1–V4.1 & A/B/C Baseline | Stage 4B 108-file SHA-256 baseline | 108 | 0 | 0 |
| RTX 5060 Ti Calibration | `results/v5/rtx5060ti/manifests/sha256_manifest.txt` | 6 | 0 | 0 |
| RTX 5060 Ti Evaluation | `results/v5/rtx5060ti/evaluation/sha256_manifest.txt` | 8 | 0 | 0 |
| RTX 5060 Ti Profile | `profiles/rtx5060ti/v5_calibration_v2.sha256.txt` | 1 | 0 | 0 |
| RTX 2050 Calibration (`task-547`) | `results/v5/rtx2050/sha256_manifest.txt` | 9 | 0 | 0 |

---

## 7. Safe Validation Results

- **CPU-only V5 Test Suite (`CUDA_VISIBLE_DEVICES="" python -m pytest tests/v5 -v`):**
  - **79 passed in 6.71s**, `0` failed, `0` skipped.
- **Collector CLI Help (`python benchmarks/collect_v5_calibration.py --help`):**
  - Exited `0`.
- **Collector Dry-Run (`python benchmarks/collect_v5_calibration.py --output-dir results/v5/rtx2050 --profile-out profiles/rtx2050/v5_calibration_v2.json --mode exact_per_batch --dry-run`):**
  - Exited `0` with `"status": "DRY_RUN_VALIDATED"`, `405` configs, `2835` trials.

---

## 8. Blockers and Inconsistencies

1. **Unsafe CLI Defaults for RTX 2050 (Important Operational Condition):**
   `benchmarks/collect_v5_calibration.py` defaults `--output-dir` to `results/v5/rtx5060ti` and `--profile-out` to `profiles/rtx5060ti/v5_calibration_v2.json`. Running it without explicit RTX 2050 overrides would overwrite the frozen RTX 5060 Ti calibration artifacts.
2. **Artifact Schema/Layout Difference Between `task-547` (`results/v5/rtx2050/`) and Updated Collector:**
   Because `task-547` ran on the pre-update RTX 2050 collector before the RTX 5060 Ti files were synced:
   - `results/v5/rtx2050/` has `residuals/v5_observations.csv`, `telemetry/v5_telemetry_1hz.csv`, root `sha256_manifest.txt`, and `validation/v5_skipped_configs.csv`, whereas the updated collector writes `residuals/v5_d_res_residuals.csv`, `telemetry/gpu_telemetry_1hz.csv`, `manifests/sha256_manifest.txt`, `validation/eager_vs_graph_validation.json`, and `profiles/rtx2050/v5_calibration_v2.json`.
   - `results/v5/rtx2050/v5_calibration_v2.json` is already complete and schema-v2 valid (`36/36` sufficient groups), but lacks the `validation/eager_vs_graph_validation.json` artifact produced by the updated collector during `D_fit`.

---

## 9. Final Verdict

**`READY WITH CONDITIONS`**

- **If re-running calibration with the updated RTX 5060 Ti-aligned collector for full artifact parity (`eager_vs_graph_validation.json`, `profiles/rtx2050/v5_calibration_v2.json`):** You **must** pass explicit RTX 2050 paths so RTX 5060 Ti data is untouched:
  ```powershell
  python benchmarks/collect_v5_calibration.py --output-dir results/v5/rtx2050 --profile-out profiles/rtx2050/v5_calibration_v2.json --mode exact_per_batch
  ```
- **If keeping the completed `task-547` dataset:** `results/v5/rtx2050/v5_calibration_v2.json` is already `COMPLETE` (405/405 configs, 2,835/2,835 trials, 36/36 residual groups with `n = 30`), and only requires noting the pre-update layout difference (or running standalone F-02 equivalence validation / copying the profile to `profiles/rtx2050/v5_calibration_v2.json` during the evaluation stage).
