# V5 Stage 4C — RTX 2050 Calibration Report

**Dataset Status:** `COMPLETE`  
**Target Hardware:** NVIDIA GeForce RTX 2050 (4 GB VRAM)  
**Calibration Mode:** `exact_per_batch`  
**Output Directory:** `results/v5/rtx2050/`  
**Profile Artifact:** `results/v5/rtx2050/v5_calibration_v2.json`  

---

## 1. Hardware and Software Fingerprint

Verified from `results/v5/rtx2050/environment_fingerprint.json` and live environment checks:

| Field | Value |
|---|---|
| GPU Name | `NVIDIA GeForce RTX 2050` |
| Total VRAM | `4096 MiB` (4 GB) |
| Compute Capability | `8.6` |
| Device Type / Index | `cuda:0` |
| NVIDIA Driver Version | `581.29` |
| CUDA Runtime Version | `13.0` |
| Python Version | `3.14.7` |
| PyTorch Version | `2.14.1+cu130` |

---

## 2. Matrix Alignment Changes

`benchmarks/collect_v5_calibration.py` was aligned to the finalized `exact_per_batch` calibration matrix matching the RTX 5060 Ti V5 protocol:

- **`D_fit` (9 configurations, 63 trials):**
  - Architectures: `mlp_baseline`, `cnn_baseline`, `transformer_baseline`
  - Batch sizes: `1, 16, 64`
  - Expected replays: `N = 100`
- **`D_res` Exact-Batch (270 configurations, 1,890 trials):**
  - 3 architectures × 3 exact batch sizes (`1, 16, 64`) × 10 replay counts (`1, 5, 10, 15, 20, 30, 50, 100, 300, 1000`) × 3 independent model-instantiation rounds (`exact_b1`, `exact_b16`, `exact_b64`)
  - Produces **30 independent observations** per `(architecture, batch_size, component)` group
- **`D_res` Locally Pooled Interpolation (`interp_1_64`, 90 configurations, 630 trials):**
  - 3 architectures × 6 intermediate batch sizes (`2, 6, 8, 12, 24, 48`) × 5 replay counts (`1, 10, 20, 100, 1000`)
  - Produces **30 independent observations** per `(architecture, component)` group
- **`D_eval` Held-Out Archive (36 configurations, 252 trials):**
  - 3 architectures × 3 held-out batch sizes (`4, 32, 128`) × 4 replay counts (`1, 10, 100, 1000`)
  - Strictly excluded from `v5_calibration_v2.json` and `residuals/v5_observations.csv` and not yet executed through the V5 decision engine

**Measurement Protocol:** Warmup = 50, post-capture warmup = 3, trials = 7 per configuration, symmetric no-clone output semantics, alternating execution order, separate `normal_per_replay`, `graph_per_replay`, and `graph_capture_setup` measurements, and ~1 Hz GPU telemetry.

---

## 3. Pre-Execution Tests and Dry-Run Results

- `python benchmarks/collect_v5_calibration.py --help`: exited 0.
- `python benchmarks/collect_v5_calibration.py --mode exact_per_batch --dry-run`: `DRY_RUN_VALIDATED` (405 configurations, 2,835 trials, 405 unique `observation_id`s).
- `python -m pytest tests/v5 -v`: **68 passed, 0 failed** (`7.28 s`).
- Preflight report recorded in `reports/V5_STAGE4C_RTX2050_PREFLIGHT.md`.

---

## 4. Calibration Execution Summary

| Metric | Value |
|---|---|
| Command | `python benchmarks/collect_v5_calibration.py --mode exact_per_batch` |
| Final State (`status.json`) | `COMPLETE` (`.in_progress` removed) |
| Total Elapsed Runtime | `1483.39 s` (~24.7 minutes) |
| Completed Configurations | `405 / 405` (`D_fit`: 9, `D_res`: 360, `D_eval`: 36) |
| Raw Trial Rows (`v5_raw_trials.csv`) | `2835 / 2835` |
| Unique `observation_id`s | `405 / 405` (100% unique across `D_fit`, `D_res`, `D_eval`) |
| `D_eval` Calibration Leakage | `0` (`D_eval` configurations and `observation_id`s absent from all 36 residual groups) |
| Skipped / OOM Configurations | `0` (`validation/v5_skipped_configs.csv` has 0 failure rows) |

---

## 5. Residual Counts per Architecture, Batch Group, and Component

All 12 signature groups × 3 components = **36 residual distributions** in `v5_calibration_v2.json` satisfy `n_observations == 30` (`is_sufficient == True`, `N_MIN = 30`):

| Architecture | Group Key | Batch Range | `normal_per_replay` (`n`, `q_abs_log`, `exp`) | `graph_per_replay` (`n`, `q_abs_log`, `exp`) | `graph_capture_setup` (`n`, `q_abs_log`, `exp`) |
|---|---|---|---|---|---|
| `mlp_baseline` | `exact_b1` | `[1, 1]` | 30, 0.3489, 1.4175× | 30, 1.8033, 6.0694× | 30, 0.6636, 1.9417× |
| `mlp_baseline` | `exact_b16` | `[16, 16]` | 30, 0.3965, 1.4866× | 30, 1.6576, 5.2465× | 30, 0.3209, 1.3783× |
| `mlp_baseline` | `exact_b64` | `[64, 64]` | 30, 0.3512, 1.4207× | 30, 1.3759, 3.9588× | 30, 0.1982, 1.2192× |
| `mlp_baseline` | `interp_1_64` | `[1, 64]` | 30, 0.4132, 1.5116× | 30, 0.6455, 1.9070× | 30, 0.6510, 1.9174× |
| `cnn_baseline` | `exact_b1` | `[1, 1]` | 30, 0.2327, 1.2620× | 30, 0.6455, 1.9069× | 30, 0.9647, 2.6241× |
| `cnn_baseline` | `exact_b16` | `[16, 16]` | 30, 0.2981, 1.3473× | 30, 0.8485, 2.3362× | 30, 1.4648, 4.3265× |
| `cnn_baseline` | `exact_b64` | `[64, 64]` | 30, 0.4997, 1.6483× | 30, 0.4191, 1.5206× | 30, 0.4490, 1.5667× |
| `cnn_baseline` | `interp_1_64` | `[1, 64]` | 30, 0.1540, 1.1665× | 30, 0.7048, 2.0235× | 30, 1.3722, 3.9441× |
| `transformer_baseline` | `exact_b1` | `[1, 1]` | 30, 0.1064, 1.1123× | 30, 1.5707, 4.8099× | 30, 0.5545, 1.7411× |
| `transformer_baseline` | `exact_b16` | `[16, 16]` | 30, 0.0879, 1.0919× | 30, 0.6019, 1.8255× | 30, 0.2834, 1.3277× |
| `transformer_baseline` | `exact_b64` | `[64, 64]` | 30, 0.1157, 1.1226× | 30, 0.1004, 1.1056× | 30, 0.3376, 1.4016× |
| `transformer_baseline` | `interp_1_64` | `[1, 64]` | 30, 0.2045, 1.2269× | 30, 1.4046, 4.0738× | 30, 0.4767, 1.6108× |

Profile validation via `CalibrationManager().load_profile("results/v5/rtx2050/v5_calibration_v2.json", target_hardware=...)`:
- `schema_version`: `2`
- `match_result.status`: `EXACT_NATIVE`
- `has_v5_residuals`: `True`
- `provenance.raw_trials_sha256`: `ae9e219de22f0226910b6a62618295de1698a5733b32fea4b3575c52d80fbbfa`

---

## 6. Peak VRAM and Telemetry Observations

**PyTorch CUDA Memory (`residuals/v5_observations.csv` across all 405 configs):**
- **Peak Allocated VRAM:** `17.01 MB` min – `51.66 MB` max
- **Peak Reserved VRAM:** `44.00 MB` min – `108.00 MB` max

**1 Hz GPU Telemetry (`telemetry/v5_telemetry_1hz.csv`, 1,332 samples):**
- **GPU Utilization (%):** min `0.0%`, max `100.0%`, mean `55.1%`
- **System-Wide GPU Memory Used (MiB):** min `674.0 MiB`, max `1287.0 MiB` (of `4096 MiB`)
- **Power Draw (W):** min `4.51 W`, max `35.31 W`, mean `18.31 W`
- **SM Clock (MHz):** min `210.0 MHz`, max `1702.0 MHz`, mean `1235.78 MHz`
- **Memory Clock (MHz):** min `405.0 MHz`, max `5501.0 MHz`, mean `5054.39 MHz`
- **Temperature (°C):** min `41.0 °C`, max `61.0 °C`, mean `55.96 °C`
- **Performance States (`pstate`):** `P3` (1,208 samples), `P5` (104 samples), `P8` (20 samples)

---

## 7. SHA-256 Manifest and Historical Integrity

- **Artifact Manifest (`results/v5/rtx2050/sha256_manifest.txt`):** All 9 output files verified against recorded SHA-256 checksums (Note: `sha256_manifest.txt` was regenerated after the final `COMPLETE` `status.json` write so `status.json` matches its manifest hash `6b3078334c89b4f99ffeac51e2f6c3e9b21ce76800fb0c7112b72ac92695150f`).
- **Historical Baseline Integrity:** Checked 108 historical V1–V4.1, A/B/C, and `results/v5/rtx5060ti/` files against the Stage 4B SHA-256 baseline:
  - `checked = 108`, `changed = 0`, `missing = 0`.

---

## 8. Final Dataset Status

**`COMPLETE` — Ready for separate Stage 4D `D_eval` evaluation.**  
Per Stage 4C rules, `D_eval` has **not** been executed through the V5 decision engine (`V5AdaptiveExecutor`).
