# V5 Stage 4C-2 — Frozen RTX 2050 V5 Calibration Profile Report

**Final Status:** **`FROZEN SUCCESSFULLY`**  
**Mode:** CPU-Only (`CUDA_VISIBLE_DEVICES=""`, no GPU benchmarks, no `D_eval` execution)  
**Source Profile:** `results/v5/rtx2050/v5_calibration_v2.json` (unmodified)  
**Frozen Profile:** `profiles/rtx2050/v5_calibration_v2.json`  
**Checksum File:** `profiles/rtx2050/v5_calibration_v2.sha256.txt`  

---

## 1. Provenance & SHA-256 Verification

| Artifact | Path | SHA-256 |
|---|---|---|
| **Frozen V5 Profile** | `profiles/rtx2050/v5_calibration_v2.json` | `EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3` |
| **Source Collector Profile** | `results/v5/rtx2050/v5_calibration_v2.json` | `EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3` |
| **Source Raw Trials** | `results/v5/rtx2050/raw/v5_raw_trials.csv` | `AE9E219DE22F0226910B6A62618295DE1698A5733B32FEA4B3575C52D80FBBFA` |
| **Source Dataset Manifest** | `results/v5/rtx2050/sha256_manifest.txt` | `EA10DE152A4111D43ED3709104FE9D64CFAF930020EB2025EB6F3A77AEB3A545` |

- **Source vs Destination Byte-for-Byte Match:** **`True`** (`EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3` == `EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3`).
- **`provenance.raw_trials_sha256`:** Matches `results/v5/rtx2050/raw/v5_raw_trials.csv` (`AE9E219DE22F0226910B6A62618295DE1698A5733B32FEA4B3575C52D80FBBFA`).
- **Source Dataset Manifest (`results/v5/rtx2050/sha256_manifest.txt`):** `9 / 9` entries verified.

---

## 2. Parser & Hardware Fingerprint Verification

Re-parsed `profiles/rtx2050/v5_calibration_v2.json` via `CalibrationManager().load_profile(...)`:
- **`profile_id`:** `rtx2050_v5_exact_per_batch_20261220T163528Z`
- **`schema_version`:** `2`
- **`error_code`:** `None`
- **`match_result.status`:** **`EXACT_NATIVE`**
- **`match_result.high_confidence_eligible`:** **`True`**
- **Hardware Fingerprint:**
  - `gpu_name`: `NVIDIA GeForce RTX 2050`
  - `compute_capability`: `8.6`
  - `total_vram_mb`: `4096`
  - `driver_version`: `581.29`
  - `cuda_runtime_version`: `13.0`
  - `pytorch_version`: `2.14.1+cu130`
  - `python_version`: `3.14.7`
  - `device_type` / `device_index`: `cuda` / `0`

---

## 3. Residual Sufficiency & Confidence Eligibility

All **`36 / 36`** residual distributions (`12` signature groups × `3` components: `normal_per_replay`, `graph_per_replay`, `graph_capture_setup`) passed:
- `n_observations = 30` (`>= N_MIN = 30`, `is_sufficient = True`)
- `quantile_method = "split_conformal"`
- `quantile_level = 0.90`
- `conformal_rank_k = 28`
- `validated_batch_range`: `[1, 1]` (`exact_b1`), `[16, 16]` (`exact_b16`), `[64, 64]` (`exact_b64`), `[1, 64]` (`interp_1_64`)

Confidence probe on the frozen profile:
- `mlp_baseline` (`B=16`, `exact`), `mlp_baseline` (`B=4`, `interpolated_batch`), `cnn_baseline` (`B=1`, `exact`), `transformer_baseline` (`B=32`, `interpolated_batch`) → **`HIGH`**
- `mlp_baseline` (`B=128`, `extrapolated_batch`) → **`LOW`** (`BATCH_EXTRAPOLATED`)

---

## 4. `D_eval` Leakage Check

- Cross-checked all `observation_id`s in all `36` residual distributions against the `36` `D_eval` `observation_id`s in `results/v5/rtx2050/manifests/partition_manifest.csv`: **`0` overlaps (`0` leakage)**.

---

## 5. Historical & RTX 5060 Ti Integrity

- **Historical V1–V4.1 & A/B/C Baseline:** `108 / 108` files verified (`0` mismatches, `0` missing).
- **RTX 5060 Ti Artifacts:** `18 / 18` entries verified across `results/v5/rtx5060ti/manifests/sha256_manifest.txt` (`6`), `results/v5/rtx5060ti/evaluation/sha256_manifest.txt` (`8`), and `profiles/rtx5060ti/v5_calibration_v2.sha256.txt` (`4`) (`0` mismatches, `0` missing).

---

## 6. Stop Gate

- **`FROZEN SUCCESSFULLY`**
- `D_eval` has **not** been executed. The frozen profile `profiles/rtx2050/v5_calibration_v2.json` is immutable and ready for Stage 4C-3 held-out evaluation.
