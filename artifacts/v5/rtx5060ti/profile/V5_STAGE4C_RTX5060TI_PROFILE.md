# V5 Stage 4C-2 — Frozen RTX 5060 Ti V5 Calibration Profile Report

**Status:** **`FROZEN & VERIFIED`** — Built strictly from `D_fit` + `D_res` (`D_eval` excluded), validated via `parse_v2_profile()` and `CalibrationManager().load_profile()`, CPU-only (`torch.cuda.is_initialized() == False`).  
**Immutability Rule:** Do **not** edit `profiles/rtx5060ti/v5_calibration_v2.json` after freezing. Any future change requires a new separately versioned profile and report.

---

## 1. Frozen Profile & Provenance Checksums

| Artifact | Path | SHA-256 |
|---|---|---|
| **Frozen V5 Profile** | [profiles/rtx5060ti/v5_calibration_v2.json](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/profiles/rtx5060ti/v5_calibration_v2.json) | `22280D5B800A9701532285C35BCDDC633D9F11CEC44D3E23E36A2D243132DDB5` |
| **Frozen Profile Manifest** | [profiles/rtx5060ti/v5_calibration_v2.sha256.txt](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/profiles/rtx5060ti/v5_calibration_v2.sha256.txt) | *(contains all 4 hashes below)* |
| Source Raw Trials | `results/v5/rtx5060ti/raw/v5_raw_trials.csv` | `33E3F3903035111F528526614AA23AD7762473A00F772B304B3D917CB4F8C0EE` |
| Source Dataset Manifest | `results/v5/rtx5060ti/manifests/sha256_manifest.txt` | Verified `6 / 6` entries MATCH (`state == "COMPLETE"`) |
| Source Collector Profile | `results/v5/rtx5060ti/v5_calibration_v2.json` | `0755D8652FC887BC68E44FF450B7253D0835B38D26C37EE59674F16E8E3383D7` |
| Legacy Local Profile (untouched) | `profiles/rtx5060ti/extended_anchors.json` | Preserved unchanged |

- **Profile ID:** `rtx5060ti_v5_frozen_exact_per_batch_v2` (`schema_version: 2`, `frozen: true`)
- **Hardware Fingerprint:** `NVIDIA GeForce RTX 5060 Ti` (`CC 12.0`, `16311` MiB, `cuda:0`, driver `610.88`, CUDA runtime `13.0`, PyTorch `2.14.1+cu130`, Python `3.12.10`)
- **Methodology Metadata:** `warmup_iterations=50`, `post_capture_warmup_replays=3`, `calibration_trials=7`, `output_clone_policy="symmetric_no_clone"`, `seed=42`, `quantile_method="split_conformal"`, `quantile_level=0.90`, `n_min_required=30`.

---

## 2. Partition Discipline & `D_eval` Exclusion Verification

- **`D_fit` (`rtx5060ti_dfit_v5`):** `9` configs (`63` raw trials; `mlp_baseline`, `cnn_baseline`, `transformer_baseline` × `B ∈ {1, 16, 64}` at `N=100`). Recomputed anchor medians matched collector profile within `1e-12`.
- **`D_res` (`rtx5060ti_dres_v5`):** `360` configs (`2,520` raw trials; `12` groups × `30` unique `observation_id`s × `3` components = `1,080` residuals). Recomputed `q_abs_log` and `expansion_factor` matched collector profile within `1e-12`.
- **`D_eval` (`rtx5060ti_deval_v5`):** `36` configs (`252` raw trials; `B ∈ {4, 32, 128}`). **Skipped at CSV read time** — zero `D_eval` timings entered anchor fitting, residual calibration, quantile computation, or confidence thresholds.

---

## 3. Residual Counts & Validity Across All `12` Groups × `3` Components

All **`36`** distributions have **`n = 30` unique independent observations**, **`conformal_rank_k = 28`** (0-indexed `sorted_abs_r[27]`), `quantile_method = "split_conformal"`, `quantile_level = 0.90`, `is_sufficient = True`, and **`0` invalid intervals** across all 36 distributions:

| Group Key | Pooling Mode | Validated Range | `N` (`n, k`) | `G` (`n, k`) | `S` (`n, k`) |
|---|---|---|---:|---:|---:|
| `mlp:...:mlp_baseline:exact_b1` | `exact_batch` | `[1, 1]` | `30, 28` | `30, 28` | `30, 28` |
| `mlp:...:mlp_baseline:exact_b16` | `exact_batch` | `[16, 16]` | `30, 28` | `30, 28` | `30, 28` |
| `mlp:...:mlp_baseline:exact_b64` | `exact_batch` | `[64, 64]` | `30, 28` | `30, 28` | `30, 28` |
| `mlp:...:mlp_baseline:interp_1_64` | `locally_pooled` | `[1, 64]` | `30, 28` | `30, 28` | `30, 28` |
| `cnn:...:cnn_baseline:exact_b1` | `exact_batch` | `[1, 1]` | `30, 28` | `30, 28` | `30, 28` |
| `cnn:...:cnn_baseline:exact_b16` | `exact_batch` | `[16, 16]` | `30, 28` | `30, 28` | `30, 28` |
| `cnn:...:cnn_baseline:exact_b64` | `exact_batch` | `[64, 64]` | `30, 28` | `30, 28` | `30, 28` |
| `cnn:...:cnn_baseline:interp_1_64` | `locally_pooled` | `[1, 64]` | `30, 28` | `30, 28` | `30, 28` |
| `transformer:...:transformer_baseline:exact_b1` | `exact_batch` | `[1, 1]` | `30, 28` | `30, 28` | `30, 28` |
| `transformer:...:transformer_baseline:exact_b16` | `exact_batch` | `[16, 16]` | `30, 28` | `30, 28` | `30, 28` |
| `transformer:...:transformer_baseline:exact_b64` | `exact_batch` | `[64, 64]` | `30, 28` | `30, 28` | `30, 28` |
| `transformer:...:transformer_baseline:interp_1_64` | `locally_pooled` | `[1, 64]` | `30, 28` | `30, 28` | `30, 28` |

*(No locally pooled interval is labeled or represented as an exact-batch interval. No cross-hardware, cross-architecture, cross-family, or cross-component pooling occurred.)*

---

## 4. Parser, Hardware Match & Confidence Eligibility Validation

- **`parse_v2_profile()`:** **PASS** (`schema_version=2`, `9` anchors, `12` residual groups).
- **Native hardware match (`RTX 5060 Ti` → `RTX 5060 Ti`, `allow_transfer=False`):** **`EXACT_NATIVE`**, `high_confidence_eligible=True`.
- **Cross-GPU transfer match (`RTX 5060 Ti` → `RTX 2050`, `allow_transfer=True`):** **`CROSS_GPU_TRANSFER`**, `high_confidence_eligible=False`, confidence capped at **`MEDIUM`** (`TRANSFERRED_PROFILE_CAP`).
- **Representative eligibility probe (zero `D_eval` timings read):**

| Workload | Batch | Match Level | Group Mode | Confidence | Blocking Reasons |
|---|---:|---|---|---|---|
| `mlp_baseline` | `1, 16, 64` | `exact` | `exact_batch` | **`HIGH`** | `[]` |
| `mlp_baseline` | `4, 32` | `interpolated_batch` | `locally_pooled` | **`HIGH`** | `[]` |
| `mlp_baseline` | `128` | `extrapolated_batch` | `none` | **`LOW`** | `["BATCH_EXTRAPOLATED", "INSUFFICIENT_CALIBRATION"]` |
| `mlp_wide` | `16` | `family_only` | `none` | **`LOW`** | `["ARCHITECTURE_MISMATCH_FAMILY_ONLY", "INSUFFICIENT_CALIBRATION"]` |
| `cnn_baseline` | `16` | `exact` | `exact_batch` | **`HIGH`** | `[]` |
| `transformer_baseline` | `16` | `exact` | `exact_batch` | **`HIGH`** | `[]` |
| Transferred `5060Ti → 2050` | `16` | `exact` | `exact_batch` | **`MEDIUM`** | `["TRANSFERRED_PROFILE_CAP"]` |

---

## 5. Stop Gate

- Raw dataset (`results/v5/rtx5060ti/`) and legacy profiles (`profiles/rtx5060ti/extended_anchors.json`, `profiles/rtx2050/*`) remain untouched.
- Zero `D_eval` outcomes were evaluated or inspected.
- Frozen profile is ready for Stage 4C-3 (held-out `D_eval` evaluation through the V5 decision engine) upon explicit approval.
