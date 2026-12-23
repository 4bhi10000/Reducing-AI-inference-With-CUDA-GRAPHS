# V5 Stage 4C-1 — RTX 5060 Ti `exact_per_batch` Calibration Report

**Status:** **`COMPLETE`** — Exit code `0`, `405/405` configurations, `2,835/2,835` raw trials, `0` failures, `0` OOMs.  
**Important Scope Note:** This report documents **calibration collection and integrity verification only**. `D_eval` has **not** been executed through the V5 decision engine, and no V5 decision-accuracy or performance claims are made here.

---

## 1. Execution Summary & Runtime

| Property | Measured Value |
|---|---|
| Command Executed | `python benchmarks/collect_v5_calibration.py --mode exact_per_batch --output-dir results/v5/rtx5060ti --profile-out results/v5/rtx5060ti/v5_calibration_v2.json` |
| Start / End (UTC) | `2026-12-20T04:13:53.4593657Z` → `2026-12-20T04:19:06.9040430Z` |
| Total Elapsed Runtime | **`313.49 s` (`5m 13.5s`)** *(faster than `~11–15 min` pre-run estimate)* |
| Atomic Staging | `.in_progress/` → promoted cleanly to `COMPLETE` (`.in_progress/` removed) |
| Final Profile Path | `results/v5/rtx5060ti/v5_calibration_v2.json` *(outside legacy `profiles/`)* |
| Profile SHA-256 | `0755D8652FC887BC68E44FF450B7253D0835B38D26C37EE59674F16E8E3383D7` |
| Raw Trials SHA-256 | `33E3F3903035111F528526614AA23AD7762473A00F772B304B3D917CB4F8C0EE` |
| Manifest Verification | **`6 / 6`** entries in `results/v5/rtx5060ti/manifests/sha256_manifest.txt` **MATCH** |
| Failures / OOMs / Skipped | **`0` / `0` / `0`** |

---

## 2. Verified Hardware & Software Environment

- **GPU:** `NVIDIA GeForce RTX 5060 Ti` (`CC 12.0`, `16,311 MiB` total, `14,941 MiB` free at preflight)
- **Driver / CUDA:** NVIDIA KMD `610.88`, PyTorch CUDA Runtime `13.0`, Python `3.12.10`, PyTorch `2.14.1+cu130`, `Windows-11-10.0.26300-SP0`
- **Free Disk (preflight):** `171.5 GiB`
- **Git Branch / Commit:** `refs/heads/main` / `f4717268db5169a8be4983fe6cde46a876ad89e9`
- **Collector Pre-Run Dry-Run:** `DRY_RUN_VALIDATED`, `torch.cuda.is_initialized() == False`

---

## 3. Dataset Partition & Trial Counts (Verified CPU-Only)

| Partition | Configs | Raw Trials (`7`/config) | Batch Sizes | Replay Counts (`N`) | Status |
|---|---:|---:|---|---|---|
| `D_fit` (anchors) | `9` | `63` | `[1, 16, 64]` | `100` | Verified disjoint |
| `D_res` (`exact_batch`) | `270` | `1,890` | `[1, 16, 64]` | `1, 5, 10, 15, 20, 30, 50, 100, 300, 1000` × `3` rounds | Verified disjoint |
| `D_res` (`locally_pooled` interp) | `90` | `630` | `[2, 6, 8, 12, 24, 48]` | `1, 10, 20, 100, 1000` × `1` round | Verified disjoint |
| `D_eval` (strictly held out) | `36` | `252` | `[4, 32, 128]` | `1, 10, 100, 1000` | **Zero entry into `D_fit`/`D_res`** |
| **Total** | **`405`** | **`2,835`** | — | — | **All unique `observation_id`s** |

Additional integrity checks passed (CPU-only, `torch.cuda.is_initialized() == False`):
- `CalibrationManager.load_profile()` loaded `results/v5/rtx5060ti/v5_calibration_v2.json` as **`schema_version = 2`**, **`EXACT_NATIVE`**, `has_v5_residuals = True`, `is_legacy_profile = False`.
- All `2,835` raw trial rows have finite, strictly positive latencies across all 5 timing columns and `output_clone_policy == "symmetric_no_clone"`.
- `residuals/v5_d_res_residuals.csv` has exactly **`1,080` rows** (`360` each for `normal_per_replay`, `graph_per_replay`, `graph_capture_setup`), with **zero** `:deval:` IDs and **zero** `D_eval` batch sizes (`{4, 32, 128}`).
- `validation/eager_vs_graph_validation.json`: **`9 / 9`** `D_fit` eager-vs-graph validations passed (`max_abs_diff = 0.00e+00`, `rtol=1e-4, atol=1e-5`).

---

## 4. Residual Group Summary (`12` Groups × `3` Components = `36` Distributions)

Every distribution uses `quantile_method="split_conformal"`, `quantile_level=0.90`, **`n=30` unique independent observations**, **`conformal_rank_k=28`** (0-indexed `sorted_abs_r[27]`), and `is_sufficient=True`. *(Descriptive calibration values only — no `D_eval` accuracy claims.)*

| Residual Group Key | Pooling Mode | `normal_per_replay` (`q` / `F`) | `graph_per_replay` (`q` / `F`) | `graph_capture_setup` (`q` / `F`) |
|---|---|---:|---:|---:|
| `mlp:...:mlp_baseline:exact_b1` | `exact_batch` | `0.9741` / **`2.649`** | `1.0312` / **`2.804`** | `0.3997` / `1.491` |
| `mlp:...:mlp_baseline:exact_b16` | `exact_batch` | `0.7622` / `2.143` | `0.6389` / `1.894` | `0.5942` / `1.812` |
| `mlp:...:mlp_baseline:exact_b64` | `exact_batch` | `0.7344` / `2.084` | `0.5199` / `1.682` | `0.3817` / `1.465` |
| `mlp:...:mlp_baseline:interp_1_64` | `locally_pooled` | `0.4653` / `1.593` | `0.6129` / `1.846` | `0.5735` / `1.775` |
| `cnn:...:cnn_baseline:exact_b1` | `exact_batch` | `0.8302` / `2.294` | `0.5338` / `1.705` | `0.5947` / `1.812` |
| `cnn:...:cnn_baseline:exact_b16` | `exact_batch` | `0.4944` / `1.639` | `0.3848` / `1.469` | `0.5658` / `1.761` |
| `cnn:...:cnn_baseline:exact_b64` | `exact_batch` | `0.2581` / `1.295` | `0.1050` / `1.111` | `0.2886` / `1.335` |
| `cnn:...:cnn_baseline:interp_1_64` | `locally_pooled` | `0.6252` / `1.869` | `0.4675` / `1.596` | `0.5390` / `1.714` |
| `transformer:...:transformer_baseline:exact_b1` | `exact_batch` | `0.3755` / `1.456` | `0.4022` / `1.495` | `0.3166` / `1.372` |
| `transformer:...:transformer_baseline:exact_b16` | `exact_batch` | `0.6378` / `1.892` | `0.2147` / `1.240` | `0.2962` / `1.345` |
| `transformer:...:transformer_baseline:exact_b64` | `exact_batch` | `0.5500` / `1.733` | `0.0910` / `1.095` | `0.3260` / `1.385` |
| `transformer:...:transformer_baseline:interp_1_64` | `locally_pooled` | `0.3109` / `1.365` | `0.4295` / `1.536` | `0.2732` / `1.314` |

**Notable descriptive calibration observation:** Small-batch exact groups (especially `mlp_baseline:exact_b1`, `F_N=2.649, F_G=2.804`) exhibit substantially wider expansion factors than large-batch groups (`transformer_baseline:exact_b64`, `F_G=1.095`). This reflects real per-replay cost variation across `N ∈ {1, 5, 10, ..., 1000}` relative to the single `D_fit` anchor measured at `N=100` (single-shot launch overhead at `N=1` is not amortized like `N=100`!). This is recorded strictly as a calibration observation to inspect during Stage 4C-2 evaluation.

---

## 5. GPU Telemetry (`telemetry/gpu_telemetry_1hz.csv`, `290` Samples)

| Metric | Min | Mean | Max |
|---|---:|---:|---:|
| Temperature (`°C`) | `48.0` | `56.6` | `72.0` |
| GPU Utilization (`%`) | `0.0` | `46.4` | `100.0` |
| Power Draw (`W`) | `29.1` | `79.4` | `181.7` |
| System-Wide VRAM Used (`MiB`, `nvidia-smi`) | `1,164` | — | `1,467` |

*Telemetry limitation note:* `collect_v5_calibration.py` logs system-wide GPU `mem_used_mib` via 1 Hz `nvidia-smi` (`1,467 / 16,311 MiB` peak = `9.0%` of total VRAM), **not** per-configuration `torch.cuda.max_memory_allocated()` / `max_memory_reserved()`. Those PyTorch allocator metrics are therefore **not recorded** in this run.

---

## 6. Output Artifacts (`results/v5/rtx5060ti/`)

- `status.json` (`"state": "COMPLETE"`)
- `v5_calibration_v2.json` (`schema_version: 2`, `12` groups × `3` components)
- `raw/v5_raw_trials.csv` (`2,835` rows)
- `residuals/v5_d_res_residuals.csv` (`1,080` rows)
- `telemetry/gpu_telemetry_1hz.csv` (`290` rows)
- `validation/eager_vs_graph_validation.json` (`9/9` passed)
- `manifests/sha256_manifest.txt` (`6/6` verified)
- `logs/collection_stdout.log`

---

## 7. Isolation & Stop Gate

- **Historical V1–V4.1, A/B/C, RTX 2050, and legacy `profiles/` modified:** **No.**
- **`D_eval` executed through the V5 decision engine?** **No.** (Stopped cleanly per instructions.)

**Ready for separate explicit approval** to proceed to Stage 4C-2 (`D_eval` evaluation through the V5 decision engine against `results/v5/rtx5060ti/v5_calibration_v2.json`).
