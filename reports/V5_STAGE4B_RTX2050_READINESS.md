# V5 Stage 4B — RTX 2050 Readiness Gate Report

**Status:** **`READY FOR CALIBRATION APPROVAL`**  
**Note:** Full GPU calibration has **NOT** been executed yet (awaiting explicit approval).

---

## 1. Actual Hardware & Software Fingerprint
- **GPU:** `NVIDIA GeForce RTX 2050` (`4096 MiB` VRAM, Compute Capability `8.6`)
- **Driver / CUDA / PyTorch:** Driver `581.29` | CUDA Runtime `13.0` | PyTorch `2.14.1+cu130` (`cuda_available=True`)
- **OS / Python / Git:** `Windows-11-10.0.26300-SP0` | Python `3.14.7` | Git HEAD `f471726`

## 2. Files Created & Modified
- **Created:**
  - `benchmarks/collect_v5_calibration.py` (F-01 isolated V5 collector, outputs to `results/v5/rtx2050/`)
  - `tests/v5/test_v5_stage4b_fixes.py` (CPU-only tests for F-01, F-02, F-03, F-04, F-05, F-10)
  - `reports/V5_STAGE4B_RTX2050_ENVIRONMENT.md`
  - `reports/V5_STAGE4B_RTX2050_READINESS.md`
- **Modified:**
  - `engine/v5/v5_executor.py` (F-02 controlled eager-vs-Graph output validation + `GRAPH_OUTPUT_MISMATCH` fallback + validation caching)
  - `engine/v5/calibration_manager.py` (F-03 `raw_trials_sha256` 64-hex enforcement, F-04 `observation_ids` uniqueness, F-05 `validated_batch_range` check, F-10 legacy dir deny-list)
  - `tests/v5/helpers.py` (added `raw_trials_sha256` to `make_v2_profile_dict`)

## 3. High-Priority Blocker Resolution Status
- **F-01 (V5 calibration collector):** **Resolved** (`benchmarks/collect_v5_calibration.py`: `warmup=50`, `post_capture_warmup=3`, `trials=7`, `symmetric_no_clone`, 1 Hz telemetry, atomic `.in_progress` -> `COMPLETE`, `sha256_manifest.txt`, strict `D_fit`/`D_res`/`D_eval` disjointness, `N_MIN=30` preserved).
- **F-02 (Graph output validation):** **Resolved** (`V5AdaptiveExecutor.execute()` validates `torch.testing.assert_close` once per `(model_signature, input_shape, dtype)`, emits `GRAPH_OUTPUT_MISMATCH` on failure, and rejects Graph execution if `validate_output=False` without prior validation evidence).
- **F-03 (Provenance integrity):** **Resolved** (`parse_v2_profile()` requires `provenance.raw_trials_sha256` as an exact 64-char hex string).

## 4. Revised Calibration Matrix & Independent Residual Counts
All 3 baseline architectures (`mlp_baseline`, `cnn_baseline`, `transformer_baseline`):
- **`D_fit` (9 configs):** `B ∈ {1, 16, 64}`, `N = 100` (point anchors only, `0` residuals).
- **`D_res (exact)` (90 configs):** `B ∈ {1, 16, 64}` × `N ∈ {1, 5, 10, 15, 20, 30, 50, 100, 300, 1000}`.
  - **Per exact batch size (`B=1`, `B=16`, or `B=64` alone):** Only **`10`** independent `(B, N)` observations per component (`l_normal_ms`, `l_graph_ms`, `c_setup_ms`). Since `10 < N_MIN (30)`, **exact single-batch intervals are marked invalid (`confidence = LOW`)** unless 30 independent observations are collected at that exact batch size.
  - **Local family-level exact-anchor pool (`{1, 16, 64}`):** **`30`** distinct `(B, N)` observations per architecture and component (`>= N_MIN=30`).
- **`D_res (interp_1_64)` (90 configs):** Local batch pooling across `B ∈ {2, 6, 8, 12, 24, 48}` × `N ∈ {1, 10, 20, 100, 1000}` -> **`30`** independent `(B, N)` observations per architecture and component (`>= N_MIN=30`).
- **`D_eval` (36+ configs, strictly disjoint):** `B ∈ {4, 32, 128}` × `N ∈ {1, 10, 100, 1000}` (`0` calibration use).

*Pooling Rule:* Observations are never pooled across different architectures, hardware, components, or model signatures.

## 5. RTX 2050 Memory-Safety Analysis, Peak VRAM & Expected Runtime
- **Model Memory Estimates (`estimate_model_memory_mb` at `B=64`):**
  - `mlp_baseline` (`793,098` params): `~3.15 MiB`
  - `cnn_baseline` (`102,154` params): `~6.39 MiB`
  - `transformer_baseline` (`402,698` params): `~1.66 MiB`
- **Sequential Execution & Cleanup:** `collect_v5_calibration.py` executes one workload at a time, calls `torch.cuda.empty_cache()` after each configuration, records `peak_allocated_mb` and `peak_reserved_mb`, and logs any OOM into `v5_skipped_configs.csv` without silent skipping.
- **Expected Peak Total GPU VRAM:** `~1.0–2.0 GiB` (including `~500–1,000 MiB` Windows WDDM desktop reservation), safely within `4,096 MiB`.
- **Expected Runtime (225 calibration configs, `~1,575` trials + `5 s` cooldowns):** `~11–21 minutes` (estimated from RTX 2050 V4.1/extended timings; depends on laptop thermal/power state).

## 6. Historical Integrity Confirmation
- **SHA-256 Check:** **108 / 108** historical files (`results/version_*`, `results/extended_workloads/`, `results/generalized/`, `results/rtx5060ti/`, `profiles/`, `reports/`) verified: **`changed = 0, missing = 0`**.

## 7. Remaining Blockers
- **High/Critical Blockers:** **None.**
- **Gate Result:** **`READY FOR CALIBRATION APPROVAL`** — waiting for your explicit approval before executing `python benchmarks/collect_v5_calibration.py`.
