# V5 Stage 4B — RTX 5060 Ti Readiness Report

**Final Gate Status:** **`READY FOR CALIBRATION APPROVAL`**  
**High-Priority Blockers Remaining:** **`0`** (F-01, F-02, and F-03 resolved and CPU-verified).  
**GPU Calibration Executed?** **No** (stopped at approval gate per instructions).

---

## 1. Live Hardware & Software Fingerprint (RTX 5060 Ti)

Recorded live in [V5_STAGE4B_RTX5060TI_ENVIRONMENT.md](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/reports/V5_STAGE4B_RTX5060TI_ENVIRONMENT.md) and [environment_fingerprint.json](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/results/v5/rtx5060ti/environment_fingerprint.json):

- **GPU:** `NVIDIA GeForce RTX 5060 Ti` (`CC 12.0`, `36` SMs, `17,102,864,384` B / `16311` MiB)
- **Driver / CUDA:** KMD `610.88`, CUDA UMD `13.3`, PyTorch CUDA Runtime `13.0`, cuDNN `92400`
- **Python / PyTorch / OS:** Python `3.12.10` (`C:\Users\admin\Desktop\CUDA-GPU-Environment\.venv\Scripts\python.exe`), PyTorch `2.14.1+cu130`, `Windows-11-10.0.26300-SP0`
- **Idle Telemetry:** `50 °C`, `0%` util, `1198 / 16311 MiB`, `29.23 W`, SM `2610 MHz`, Mem `14001 MHz`
- **Git Branch / Commit:** `refs/heads/main` / `f4717268db5169a8be4983fe6cde46a876ad89e9` (`git` CLI not in `PATH`)

---

## 2. Resolution Status of Stage 4A High-Priority Blockers (plus Hardening)

| ID | Severity | Status | Implementation Summary |
|---|---|---|---|
| **F-01** | High | **RESOLVED** | Created isolated [benchmarks/collect_v5_calibration.py](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/benchmarks/collect_v5_calibration.py) (`warmup=50`, `post_capture_warmup=3`, `trials=7`, `symmetric_no_clone`, 1 Hz `nvidia-smi` telemetry, `.in_progress/` staging → atomic `COMPLETE` promotion + `sha256_manifest.txt`, strict `D_fit`/`D_res`/`D_eval` disjointness, unique `observation_ids`, separate `normal_per_replay` / `graph_per_replay` / `graph_capture_setup` components, CPU `--dry-run` verified). |
| **F-02** | High | **RESOLVED** | Updated [engine/v5/v5_executor.py](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/engine/v5/v5_executor.py) with `OutputValidationEvidence`, `make_validation_key()`, `register_validation_evidence()`, and one-time `validate_graph_output()` (`rtol=1e-4, atol=1e-5`). Production `execute()` checks cached evidence in O(1) without repeating eager comparison; missing, invalid, or failed evidence rejects Graph execution and falls back to `Normal CUDA` with `GRAPH_OUTPUT_MISMATCH` (`output_validated=False`). |
| **F-03** | High | **RESOLVED** | Strengthened [engine/v5/calibration_manager.py](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/engine/v5/calibration_manager.py) `parse_v2_profile()` to require `provenance.raw_trials_sha256` matching `^[0-9a-fA-F]{64}$` (rejects missing, short, long, or non-hex values). |
| **F-04** | Medium | **RESOLVED** | Added `observation_ids` to `ResidualDistribution` and strict length + uniqueness enforcement in `calibration_manager.py`. |
| **F-05** | Medium | **RESOLVED** | Enforced `residual_batch_sizes ⊆ validated_batch_range` in `calibration_manager.py`. |
| **F-06** | Medium | **RESOLVED** | Added `quantile_method == "split_conformal"` and `quantile_level == 0.90` re-checks inside `uncertainty_estimator.py::estimate_interval()`. |
| **F-09** | Low | **RESOLVED** | Enforced non-empty `dtype` in `WorkloadDescriptor.__post_init__()`. |
| **F-10** | Low | **RESOLVED** | Expanded historical path deny-list to include `/version_3/`, `/version_4/`, `/version_4_1/`. |

---

## 3. Files Created & Modified

### Created
- `benchmarks/collect_v5_calibration.py` (F-01)
- `tests/v5/test_v5_stage4b_fixes.py` (19 new Stage 4B tests)
- `reports/V5_STAGE4B_RTX5060TI_ENVIRONMENT.md`
- `reports/V5_STAGE4B_RTX5060TI_READINESS.md` *(this report)*
- `results/v5/rtx5060ti/environment_fingerprint.json` + isolated subdirectories (`raw/`, `residuals/`, `manifests/`, `telemetry/`, `validation/`, `logs/`)

### Modified (strictly inside `engine/v5/` and `tests/v5/`)
- `engine/v5/contracts.py`
- `engine/v5/calibration_manager.py`
- `engine/v5/uncertainty_estimator.py`
- `engine/v5/v5_executor.py`
- `engine/v5/__init__.py`
- `tests/v5/helpers.py`
- `tests/v5/test_v5_executor.py`

*No existing legacy `engine/`, `models/`, `benchmarks/`, `tests/` (outside `tests/v5/`), `profiles/`, `results/` (V1–V4.1, A/B/C), `graphs/`, or historical reports were modified.*

---

## 4. Test Results

| Suite | Command | Passed | Failed | Skipped | Duration |
|---|---|---:|---:|---:|---:|
| V5 CPU-Only Suite (incl. F-01/F-02/F-03/F-04/F-05/F-06/F-10) | `python -m pytest tests/v5 -v` | **`79`** | **`0`** | **`0`** | `1.60 s` |
| Historical Cross-GPU Safety & Integrity Tests | `python -m unittest tests/test_cross_gpu_safety.py -v` | **`8`** | **`0`** | **`0`** | `0.037 s` |
| Collector Dry-Run (`exact_per_batch`) | `python benchmarks/collect_v5_calibration.py --mode exact_per_batch --dry-run` | **`DRY_RUN_VALIDATED`** | — | — | Zero CUDA init |

---

## 5. Revised Calibration Matrix & Statistical Justification

`N_MIN = 30` is **never lowered**, and repeated trials of one configuration (`7` trials) are **never** counted as `7` independent observations (each median over `7` alternating trials = `1` observation).

Two transparent modes are implemented in `benchmarks/collect_v5_calibration.py`:

### Recommended Mode: `exact_per_batch` (`405` configs, `2,835` raw trials)

Satisfies `N_MIN = 30` **strictly per exact `(architecture, batch_size, component)`** without pooling different batch sizes for exact anchors, **plus** a separate explicitly labeled `locally_pooled` group for intermediate batch interpolation:

| Partition | Scope (3 Baseline Archs: `mlp_baseline`, `cnn_baseline`, `transformer_baseline`) | Pooling Mode | Validated Range | Batch Sizes | Independent Obs / Group | Total Configs |
|---|---|---|---|---|---:|---:|
| `D_fit` | Exact anchor fitting (`N=100`) | `anchor` | — | `{1, 16, 64}` | point anchors only | **`9`** |
| `D_res` (`exact_b1`) | `10` replay counts × `3` independent rounds per arch | `exact_batch` | `[1, 1]` | `{1}` | **`30`** / arch & component | **`90`** |
| `D_res` (`exact_b16`) | `10` replay counts × `3` independent rounds per arch | `exact_batch` | `[16, 16]` | `{16}` | **`30`** / arch & component | **`90`** |
| `D_res` (`exact_b64`) | `10` replay counts × `3` independent rounds per arch | `exact_batch` | `[64, 64]` | `{64}` | **`30`** / arch & component | **`90`** |
| `D_res` (`interp_1_64`) | `6` interp batches × `5` replay counts per arch | `locally_pooled` | `[1, 64]` | `{2, 6, 8, 12, 24, 48}` | **`30`** / arch & component | **`90`** |
| `D_eval` | Strictly disjoint held-out evaluation | `eval_only` | — | `{4, 32, 128}` × `{1, 10, 100, 1000}` | eval only (`0` calibration) | **`36`** |
| **Total** | — | — | — | — | **`12` groups × `30` × `3` comps** | **`405`** (`2,835` trials) |

*Alternative lightweight mode (`pooled_interp`):* `225` configs (`1,575` raw trials) — honestly labels anchor-batch residuals as `locally_pooled` across `[1, 64]` rather than exact-batch.

**Statistical note on `exact_per_batch` independence:** Each exact-batch group comprises `3` separate model-instantiation rounds × `10` distinct replay counts (`1, 5, 10, 15, 20, 30, 50, 100, 300, 1000`), all executed in a disjoint `D_res` pass after freezing `D_fit`. Residual pooling never crosses hardware devices, workload families, model signatures, architecture variants, or measurement components. Extrapolated `B=128` has `0` calibration residuals → always `LOW` confidence.

---

## 6. Estimated Runtime & VRAM *(ESTIMATES ONLY — NOT MEASURED)*

*Assumptions:* Scaled from the observed RTX 5060 Ti Comparison B run (`156` configs × `7` trials = `230 s` ≈ `1.47 s/config` at `warmup=30`), adjusted upward for `warmup=50` + `5 s` cooldowns between partitions (`~1.6–2.2 s/config` estimated on RTX 5060 Ti).

| Mode | Total Configs | Raw Trials | Est. RTX 5060 Ti Runtime | Est. Peak Total GPU VRAM | Safety Limit |
|---|---:|---:|---:|---:|---|
| **`exact_per_batch` (recommended)** | `405` | `2,835` | **`~11–15 min`** (est.) | **`~1.2–2.0 GiB`** | `16,311 MiB` (`< 13%` VRAM) |
| `pooled_interp` (alternative) | `225` | `1,575` | **`~6–9 min`** (est.) | **`~1.2–2.0 GiB`** | `16,311 MiB` (`< 13%` VRAM) |

---

## 7. Historical Integrity & Remaining Non-Blocking Notes

- **Historical A/B/C & V1–V4.1 artifacts modified:** **No.** (`tests/test_cross_gpu_safety.py`: `8/8 OK`, including historical raw-trial metric verification.)
- **RTX 2050 directories touched:** **No.** All Stage 4B artifacts reside strictly under `results/v5/rtx5060ti/`.
- **Non-blocking notes carried forward:**
  1. `F-07` (`Medium`): Residual group lookup in `latency_predictor.py` still uses structured string prefix matching (`{fam}:{sig}:{var}:...`); safe with current strict collector output.
  2. `F-08` (`Medium`): Single-call `replay_once()` clones static output while batched `run_n()`/`replay_n()` follow `symmetric_no_clone`.
  3. Notice `collect_v5_calibration.py` currently evaluates `D_eval` raw timings for archiving without running the V5 decision engine; a separate Stage 4C evaluation script will load the frozen `v5_calibration_v2.json` and evaluate `D_eval` cleanly after collection!

---

## Stop Gate

**`READY FOR CALIBRATION APPROVAL`**  
Awaiting your explicit approval to execute `benchmarks/collect_v5_calibration.py` on the RTX 5060 Ti (please specify `--mode exact_per_batch` or `--mode pooled_interp`).
