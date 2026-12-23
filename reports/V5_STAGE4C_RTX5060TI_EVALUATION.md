# V5 Stage 4C-3 — RTX 5060 Ti Held-Out `D_eval` Evaluation Report

**Status:** COMPLETE (`36/36` configurations executed, `0` failures/OOMs, frozen profile unchanged)  
**Evaluation Window (UTC):** `2026-12-20T04:24:49.343630+00:00` → `2026-12-20T04:25:35.268834+00:00` (~46 s GPU phase; 48 s total script runtime)  
**Target Hardware:** `NVIDIA GeForce RTX 5060 Ti` (`cc=12.0`, `16,311 MiB` VRAM, PyTorch `2.14.1+cu130`, CUDA runtime `13.0`, `EXACT_NATIVE`)  
**Script:** `scratch/run_stage4c3_deval.py`  
**Output Directory:** `results/v5/rtx5060ti/evaluation/`

---

## 1. Provenance & Integrity Checksums

| Artifact | Path | SHA-256 |
|---|---|---|
| Frozen V5 Profile (read-only) | `profiles/rtx5060ti/v5_calibration_v2.json` | `22280D5B800A9701532285C35BCDDC633D9F11CEC44D3E23E36A2D243132DDB5` |
| Frozen Profile Status After Run | `profiles/rtx5060ti/v5_calibration_v2.json` | **Unchanged (`true`)** |
| Stage 4C-1 Calibration Raw Trials | `results/v5/rtx5060ti/raw/v5_raw_trials.csv` | `33E3F3903035111F528526614AA23AD7762473A00F772B304B3D917CB4F8C0EE` |
| Stage 4C-1 Collector Profile | `results/v5/rtx5060ti/v5_calibration_v2.json` | `0755D8652FC887BC68E44FF450B7253D0835B38D26C37EE59674F16E8E3383D7` |
| Locked `D_eval` Manifest (36 configs) | `results/v5/rtx5060ti/evaluation/d_eval_manifest.json` | `DCD4B1B4F59D63D72EBACC3A3092072150E3AD02BCC2C46902CA7076CCC35351` |
| Locked Decisions (pre-timing) | `results/v5/rtx5060ti/evaluation/v5_deval_decisions_locked.json` | `879EBDC0A037FCBD0BDE507739A763E4D6E0FA3F62628F9741604607291C4292` |
| Evaluation Summary | `results/v5/rtx5060ti/evaluation/evaluation_summary.json` | `D7846763525A4D55BFC07175DB72130658CBAD5B59E1BE12A722F8C02196A2F6` |
| Per-Config Results CSV (36 rows) | `results/v5/rtx5060ti/evaluation/v5_deval_results.csv` | `DE47208BA005867E6929DAB018924BF2362E8E200DFA1C356A1F72D09E785212` |
| Raw Evaluation Trials CSV (252 rows) | `results/v5/rtx5060ti/evaluation/v5_deval_raw_trials.csv` | `F9F349C69BF11F65F28B3B9360B513740D01977CDED3CAD32DC98015B1C81A98` |
| Output Validation Evidence (9 pairs) | `results/v5/rtx5060ti/evaluation/validation_evidence.json` | `A0971C7E4BF0CA43A9811B7A62118247D285FC253A639BF81219F67488511C68` |
| Telemetry CSV (43 samples, ~1 Hz) | `results/v5/rtx5060ti/evaluation/gpu_telemetry_1hz.csv` | `4C78B1C12888EC04133A9F643098E4A083549A24F9CC37472718603F401FD467` |
| Failures JSON | `results/v5/rtx5060ti/evaluation/failures.json` | `4F53CDA18C2BAA0C0354BB5F9A3ECBE5ED12AB4D8E11BA873C2F11161202B945` |

All `8/8` entries in `results/v5/rtx5060ti/evaluation/sha256_manifest.txt` and all `6/6` entries in `results/v5/rtx5060ti/manifests/sha256_manifest.txt` were independently re-verified via Python `hashlib`. Legacy profiles remain unchanged:
- `profiles/rtx2050/extended_anchors.json`: `7427F0D7BFBC6CE160C5586DF9EFA8CEA51F573EAA6AD8B753DCBA14F6BF068D`
- `profiles/rtx2050/extended_anchors.csv`: `E6E47DB912B9A5767ACE2D5216C762344EA600A555A44E97AE5ECB4C417CDCEE`
- `profiles/rtx2050/extended_anchors_v1.json`: `40FE79EF65B15638515DC28B0BA05ECC097CF589F217E158717B63F65EEF6F85`
- `profiles/rtx5060ti/extended_anchors.json`: `995A662038CC602D934CABECB804D5CF7F2247FB80C9E77E2BF832E01D1723F0`

---

## 2. Evaluation Protocol & Precondition Verification

1. **Frozen Profile Read-Only Check:** Stage 4C-1 `status.json` verified `COMPLETE` (`405` configs). Frozen profile matched `profiles/rtx5060ti/v5_calibration_v2.sha256.txt` before execution and remained bit-for-bit identical afterward.
2. **Decision Lock Before Timing:** All `36` V5 decisions (`v5_exec.plan(...)`) were generated and written to `v5_deval_decisions_locked.json` **before** any `D_eval` GPU timing executed. Zero mismatches occurred between locked decisions, selected strategies, and executed strategies (`0/36` runtime fallbacks).
3. **Matrix:** Exact held-out `D_eval` manifest — 3 architectures (`mlp_baseline`, `cnn_baseline`, `transformer_baseline`) × 3 unseen batch sizes (`4`, `32`, `128`) × 4 replay counts (`1`, `10`, `100`, `1000`) = **36 configurations**.
4. **Measurement Semantics:** `symmetric_no_clone`, `warmup=50`, `post_capture_warmup=3`, `trials=7` alternating (`normal->graph` / `graph->normal`) = **252 raw evaluation trials**. End-to-end CUDA Graph cost is `capture_time_ms + graph_cached_wall_ms`.
5. **Regret & Tie Definitions:**
   - `oracle_ms = min(actual_normal_ms, actual_graph_e2e_ms)`
   - `regret_ms = max(0.0, selected_cost_ms - oracle_ms)` (same end-to-end wall-clock convention for both strategies)
   - `effectively_tied`: relative difference `|actual_normal_ms - actual_graph_e2e_ms| / actual_normal_ms < 1.0%`
6. **Output Validation Evidence:** One-time controlled `eager_vs_graph_assert_close` (`rtol=1e-4, atol=1e-5`) passed for all **`9/9`** `(variant_name, batch_size)` pairs (`max_abs_diff = 0.0`, `max_rel_diff = 0.0`).
7. **Execution Status:** `36/36` completed, `0` failed, `0` OOMs, `0` unsupported, `0` runtime fallbacks.

---

## 3. Headline Results (All 36 `D_eval` Configurations)

| Metric | Value | Notes |
|---|---:|---|
| Completed / Failed Configs | **36 / 0** | `252` raw trials (`7` per config) |
| **Harmful Graph Selections** | **0 (0.00%)** | Primary safety objective met |
| **Confident Graph Harmful (`HIGH`)** | **0 (0.00%)** | Out of `24` `HIGH` configs / `10` Graph selections |
| Decision Accuracy | **24 / 36 (66.67%)** | `10` correct Graph + `14` correct Normal |
| Correct Graph Speedup Range | **2.436× – 6.571×** | All `10` Graph selections genuinely faster |
| Correct Normal Speedup Range | **0.116× – 0.956×** | All `14` correctly avoided Graph |
| Conservative Normal Selections | **12 (33.33%)** | `6` `HIGH` (safety gate) + `6` `LOW` (`B=128` extrapolation) |
| Effectively Tied (`<1%` diff) | **1** | `mlp_baseline B=32, N=10` (`0.183%` diff, `0.0028 ms` regret) |
| Graph Selection Rate | **10 / 36 (27.78%)** | Actual Graph-win rate: `22 / 36 (61.11%)` |
| Normal Fallback / Selection Rate | **26 / 36 (72.22%)** | `14` `HIGH` + `12` `LOW` (`0` `MEDIUM`) |
| **Total Regret** | **217.3509 ms** | `175.2174 ms` (`80.6%`) `LOW` extrapolation + `42.1335 ms` (`19.4%`) `HIGH` safety gate |
| Mean Regret | **6.0375 ms** | `1.7556 ms` on `HIGH`, `14.6014 ms` on `LOW` |
| Max Regret | **59.4553 ms** | `mlp_baseline B=128, N=1000` (`LOW`, `BATCH_EXTRAPOLATED`) |
| Confidence Distribution | **24 `HIGH`, 0 `MEDIUM`, 12 `LOW`** | `B ∈ {4, 32}` → `HIGH`; `B = 128` → `LOW` |

> **Key Takeaway:** V5 eliminated harmful CUDA Graph selections completely (`0/36` harmful, `0/24` confident harmful) on unseen batch sizes by trading recall under uncertainty. Over four-fifths (`80.6%`) of total regret arose intentionally from refusing to extrapolate beyond the validated `[1, 64]` batch range (`B=128`).

---

## 4. Breakdown Analyses

### 4.1 By Architecture Variant

| Architecture | Configs | Correct (%) | Correct G / N | Harmful G | Conservative N | Graph Sel % | Actual G Win % | Normal Rate % | Total Regret (ms) | Mean (ms) | Max (ms) | Conf (H/L) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlp_baseline` | 12 | 7 (58.33%) | 2 / 5 | 0 | 5 | 16.67% | 58.33% | 83.33% | 82.6377 | 6.8865 | 59.4553 | 8 / 4 |
| `cnn_baseline` | 12 | 8 (66.67%) | 3 / 5 | 0 | 4 | 25.00% | 58.33% | 75.00% | 80.9203 | 6.7434 | 55.8276 | 8 / 4 |
| `transformer_baseline` | 12 | 9 (75.00%) | 5 / 4 | 0 | 3 | 41.67% | 66.67% | 58.33% | 53.7929 | 4.4827 | 49.3625 | 8 / 4 |

`transformer_baseline` had the highest Graph selection rate (`41.67%`) and lowest regret (`53.79 ms`) because its larger per-replay launch/kernel profile produces tighter relative conformal intervals (`interp_1_64`) and clearer separation between `T_n^-` and `T_g^+`.

### 4.2 By Batch Size

| Batch Size | Regime | Configs | Correct (%) | Correct G / N | Harmful G | Conservative N | Graph Sel % | Actual G Win % | Total Regret (ms) | Mean (ms) | Max (ms) | Conf |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **4** | `interpolated_batch` | 12 | 10 (83.33%) | 6 / 4 | 0 | 2 | 50.00% | 66.67% | 9.3566 | 0.7797 | 8.6531 | 12 `HIGH` |
| **32** | `interpolated_batch` | 12 | 8 (66.67%) | 4 / 4 | 0 | 4 | 33.33% | 66.67% | 32.7769 | 2.7314 | 21.6533 | 12 `HIGH` |
| **128** | `extrapolated_batch` | 12 | 6 (50.00%) | 0 / 6 | 0 | 6 | 0.00% | 50.00% | 175.2174 | 14.6014 | 59.4553 | 12 `LOW` |

### 4.3 By Replay Count (`N`)

**All 36 Configs:**

| `N` | Configs | Correct (%) | Correct G / N | Harmful G | Conservative N | Graph Sel % | Actual G Win % | Total Regret (ms) | Mean (ms) | Max (ms) | Conf (H/L) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 9 | 9 (100.00%) | 0 / 9 | 0 | 0 | 0.00% | 0.00% | 0.0000 | 0.0000 | 0.0000 | 6 / 3 |
| **10** | 9 | 6 (66.67%) | 1 / 5 | 0 | 3 | 11.11% | 44.44% | 2.4601 | 0.2733 | 1.7538 | 6 / 3 |
| **100** | 9 | 3 (33.33%) | 3 / 0 | 0 | 6 | 33.33% | 100.00% | 50.2454 | 5.5828 | 21.6533 | 6 / 3 |
| **1000** | 9 | 6 (66.67%) | 6 / 0 | 0 | 3 | 66.67% | 100.00% | 164.6454 | 18.2939 | 59.4553 | 6 / 3 |

**In-Range `HIGH` Only (`B ∈ {4, 32}`, `24` Configs):**

| `N` | Configs | Correct (%) | Harmful G | Conservative N | Total Regret (ms) |
|---:|---:|---:|---:|---:|---:|
| **1** | 6 | 6 (100.0%) | 0 | 0 | 0.0000 |
| **10** | 6 | 3 (50.0%) | 0 | 3 | 2.4601 |
| **100** | 6 | 3 (50.0%) | 0 | 3 | 39.6734 |
| **1000** | 6 | 6 (100.0%) | 0 | 0 | 0.0000 |

### 4.4 By Confidence Level

| Confidence | Configs | Correct (%) | Correct G / N | Harmful G | Conservative N | Graph Sel % | Actual G Win % | Normal Rate % | Total Regret (ms) | Mean (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HIGH` | 24 | 18 (75.00%) | 10 / 8 | 0 | 6 | 41.67% | 66.67% | 58.33% | 42.1335 | 1.7556 | 21.6533 |
| `LOW` | 12 | 6 (50.00%) | 0 / 6 | 0 | 6 | 0.00% | 50.00% | 100.00% | 175.2174 | 14.6014 | 59.4553 |

---

## 5. Harmful & Conservative Decision Investigations

### 5.1 Harmful Decisions (`0` total)
No harmful CUDA Graph selections occurred anywhere in `D_eval` (`0/36` overall, `0/10` Graph selections, `0/24` `HIGH` configs).

### 5.2 Conservative `HIGH` Decisions (`6` configs, `42.1335 ms`, `19.4%` of total regret)

| Variant | `B` | `N` | Reason Code | `T_n^-` (ms) | `T_g^+` (ms) | `M` (ms) | Gap `(T_g^+ + M) - T_n^-` | Actual N (ms) | Actual G E2E (ms) | Speedup | Regret (ms) | Tied? |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `cnn_baseline` | 4 | 10 | `NORMAL_BELOW_SAFETY_MARGIN` | 3.637 | 6.732 | 0.182 | +3.278 | 3.610 | 2.907 | 1.242× | 0.7035 | No |
| `cnn_baseline` | 32 | 100 | `NORMAL_BELOW_SAFETY_MARGIN` | 23.408 | 25.380 | 1.170 | +3.143 | 36.871 | 15.217 | 2.423× | 21.6533 | No |
| `mlp_baseline` | 4 | 100 | `NORMAL_BELOW_SAFETY_MARGIN` | 8.750 | 8.611 | 0.438 | +0.299 | 11.774 | 3.121 | 3.773× | 8.6531 | No |
| `mlp_baseline` | 32 | 10 | `NORMAL_COST_FASTER` | 0.980 | 4.265 | 0.049 | +3.334 | 1.533 | 1.530 | 1.002× | 0.0028 | **Yes (`0.183%`)** |
| `mlp_baseline` | 32 | 100 | `NORMAL_BELOW_SAFETY_MARGIN` | 9.801 | 9.515 | 0.490 | +0.204 | 14.473 | 5.106 | 2.835× | 9.3670 | No |
| `transformer_baseline` | 32 | 10 | `NORMAL_BELOW_SAFETY_MARGIN` | 5.408 | 7.745 | 0.270 | +2.608 | 6.942 | 5.188 | 1.338× | 1.7538 | No |

Notable findings:
- **Near-miss safety margin rejections:** At `N=100`, both `mlp_baseline B=4` (gap `+0.299 ms`, actual `3.773×`) and `mlp_baseline B=32` (gap `+0.204 ms`, actual `2.835×`) already had `T_g^+ < T_n^-` and were rejected solely by the `5%` margin `M` (`0.438 ms` and `0.490 ms`).
- **Effectively tied case:** `mlp_baseline B=32, N=10` had `actN = 1.5332 ms` vs `actG = 1.5304 ms` (`0.183%` difference, `0.0028 ms` regret); excluding this tie leaves `5` substantive conservative `HIGH` decisions (`42.1307 ms`).
- **Root cause of conservatism at `N ∈ {10, 100}`:** The `locally_pooled` conformal expansion factors (`interp_1_64`) are wide because residuals across `N ∈ {1, …, 1000}` and `B ∈ {2, 6, 8, 12, 24, 48}` are evaluated against a single `D_fit` anchor at `N=100`.

### 5.3 Conservative `LOW` Extrapolation Fallbacks (`6` configs, `175.2174 ms`, `80.6%` of total regret)

All `12` `B=128` configs were correctly flagged `extrapolated_batch` / `LOW` / `BATCH_EXTRAPOLATED` (blocking reasons: `BATCH_EXTRAPOLATED|INSUFFICIENT_CALIBRATION`). At `N ∈ {1, 10}`, Normal CUDA actually won `6/6` (`0.124×–0.794×`). At `N ∈ {100, 1000}`, Graph modestly won all `6/6`:

| Variant | `B` | `N` | Actual N (ms) | Actual G E2E (ms) | Speedup | Regret (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `cnn_baseline` | 128 | 100 | 45.413 | 42.678 | 1.064× | 2.7359 |
| `cnn_baseline` | 128 | 1000 | 462.297 | 406.469 | 1.137× | 55.8276 |
| `mlp_baseline` | 128 | 100 | 12.660 | 7.500 | 1.688× | 5.1595 |
| `mlp_baseline` | 128 | 1000 | 125.038 | 65.583 | 1.907× | 59.4553 |
| `transformer_baseline` | 128 | 100 | 84.050 | 81.374 | 1.033× | 2.6766 |
| `transformer_baseline` | 128 | 1000 | 840.707 | 791.345 | 1.062× | 49.3625 |

---

## 6. Empirical Prediction Interval Coverage (`HIGH`, `B ∈ {4, 32}`)

| Component | Hits / `24` | Coverage | Notes |
|---|---:|---:|---|
| Normal CUDA Total Cost `[T_n^-, T_n^+]` | **19 / 24** | **79.2%** | Below 90% nominal target; all 5 misses occurred at `B=4` |
| CUDA Graph E2E Total Cost `[T_g^-, T_g^+]` | **24 / 24** | **100.0%** | Conservative setup + replay intervals |
| Joint Simultaneous Coverage | **19 / 24** | **79.2%** | Above Bonferroni `70%` bound (small sample `n=24`) |

Normal CUDA interval misses (all `B=4`, `locally_pooled`):
- `cnn_baseline B=4, N=10`: `actN = 3.610 ms` vs `[3.637, 12.697] ms` (actual slightly faster than lower bound)
- `cnn_baseline B=4, N=1000`: `actN = 342.810 ms` vs `[363.663, 1269.749] ms` (actual faster than lower bound)
- `mlp_baseline B=4, N=1`: `actN = 0.363 ms` vs `[0.088, 0.222] ms` (actual slower than upper bound)
- `transformer_baseline B=4, N=100`: `actN = 70.909 ms` vs `[72.126, 134.321] ms` (actual slightly faster than lower bound)
- `transformer_baseline B=4, N=1000`: `actN = 704.193 ms` vs `[721.257, 1343.215] ms` (actual slightly faster than lower bound)

**Scientific Interpretation:** This empirically confirms the limitation documented in `reports/V5_DESIGN.md` and `reports/V5_DECISION_RECORD.md`: **locally pooled batch-range conformal calibration does not guarantee 90% marginal coverage at every intermediate batch size** (here `B=4` exhibits minor linear-interpolation mismatch against `B ∈ {1, 16}`).

---

## 7. Telemetry & Failed/OOM Configurations

- **Failures / OOMs:** `0` (`failures.json` is `[]`).
- **GPU Telemetry (`gpu_telemetry_1hz.csv`, `43` samples at ~1 Hz):**
  - Temperature: `48.0 °C` min / `60.4 °C` mean / `71.0 °C` max
  - GPU Utilization: `62.9%` mean / `100.0%` max
  - System-wide VRAM (`nvidia-smi memory.used`): `1,179.0 MiB` min / `1,470.0 MiB` max
  - Power Draw: `108.7 W` mean / `180.98 W` max
  - Clocks: SM `2,610–2,812 MHz`; Memory `13,801–14,001 MHz`
- **Telemetry Limitation:** `gpu_telemetry_1hz.csv` records system-wide `nvidia-smi` memory usage rather than per-config PyTorch allocator peaks (`torch.cuda.max_memory_allocated` / `max_memory_reserved`), which were not logged by `run_stage4c3_deval.py`.

---

## 8. Data Leakage & Separation Verification

- **Observation ID Disjointness (`results/v5/rtx5060ti/raw/v5_raw_trials.csv`):**
  - `D_fit` unique `observation_id`s: `9`
  - `D_res` unique `observation_id`s: `360`
  - `D_eval` unique `observation_id`s: `36`
  - Pairwise `observation_id` overlaps: **`D_fit ∩ D_res = 0`**, **`D_fit ∩ D_eval = 0`**, **`D_res ∩ D_eval = 0`**.
- **Configuration Tuple Disjointness `(variant_name, batch_size, expected_replays)`:**
  - `D_fit ∩ D_eval = 0`
  - `D_res ∩ D_eval = 0`
  - `D_eval_manifest == D_eval_executed` (`True`, exact `36/36` match).
  - Note for completeness: `D_fit` and `D_res` share `9` `(variant, batch ∈ {1,16,64}, N=100)` tuples by design because `D_res` exact-batch collects 3 independent model-instantiation rounds (`r1–r3`) distinct from `D_fit` (`r0`).
- **Frozen Profile Provenance Confirmed:** `d_eval_excluded_config_count: 36`, `d_eval_excluded_trial_count: 252`, `d_eval_batches_excluded: [4, 32, 128]`. No historical A/B/C results entered `profiles/rtx5060ti/v5_calibration_v2.json`.
- **Pre-Timing Lock:** All `36` decisions were locked in `v5_deval_decisions_locked.json` before any `D_eval` measurement ran (`0` mismatches with executed strategies).

---

## 9. Summary & Stage Gate

V5 Stage 4C-3 completed cleanly on the RTX 5060 Ti with **`0/36` harmful Graph selections**, **`0/24` confident harmful selections**, **`10/10` Graph selections genuinely faster (`2.436×–6.571×`)**, **`100%` accuracy at `HIGH` `N=1` and `N=1000`**, and **`80.6%` of regret attributable to deliberate `B=128` extrapolation fallback**. The frozen profile (`profiles/rtx5060ti/v5_calibration_v2.json`) was **not modified** and remains intact for reproducibility.

**Stopped per protocol.** Awaiting user direction before any profile changes, Stage 4D (RTX 2050 V5 calibration), or follow-up analysis.
