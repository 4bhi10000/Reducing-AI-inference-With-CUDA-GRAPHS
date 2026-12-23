# V5 Stage 4C-3 — RTX 2050 Held-Out `D_eval` Evaluation Report

**Status:** **`COMPLETE`** (`36 / 36` configurations executed, `0` failures/OOMs, `0` harmful Graph selections)  
**Evaluation Window (UTC):** `2026-12-20T16:55:11.853628+00:00` → `2026-12-20T17:00:50.974297+00:00` (~339 s GPU phase)  
**Target Hardware:** `NVIDIA GeForce RTX 2050` (`cc=8.6`, `4096 MiB` VRAM, Driver `581.29`, CUDA `13.0`, PyTorch `2.14.1+cu130`, `EXACT_NATIVE`)  
**Script:** `benchmarks/evaluate_v5_deval.py`  
**Frozen Profile (read-only):** `profiles/rtx2050/v5_calibration_v2.json` (`SHA-256`: `EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3`)  
**Output Directory:** `results/v5/rtx2050/evaluation/`  

---

## 1. Provenance & Integrity Verification

- **Frozen Profile SHA-256 (before & after):** `EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3` (**unchanged: `True`**)
- **Locked Decisions Before Timing:** All `36` V5 decisions (`v5_exec.plan(...)`) were locked and written to `results/v5/rtx2050/evaluation/v5_deval_decisions_locked.json` prior to any `D_eval` GPU timing (`0 / 36` runtime fallbacks; `100%` agreement between locked and executed strategies).
- **Evaluation Manifest (`results/v5/rtx2050/evaluation/sha256_manifest.txt`):** All output files verified (`0` mismatches).
- **Original RTX 2050 Calibration (`results/v5/rtx2050/sha256_manifest.txt`):** `9 / 9` files verified unchanged.
- **RTX 5060 Ti Artifacts:** `18 / 18` entries verified unchanged.
- **Historical V1–V4.1 & A/B/C Baseline:** `108 / 108` files verified unchanged.
- **`D_eval` Calibration Leakage:** `0` (`D_eval` measurements were not used to modify predictions or residual distributions).

---

## 2. Evaluation Matrix & Protocol

- **Matrix:** `3` architectures (`mlp_baseline`, `cnn_baseline`, `transformer_baseline`) × `3` unseen batch sizes (`4, 32, 128`) × `4` repetition counts (`1, 10, 100, 1000`) = **`36` configurations**.
- **Trials:** `7` alternating (`normal->graph` / `graph->normal`) trials per configuration = **`252` raw trials** (`v5_deval_raw_trials.csv`).
- **Measurement Semantics:** `warmup = 50`, `post_capture_warmup = 3`, `symmetric_no_clone`. End-to-end Graph cost = `capture_time_ms + graph_cached_wall_ms`.

---

## 3. Headline Metrics (All 36 `D_eval` Configurations)

| Metric | Value | Notes |
|---|---:|---|
| Completed / Failed Configs | **36 / 0** | `252` raw trials (`7` per config) |
| **Decision Accuracy** | **26 / 36 (72.22%)** | `9` correct Graph + `17` correct Normal |
| **Correct Graph Decisions** | **9** | All `9` Graph selections genuinely faster |
| **Correct Normal Decisions** | **17** | `9` `HIGH` + `8` `LOW` |
| **Harmful Graph Selections** | **0 (0.00%)** | `0` overall, `0` among `HIGH` confidence |
| **Conservative Normal Selections** | **10 (27.78%)** | `6` `HIGH` (safety gate) + `4` `LOW` (`B=128` extrapolation) |
| Effectively Tied (`<1%` diff) | **2** | Both at `B=128, N=1000` (`cnn_baseline`, `transformer_baseline`) |
| Graph Selection Rate | **9 / 36 (25.00%)** | Actual Graph win rate: `19 / 36 (52.78%)` |
| Normal Fallback / Selection Rate | **27 / 36 (75.00%)** | `15` `HIGH` + `12` `LOW` |
| **Total Regret** | **1309.8393 ms** | `781.4997 ms` on `HIGH` + `528.3396 ms` on `LOW` |
| **Mean Regret** | **36.3844 ms** | `32.5625 ms` (`HIGH`), `44.0283 ms` (`LOW`) |
| **Maximum Regret** | **638.8130 ms** | `cnn_baseline`, `B=32, N=1000` (`HIGH` safety gate) |
| **Normal CUDA Interval Coverage** | **10 / 36 (27.78%)** | `10 / 24 (41.67%)` on `HIGH` (`0 / 12` on `LOW` where intervals are invalid) |
| **Graph E2E Interval Coverage** | **23 / 36 (63.89%)** | `23 / 24 (95.83%)` on `HIGH` (`0 / 12` on `LOW`) |
| **Joint Interval Coverage** | **10 / 36 (27.78%)** | `10 / 24 (41.67%)` on `HIGH` (`0 / 12` on `LOW`) |
| **Confidence Breakdown** | **24 `HIGH`, 0 `MEDIUM`, 12 `LOW`** | `B ∈ {4, 32}` → `HIGH`; `B = 128` → `LOW` |

---

## 4. Breakdowns

### 4.1 By Architecture

| Architecture | Configs | Correct (%) | Correct G / N | Harmful G | Conservative N | Graph Sel % | Actual G Win % | Total Regret (ms) | Mean (ms) | Max (ms) | Normal / Graph / Joint Cov % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mlp_baseline` | 12 | 7 (58.33%) | 4 / 3 | 0 | 5 | 33.33% | 75.00% | 532.5818 | 44.3818 | 479.1864 | 41.67% / 66.67% / 41.67% |
| `cnn_baseline` | 12 | 8 (66.67%) | 2 / 6 | 0 | 4 | 16.67% | 50.00% | 692.9415 | 57.7451 | 638.8130 | 8.33% / 58.33% / 8.33% |
| `transformer_baseline` | 12 | 11 (91.67%) | 3 / 8 | 0 | 1 | 25.00% | 33.33% | 84.3160 | 7.0263 | 84.3160 | 33.33% / 66.67% / 33.33% |

### 4.2 By Batch Size

| Batch Size | Regime | Configs | Correct (%) | Correct G / N | Harmful G | Conservative N | Graph Sel % | Actual G Win % | Total Regret (ms) | Mean (ms) | Max (ms) | Normal / Graph / Joint Cov % | Conf |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **4** | `interpolated_batch` | 12 | 10 (83.33%) | 7 / 3 | 0 | 2 | 58.33% | 75.00% | 8.1891 | 0.6824 | 7.5271 | 50.00% / 91.67% / 50.00% | 12 `HIGH` |
| **32** | `interpolated_batch` | 12 | 8 (66.67%) | 2 / 6 | 0 | 4 | 16.67% | 50.00% | 773.3106 | 64.4425 | 638.8130 | 33.33% / 100.00% / 33.33% | 12 `HIGH` |
| **128** | `extrapolated_batch` | 12 | 8 (66.67%) | 0 / 8 | 0 | 4 | 0.00% | 33.33% | 528.3396 | 44.0283 | 479.1864 | 0.00% / 0.00% / 0.00% | 12 `LOW` |

### 4.3 By Replay Count

| `N` | Configs | Correct (%) | Correct G / N | Harmful G | Conservative N | Total Regret (ms) | Mean (ms) | Max (ms) | Normal / Graph / Joint Cov % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | 9 | 9 (100.00%) | 0 / 9 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 33.33% / 66.67% / 33.33% |
| **10** | 9 | 5 (55.56%) | 1 / 4 | 0 | 4 | 14.8762 | 1.6529 | 7.5271 | 22.22% / 66.67% / 22.22% |
| **100** | 9 | 7 (77.78%) | 4 / 3 | 0 | 2 | 90.2520 | 10.0280 | 46.0463 | 22.22% / 55.56% / 22.22% |
| **1000** | 9 | 5 (55.56%) | 4 / 1 | 0 | 4 | 1204.7111 | 133.8568 | 638.8130 | 33.33% / 66.67% / 33.33% |

### 4.4 By Confidence Level

| Confidence | Configs | Correct (%) | Correct G / N | Harmful G | Conservative N | Graph Sel % | Actual G Win % | Total Regret (ms) | Normal / Graph / Joint Cov % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **HIGH** | 24 | 18 (75.00%) | 9 / 9 | 0 | 6 | 37.50% | 62.50% | 781.4997 | 41.67% / 95.83% / 41.67% |
| **LOW** | 12 | 8 (66.67%) | 0 / 8 | 0 | 4 | 0.00% | 33.33% | 528.3396 | 0.00% / 0.00% / 0.00% |

---

## 5. Output Validation Evidence (`validation_evidence.json`)

Controlled one-time `eager_vs_graph_assert_close` (`rtol=1e-4, atol=1e-5`) via `V5AdaptiveExecutor.validate_graph_output()` passed for all **`9 / 9`** `(variant_name, batch_size)` pairs:
- `mlp_baseline:b4, b32, b128`: `passed = True`, `max_abs_diff = 0.0`, `max_rel_diff = 0.0`
- `cnn_baseline:b4, b32, b128`: `passed = True`, `max_abs_diff = 0.0`, `max_rel_diff = 0.0`
- `transformer_baseline:b4, b32, b128`: `passed = True`, `max_abs_diff = 0.0`, `max_rel_diff = 0.0`

---

## 6. GPU Telemetry (`results/v5/rtx2050/evaluation/gpu_telemetry_1hz.csv`, 282 samples)

| Metric | Min | Max | Mean |
|---|---:|---:|---:|
| Temperature (°C) | 54.0 | 66.0 | 58.32 |
| GPU Utilization (%) | 2.0 | 100.0 | 85.22 |
| System GPU Memory Used (MiB) | 413.0 | 1230.0 | 1066.42 |
| Power Draw (W) | 5.05 | 48.78 | 22.75 |
| SM Clock (MHz) | 210.0 | 1702.0 | 1350.86 |
| Memory Clock (MHz) | 405.0 | 7001.0 | 5530.12 |

---

## 7. Stop Gate

Stage 4C-3 is **complete and verified**. Per instructions, Stage 4C-4 and Stage 4C-5 have **not** been started, and no RTX 5060 Ti comparison has been performed.
