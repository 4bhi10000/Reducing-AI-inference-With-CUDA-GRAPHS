# Cross-GPU Validation Report: RTX 2050 (A) vs RTX 5060 Ti (C)

> **Scope Note:** This report compares **Comparison A** (RTX 2050 locally calibrated selector on RTX 2050, historical read-only data) and **Comparison C** (RTX 5060 Ti locally calibrated selector on RTX 5060 Ti).  
> **Comparison B** (RTX 2050 calibrated selector transferred to RTX 5060 Ti without recalibration) has **not been executed** because historical RTX 2050 CSVs do not persist the exact `AnchorPoint` calibration inputs needed to reconstruct `profiles/rtx2050/extended_anchors.json` without fabrication. No cross-GPU transfer success is claimed.

---

## 1. Generalized Suite: Comparison A vs Comparison C (Recalculated from Raw Trials)

| Comparison | Workload | Configs | Accuracy | Harmful | Conservative | Graph Freq | Total Regret (ms) | Mean Regret (ms) | Peak Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: RTX 2050 -> RTX 2050** | MLP | 16 | **100.0%** | 0 | 0 | 75.0% | 0.0000 | 0.0000 | 10.04x |
| **C: RTX 5060 Ti -> RTX 5060 Ti** | MLP | 16 | **100.0%** | 0 | 0 | 50.0% | 0.0000 | 0.0000 | 4.83x |
| **A: RTX 2050 -> RTX 2050** | CNN | 16 | **93.8%** | 0 | 1 | 37.5% | 12.7520 | 0.7970 | 11.41x |
| **C: RTX 5060 Ti -> RTX 5060 Ti** | CNN | 16 | **87.5%** | 1 | 1 | 50.0% | 21.7754 | 1.3610 | 7.01x |
| **A: RTX 2050 -> RTX 2050** | Transformer | 16 | **87.5%** | 0 | 2 | 37.5% | 234.2183 | 14.6386 | 12.30x |
| **C: RTX 5060 Ti -> RTX 5060 Ti** | Transformer | 16 | **93.8%** | 0 | 1 | 50.0% | 41.1833 | 2.5740 | 8.30x |

---

## 2. Capture / Setup Overhead Comparison (`graph_capture_ms`)

| Workload | RTX 2050 Min / Median / Max (ms) | RTX 5060 Ti Min / Median / Max (ms) | Setup Reduction (Median) |
|---|---:|---:|---:|
| MLP | 4.45 / 4.55 / 4.92 | 1.70 / 1.88 / 2.49 | **2.42x faster** |
| CNN | 4.93 / 6.30 / 13.08 | 2.81 / 3.41 / 4.12 | **1.84x faster** |
| Transformer | 6.36 / 8.79 / 18.23 | 2.09 / 2.88 / 5.62 | **3.05x faster** |

---

## 3. Absolute Latency & Relative Speedup Crossover (`N=1000`)

### MLP (`N=1000`)

| Batch | RTX 2050 Normal (ms) | RTX 2050 Graph (ms) | RTX 2050 Speedup (Red.%) | RTX 5060 Ti Normal (ms) | RTX 5060 Ti Graph (ms) | RTX 5060 Ti Speedup (Red.%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 663.27 | 66.07 | **10.04x** (90.0%) | 140.24 | 29.04 | **4.83x** (79.3%) |
| 16 | 761.36 | 88.63 | **8.59x** (88.4%) | 98.28 | 31.21 | **3.15x** (68.2%) |
| 64 | 658.56 | 130.47 | **5.05x** (80.2%) | 142.69 | 37.45 | **3.81x** (73.8%) |
| 256 | 676.38 | 267.99 | **2.52x** (60.4%) | 114.84 | 87.92 | **1.31x** (23.4%) |

### CNN (`N=1000`)

| Batch | RTX 2050 Normal (ms) | RTX 2050 Graph (ms) | RTX 2050 Speedup (Red.%) | RTX 5060 Ti Normal (ms) | RTX 5060 Ti Graph (ms) | RTX 5060 Ti Speedup (Red.%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1575.05 | 201.15 | **7.83x** (87.2%) | 349.31 | 49.86 | **7.01x** (85.7%) |
| 16 | 1569.60 | 376.13 | **4.17x** (76.0%) | 351.47 | 79.73 | **4.41x** (77.3%) |
| 64 | 1689.44 | 1676.69 | **1.01x** (0.8%) | 354.68 | 211.54 | **1.68x** (40.4%) |
| 256 | 6309.61 | 6319.90 | **1.00x** (-0.2%) | 1251.36 | 1230.11 | **1.02x** (1.7%) |

### Transformer (`N=1000`)

| Batch | RTX 2050 Normal (ms) | RTX 2050 Graph (ms) | RTX 2050 Speedup (Red.%) | RTX 5060 Ti Normal (ms) | RTX 5060 Ti Graph (ms) | RTX 5060 Ti Speedup (Red.%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2691.17 | 285.63 | **9.42x** (89.4%) | 709.80 | 85.48 | **8.30x** (88.0%) |
| 16 | 2854.03 | 824.38 | **3.46x** (71.1%) | 703.77 | 191.02 | **3.68x** (72.9%) |
| 64 | 3052.19 | 3008.51 | **1.01x** (1.4%) | 583.41 | 437.18 | **1.33x** (25.1%) |
| 256 | 11160.15 | 10969.61 | **1.02x** (1.7%) | 1589.88 | 1548.70 | **1.03x** (2.6%) |

---

## 4. Answers to Research Questions

1. **Different CUDA Graph benefit profile?** **Yes.** Absolute Normal CUDA latencies on the RTX 5060 Ti are **4–7× lower** than on the RTX 2050, and capture overheads are **1.84–3.05× lower**. Because both Normal launch cost and GPU compute shrink by different ratios, peak relative speedups are **lower on MLP** (`4.83x` vs `10.04x`) while **comparable at small batches on CNN/Transformer** (`7.01x` vs `7.83x`–`11.41x`; `8.30x` vs `9.42x`–`12.30x`).
2. **Does the batch-size crossover point change?** **Yes — it shifts upward for CNN and Transformer.** At `N=1000`, `B=64` was saturated on RTX 2050 (`1.01x` for both CNN and Transformer), whereas on RTX 5060 Ti `B=64` delivers meaningful gains (**`1.68x` / 40.4% reduction** on CNN and **`1.33x` / 25.1% reduction** on Transformer). Conversely, `MLP B=256` drops from `2.52x` (RTX 2050) to `1.31x` (RTX 5060 Ti).
3. **Does the optimal/break-even replay count change?** **Yes.** On MLP, `N=10` switched from CUDA Graph beneficial on RTX 2050 (`1.13x` at `B=1`, Graph selected 75% of configs) to **Normal CUDA faster across all MLP batch sizes at `N=10`** on RTX 5060 Ti (`0.36x–0.71x`, Graph selected 50% of configs). On CNN and Transformer, Graph selection frequency rose from `37.5%` to `50.0%` because `B=64` became strongly profitable at `N=100` and `N=1000`.
4. **Do compute-heavy CNN and Transformer workloads behave differently?** **Yes.** In the extended suite on RTX 5060 Ti, zero-shot `new_architecture_in_family` caused 12 harmful misses across compute-heavier variants (`mlp_wide`, `cnn_deep_channels`, `cnn_highres`, `transformer_long_seq`, `transformer_wide`), ALL flagged `confidence="uncertain_unseen_arch"`. Notably, `mlp_wide` exhibited harmful misses on RTX 5060 Ti (4 misses) where RTX 2050 MLPs had 0.
5. **Does the RTX 2050-calibrated selector perform poorly when transferred to RTX 5060 Ti (Comparison B)?** **Not yet tested.** Authentic RTX 2050 anchor calibration data (`l_normal_ms`, `l_graph_ms`, `c_setup_ms` from `select_execution(expected_replays=100)`) is not present in historical CSVs. To avoid fabrication, Comparison B awaits export of `profiles/rtx2050/extended_anchors.json` from the RTX 2050 laptop.
6. **How much does hardware-specific calibration improve decisions?** **Cannot quantify delta vs transfer until Comparison B runs.** However, the observed crossover shifts (`MLP N=10` flipping from Graph-winning to Normal-winning; `CNN/Transformer B=64` flipping from `1.01x` saturated to `1.33x–1.68x` profitable) directly confirm that **optimal execution strategies are hardware-dependent** and justify separate per-GPU calibration profiles.

---

## 5. Cross-GPU Charts (`graphs/rtx5060ti/cross_gpu/` only)

- `mlp_cross_gpu_speedup_n1000.png`
- `cnn_cross_gpu_speedup_n1000.png`
- `transformer_cross_gpu_speedup_n1000.png`
- `cross_gpu_decision_accuracy.png`
- `cross_gpu_absolute_latency_n1000.png`
- `mlp_crossover_heatmap.png`
- `cnn_crossover_heatmap.png`
- `transformer_crossover_heatmap.png`

*(No files were created under `graphs/cross_gpu/`.)*

## 6. Pending Next Steps

- Export `profiles/rtx2050/extended_anchors.json` from the RTX 2050 laptop and run **Comparison B** (`allow_transfer=True`, zero recalibration) to quantify cross-GPU transfer degradation directly.
- Confidence-aware selector implementation remains deferred until approved.
