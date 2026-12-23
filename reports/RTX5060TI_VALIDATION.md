# RTX 5060 Ti Local Validation Report (Comparison C)

**Evaluation Regime:** **Comparison C** — RTX 5060 Ti locally calibrated adaptive selector evaluated on RTX 5060 Ti.  
**Comparison B Status:** **Not executed** (authentic RTX 2050 anchor profile `profiles/rtx2050/extended_anchors.json` is unavailable; no data was fabricated or approximated).  
**Preservation Guarantee:** All historical RTX 2050 data (92 tracked files across `results/`, `graphs/`, `reports/`, `screenshots/`) remained byte-identical (SHA-256 verified).

---

## 1. Environment & Telemetry

| Component | Measured Value |
|---|---|
| GPU | `NVIDIA GeForce RTX 5060 Ti` (`00000000:01:00.0`, WDDM) |
| Compute Capability | `12.0` (SM 12.0) |
| VRAM | `16311 MiB` (`16310.56 MiB` PyTorch reported) |
| NVIDIA Driver (KMD) | `610.88` |
| CUDA Driver (UMD) | `13.3` |
| CUDA Runtime (PyTorch) | `13.0` |
| Python / PyTorch | Python `3.12.10`, PyTorch `2.14.1+cu130` |
| Additional Packages | `numpy 2.5.5`, `pandas 3.1.2`, `matplotlib 3.11.2`, `pytest 9.2.0` |

### GPU Monitoring (`nvidia-smi`, 1s sampling)

| Suite | Samples | Temp Min / Mean / Max (°C) | VRAM Min / Max (MiB) | GPU Util Mean / Max (%) | Power Mean / Max (W) |
|---|---:|---:|---:|---:|---:|
| Generalized (48 configs) | 99 | 52.0 / 63.7 / 75.0 | 1016 / 1991 | 65.0 / 100.0 | 116.4 / 181.2 |
| Extended (156 configs) | 213 | 50.0 / 61.2 / 74.0 | 972 / 1857 | 66.3 / 100.0 | 107.1 / 182.3 |

---

## 2. Pre-Benchmark Safety & Test Results

- `pytest` across all 7 test files: **32 passed, 0 failed** (`6.32s`, 2 expected `UserWarning`s from intentional capture-failure fallback tests).
- Saved local RTX 5060 Ti anchor profile: `profiles/rtx5060ti/extended_anchors.json`.
- Raw per-trial logs preserved under `results/rtx5060ti/raw/`.
- No OOM or skipped configurations (`extended_skipped_configs.csv` empty).

---

## 3. Generalized Suite Results (48 Configurations, Raw-Trial Recalculated)

Source: `results/rtx5060ti/summaries/cross_gpu_recalculated_metrics.csv` and `generalized_per_config_recalculated.csv`.

| Workload | Configs | Correct | Accuracy | Harmful | Conservative | Graph Freq | Total Regret (ms) | Mean Regret (ms) | Peak Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MLP** | 16 | 16 | **100.0%** | 0 | 0 | 50.0% | 0.0000 | 0.0000 | **4.83x** (`B=1, N=1000`) |
| **CNN** | 16 | 14 | **87.5%** | 1 | 1 | 50.0% | 21.7754 | 1.3610 | **7.01x** (`B=1, N=1000`) |
| **Transformer** | 16 | 15 | **93.8%** | 0 | 1 | 50.0% | 41.1833 | 2.5740 | **8.30x** (`B=1, N=1000`) |
| **Total** | **48** | **45** | **93.8%** | **1** | **2** | **50.0%** | **62.9587** | **1.3116** | **8.30x** |

### Misprediction Breakdown (Generalized)

- **Harmful misprediction (1):**
  - `CNN B=1, N=10`: Normal=`3.5921 ms` vs Graph(e2e)=`4.1133 ms`, actual=`0.873x`, regret=`0.5212 ms`.
- **Conservative misses (2):**
  - `CNN B=256, N=1000`: Normal=`1251.3594 ms` vs Graph(e2e)=`1230.1052 ms`, actual=`1.017x` (`+1.7%`, below 5% threshold), regret=`21.2542 ms`.
  - `Transformer B=256, N=1000`: Normal=`1589.8822 ms` vs Graph(e2e)=`1548.6989 ms`, actual=`1.027x` (`+2.6%`, below 5% threshold), regret=`41.1833 ms`.

### Graph Capture / Setup Overhead (`graph_capture_ms`)

| Workload | Min (ms) | Median (ms) | Max (ms) |
|---|---:|---:|---:|
| MLP | 1.7027 | 1.8778 | 2.4925 |
| CNN | 2.8082 | 3.4136 | 4.1196 |
| Transformer | 2.0890 | 2.8850 | 5.6156 |

---

## 4. Extended Workload Suite (156 Configurations, Raw-Trial Recalculated)

Source: `results/rtx5060ti/summaries/extended_recalculated_summary.csv` (1092 raw trial rows saved under `results/rtx5060ti/raw/extended_*_trials.csv`).

| Evaluation Group | Family | Configs | Correct | Accuracy | Harmful | Conservative | Graph Freq | Mean Regret (ms) | Peak Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Group A: Previously Calibrated** | MLP | 12 | 10 | 83.3% | 0 | 2 | 41.7% | 0.4124 | 5.06x |
| **Group A: Previously Calibrated** | CNN | 12 | 10 | 83.3% | 0 | 2 | 58.3% | 0.0883 | 8.52x |
| **Group A: Previously Calibrated** | Transformer | 12 | 12 | **100.0%** | 0 | 0 | 66.7% | 0.0000 | 7.98x |
| **Group B: Unseen Configs (Known Arch)** | MLP | 12 | 12 | **100.0%** | 0 | 0 | 50.0% | 0.0000 | 5.90x |
| **Group B: Unseen Configs (Known Arch)** | CNN | 12 | 10 | 83.3% | 1 | 1 | 58.3% | 0.1287 | 6.63x |
| **Group B: Unseen Configs (Known Arch)** | Transformer | 12 | 10 | 83.3% | 0 | 2 | 50.0% | 4.2674 | 5.45x |
| **Group C: New Architecture (Zero-Shot)** | MLP | 24 | 18 | 75.0% | 4 | 2 | 58.3% | 0.2017 | 4.97x |
| **Group C: New Architecture (Zero-Shot)** | CNN | 24 | 19 | 79.2% | 5 | 0 | 75.0% | 0.3153 | 4.96x |
| **Group C: New Architecture (Zero-Shot)** | Transformer | 36 | 33 | 91.7% | 3 | 0 | 75.0% | 0.1763 | 9.47x |

### Group B & C Harmful Misprediction Summary (13 total)

- **Group B (1):** `cnn_baseline B=32, N=10` (`0.987x`, regret=`0.0502 ms`, `confidence=confident_graph`).
- **Group C (12, ALL flagged `confidence=uncertain_unseen_arch`):**
  - `mlp_wide`: `B=1, N=10` (`0.534x`), `B=16, N=100` (`0.921x`), `B=64, N=10` (`0.499x`), `B=64, N=100` (`0.979x`).
  - `cnn_deep_channels`: `B=16, N=10` (`0.870x`), `B=64, N=10` (`0.652x`).
  - `cnn_highres`: `B=16, N=10` (`0.926x`), `B=64, N=10` (`0.786x`), `B=64, N=100` (`0.998x`).
  - `transformer_long_seq`: `B=64, N=10` (`0.729x`).
  - `transformer_wide`: `B=16, N=10` (`0.998x`), `B=64, N=10` (`0.804x`).

Notice why **MLP** showed 4 zero-shot harmful misses on RTX 5060 Ti (unlike RTX 2050 where MLP had 0): `mlp_wide` became compute-heavier relative to the RTX 5060 Ti's faster launch overhead, making the invariant additive launch-saving heuristic over-optimistic at `N=10`–`100`.

---

## 5. Generated Artifacts

- **Results:** `results/rtx5060ti/generalized/`, `results/rtx5060ti/extended_workloads/`
- **Raw Trials & Telemetry:** `results/rtx5060ti/raw/`
- **Summaries:** `results/rtx5060ti/summaries/`
- **Local Calibration Profile:** `profiles/rtx5060ti/extended_anchors.json`
- **Graphs:** `graphs/rtx5060ti/generalized/`, `graphs/rtx5060ti/extended_workloads/`

## 6. Limitations

- **No Comparison B transfer run yet:** requires an authentic `profiles/rtx2050/extended_anchors.json` exported from the RTX 2050 laptop.
- **No confidence-aware selector implemented** (deferred per project scope).
- **Synthetic CUDA-resident inputs** without H2D transfer or dataset I/O overhead.
- **Single-session measurements** on WDDM Windows (driver scheduling jitter can cause near-breakeven `N=10` boundary flips such as `CNN B=1, N=10`).
