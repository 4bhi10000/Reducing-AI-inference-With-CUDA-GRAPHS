# V5 Stage 4C-4 — RTX 2050 Results Analysis & Visualization

**Status:** **`COMPLETE`** — Analysis and visualization only (zero modifications to raw calibration data, evaluation records, manifests, or the frozen profile)  
**Target Hardware:** `NVIDIA GeForce RTX 2050` (`CC 8.6`, `4096 MiB` VRAM, driver `581.29`, CUDA runtime `13.0`, PyTorch `2.14.1+cu130`, Python `3.14.7`, `Windows-11-10.0.26300-SP0`)  
**Frozen Profile:** [profiles/rtx2050/v5_calibration_v2.json](file:///E:/AISD%20theory/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/profiles/rtx2050/v5_calibration_v2.json) (`SHA-256: EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3`)  
**Source Scope:** Strictly the RTX 2050 V5 Stage 4C dataset (`405` calibration/eval matrix configs, `2,835` Stage 4C-1 trials, `36` held-out `D_eval` configs, `252` Stage 4C-3 evaluation trials). **Zero historical A/B/C values and zero RTX 5060 Ti measurements are merged into this analysis.**  

---

## 1. Provenance & Integrity Verification

All source manifests were independently re-verified via Python `hashlib.sha256` alongside the 15 generated PNGs:

| Artifact | Manifest Verified | Key SHA-256 |
|---|---|---|
| Stage 4C-1 Calibration Dataset (`results/v5/rtx2050/`) | **`9 / 9` PASS** | `raw/v5_raw_trials.csv`: `AE9E219DE22F0226910B6A62618295DE1698A5733B32FEA4B3575C52D80FBBFA` |
| Stage 4C-2 Frozen Profile (`profiles/rtx2050/`) | **PASS** | `v5_calibration_v2.json`: `EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3` |
| Stage 4C-3 Evaluation Outputs (`results/v5/rtx2050/evaluation/`) | **`7 / 7` PASS** | `evaluation_summary.json`, `v5_deval_results.csv`, `v5_deval_raw_trials.csv` |
| Historical V1–V4.1 & A/B/C Baseline | **`108 / 108` PASS** | Unchanged |

Reference stage reports:
- [V5_STAGE4C_RTX2050_CALIBRATION.md](file:///E:/AISD%20theory/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/reports/V5_STAGE4C_RTX2050_CALIBRATION.md) (`405/405` configs, `2,835` raw trials, `1483.39 s`, `COMPLETE`)
- [V5_STAGE4C_RTX2050_PROFILE.md](file:///E:/AISD%20theory/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/reports/V5_STAGE4C_RTX2050_PROFILE.md) (`FROZEN SUCCESSFULLY`, `36/36` residual distributions with `N_MIN=30`)
- [V5_STAGE4C_RTX2050_EVALUATION.md](file:///E:/AISD%20theory/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/reports/V5_STAGE4C_RTX2050_EVALUATION.md) (`36/36` held-out configs, `252` trials, `0` failures/OOMs)

---

## 2. Quantitative Results Summary

### 2.1 Overall & Confidence-Stratified Held-Out Metrics (`n=36`)

| Subset | `n` | Accuracy (%) | Correct G / N | Harmful G | Conservative N | Graph Sel % | Actual G Win % | Total Regret (ms) | Mean (ms) | Max (ms) | Normal / Graph E2E / Joint Cov % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **All `D_eval`** | 36 | **26 (72.22%)** | 9 / 17 | **0** | **10** | 25.00% | 52.78% | **1309.8393** | **36.3844** | **638.8130** | **27.78% / 63.89% / 27.78%** |
| **`HIGH` (`B ∈ {4, 32}`)** | 24 | **18 (75.00%)** | 9 / 9 | **0** | 6 | 37.50% | 62.50% | **781.4997** | 32.5625 | 638.8130 | 41.67% / 95.83% / 41.67% |
| **`LOW` (`B = 128`, extrap.)** | 12 | **8 (66.67%)** | 0 / 8 | **0** | 4 | 0.00% | 33.33% | **528.3396** | 44.0283 | 479.1864 | 0.00% / 0.00% / 0.00% |

### 2.2 Empirical Break-Even & Speedup Matrix (`D_eval`, `N=100` Baseline)

| Architecture | `B` | $L_n$ (µs) | $L_g$ (µs) | $C_{\text{setup}}$ (ms) | Empirical $N^*$ | E2E `N=1` | E2E `N=10` | E2E `N=100` | E2E `N=1000` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlp_baseline` | 4 | 624.6 | 64.1 | 4.656 | **8.3** | 0.173× | 1.118× | 5.642× | 9.728× |
| `mlp_baseline` | 32 | 715.9 | 89.5 | 3.575 | **5.7** | 0.266× | 2.291× | 5.718× | 7.387× |
| `mlp_baseline` | 128 | 657.4 | 161.6 | 3.533 | **7.1** | 0.200× | 1.133× | 3.338× | 3.946× |
| `cnn_baseline` | 4 | 1428.1 | 93.4 | 4.582 | **3.4** | 0.321× | 2.337× | 10.261× | 8.326× |
| `cnn_baseline` | 32 | 1344.3 | 848.6 | 5.371 | **10.8** | 0.209× | 0.922× | 1.490× | 1.701× |
| `cnn_baseline` | 128 | 3197.6 | 3201.1 | 7.743 | **$\infty$** | 0.319× | 0.821× | 0.975× | 1.000× |
| `transformer_baseline` | 4 | 2735.1 | 692.9 | 5.217 | **2.6** | 0.460× | 2.148× | 3.671× | 3.640× |
| `transformer_baseline` | 32 | 4144.4 | 4099.8 | 9.251 | **207.3** | 0.329× | 0.831× | 0.989× | 1.021× |
| `transformer_baseline` | 128 | 4257.4 | 4286.1 | 20.137 | **$\infty$** | 0.229× | 0.686× | 0.949× | 1.000× |

### 2.3 Held-Out `HIGH` Point-Prediction Error (`B ∈ {4, 32}`, `n=8` per Arch) & Trial CV%

| Architecture | Normal `med |r|` (`med r`) | Graph E2E `med |r|` (`med r`) |
|---|---:|---:|
| `mlp_baseline` | `0.356` (`-0.356`) | `0.302` (`-0.302`) |
| `cnn_baseline` | `0.266` (`-0.266`) | `0.521` (`-0.521`) |
| `transformer_baseline` | `0.209` (`+0.117`) | `0.741` (`+0.741`) |

Trial-to-trial variability across 7 alternating trials:
- `N=1`: Normal median CV `22.97%` (max `54.35%`), Graph E2E median CV `1.02%` (max `8.09%`)
- `N=10`: Normal median CV `5.75%` (max `19.24%`), Graph E2E median CV `2.86%` (max `10.92%`)
- `N=100`: Normal median CV `6.81%` (max `12.01%`), Graph E2E median CV `3.78%` (max `41.52%`)
- `N=1000`: Normal median CV `3.66%` (max `139.70%`), Graph E2E median CV `8.95%` (max `29.07%`)

---

## 3. Visualizations (All 15 Graphs — `graphs/v5/rtx2050/`)

1. **Normal CUDA vs CUDA Graph End-to-End Latency**
   ![Normal vs Graph E2E Latency](../graphs/v5/rtx2050/01_normal_vs_graph_e2e_latency.png)
2. **Latency vs Replay Count**
   ![Latency vs Replay Count](../graphs/v5/rtx2050/02_latency_vs_replay_count.png)
3. **Graph Capture/Setup Overhead**
   ![Graph Capture Setup Overhead](../graphs/v5/rtx2050/03_graph_capture_setup_overhead.png)
4. **Graph Replay Latency vs Normal CUDA Latency**
   ![Graph Replay vs Normal Latency](../graphs/v5/rtx2050/04_graph_replay_vs_normal_latency.png)
5. **Predicted vs Actual Latency (`HIGH`, `B ∈ {4, 32}`)**
   ![Predicted vs Actual Latency](../graphs/v5/rtx2050/05_predicted_vs_actual_latency.png)
6. **Prediction Interval Coverage**
   ![Prediction Interval Coverage](../graphs/v5/rtx2050/06_prediction_interval_coverage.png)
7. **Decision Accuracy by Architecture**
   ![Decision Accuracy by Architecture](../graphs/v5/rtx2050/07_decision_accuracy_by_architecture.png)
8. **Decision Accuracy by Batch Size**
   ![Decision Accuracy by Batch Size](../graphs/v5/rtx2050/08_decision_accuracy_by_batch_size.png)
9. **Decision Accuracy by Replay Count**
   ![Decision Accuracy by Replay Count](../graphs/v5/rtx2050/09_decision_accuracy_by_replay_count.png)
10. **Harmful vs Conservative Decisions**
    ![Harmful vs Conservative Decisions](../graphs/v5/rtx2050/10_harmful_vs_conservative_decisions.png)
11. **Regret by Architecture**
    ![Regret by Architecture](../graphs/v5/rtx2050/11_regret_by_architecture.png)
12. **Regret by Replay Count**
    ![Regret by Replay Count](../graphs/v5/rtx2050/12_regret_by_replay_count.png)
13. **HIGH / MEDIUM / LOW Confidence Distribution**
    ![Confidence Distribution](../graphs/v5/rtx2050/13_confidence_distribution.png)
14. **Graph Selection Rate vs Actual Graph-Win Rate**
    ![Graph Selection vs Actual Win Rate](../graphs/v5/rtx2050/14_graph_selection_vs_actual_win_rate.png)
15. **GPU Memory & Utilization During Evaluation**
    ![GPU Memory and Utilization](../graphs/v5/rtx2050/15_gpu_memory_and_utilization.png)

---

## 4. Detailed Findings Across All 15 Required Topics

1. **Calibration Data Quality & Distribution:** All `36` residual distributions (`12` groups × `3` components) meet `N_MIN = 30` (`split_conformal`, `quantile_level = 0.90`, `k = 28`). During calibration, peak allocated CUDA memory remained `17.01–51.66 MB` (`0` OOMs).
2. **Normal CUDA vs CUDA Graph Performance:** Normal CUDA won `17 / 36` `D_eval` configurations — all `9 / 9` at `N=1` (`0.173×–0.460×`), `4 / 9` at `N=10`, `2 / 9` at `N=100` (`cnn_baseline B=128` `0.975×`, `transformer_baseline B=32` `0.989×` & `B=128` `0.949×`), and `2 / 9` were effectively tied (`<1%` diff) at `B=128, N=1000`. CUDA Graphs delivered up to `10.261×` (`cnn_baseline B=4, N=100`) and `9.728×` (`mlp_baseline B=4, N=1000`).
3. **Graph Capture/Setup Overhead:** Capture cost ranged from `3.533 ms` (`mlp_baseline B=128`) up to `20.137 ms` (`transformer_baseline B=128`), dominating `N=1` and shifting break-even $N^*$ from `2.6–8.3` (`B=4`) up to $\infty$ for compute-bound `cnn_baseline B=128` and `transformer_baseline B=128`.
4. **Predicted vs Actual Execution Costs:** On `HIGH` configs, `mlp_baseline` and `cnn_baseline` Normal predictions were systematically over-estimated (`med r = -0.356` and `-0.266`), while `transformer_baseline` Graph E2E was under-estimated (`med r = +0.741`).
5. **Decision Accuracy & Confusion Matrix:** Overall accuracy **`72.22%` (`26 / 36`)**: `9` `correct_graph`, `17` `correct_normal`, **`0` `harmful_graph`**, and **`10` `conservative_normal`**.
6. **Harmful vs Conservative Decisions:** `0 / 36` harmful Graph selections (`100%` Graph precision). The `10` conservative Normal selections comprised `6` `HIGH` safety-gate rejections (`mlp_baseline B=4/32 N=10`, `cnn_baseline B=4 N=10`, `cnn_baseline B=32 N=100/1000`, `transformer_baseline B=32 N=1000`) and `4` `LOW` extrapolation rejections (`B=128`).
7. **Total, Mean, and Maximum Regret:** Total regret **`1309.8393 ms`**, mean **`36.3844 ms`**, max **`638.8130 ms`** (`cnn_baseline B=32, N=1000`, `HIGH` `NORMAL_BELOW_SAFETY_MARGIN`).
8. **Regret Contribution by Architecture, Batch Size, and Replay Count:**
   - Architecture: `cnn_baseline` (`692.9415 ms`, `52.9%` of total), `mlp_baseline` (`532.5818 ms`, `40.7%`), `transformer_baseline` (`84.3160 ms`, `6.4%`).
   - Batch Size: `B=32` (`773.3106 ms`, `59.0%`), `B=128` (`528.3396 ms`, `40.3%`), `B=4` (`8.1891 ms`, `0.6%`).
   - Replay Count: `N=1000` (`1204.7111 ms`, `92.0%`), `N=100` (`90.2520 ms`, `6.9%`), `N=10` (`14.8762 ms`, `1.1%`), `N=1` (`0.0000 ms`, `0.0%`).
9. **HIGH/LOW Confidence Behaviour:** `24` `HIGH` (`75.00%` accuracy, `9/9` Graph selections accurate) and `12` `LOW` (`B=128`, `100%` Normal fallback, `66.67%` accuracy, `0` harmful).
10. **Prediction Interval Coverage (Critical Finding):** Overall Normal interval coverage is **`27.78%` (`10 / 36`)**, Graph E2E is **`63.89%` (`23 / 36`)**, and Joint is **`27.78%` (`10 / 36`)**. Even restricted to `HIGH` (`n=24`), Normal coverage is **`41.67%` (`10 / 24`)** (well below the `90%` nominal target), while Graph E2E reaches **`95.83%` (`23 / 24`)**. This low Normal coverage is driven by systematic `D_fit` anchor over-prediction at `B=16` propagating into linear interpolation at `B=4` and `B=32` (`med r = -0.356` MLP, `-0.266` CNN), plus `0 / 12` hits by design on `LOW` (`B=128` invalid intervals).
11. **Extrapolation Behaviour at `B=128`:** All `12` `B=128` configs triggered `BATCH_EXTRAPOLATED` → `LOW` → `Normal CUDA`. This avoided Graph overhead on `8 / 12` configs (including `cnn_baseline` and `transformer_baseline` where Graph had zero speedup even at `N=1000`) while incurring `528.3396 ms` regret on `mlp_baseline B=128` (`N ∈ {10, 100, 1000}`) and `cnn_baseline B=128, N=1000` (`2.3957 ms`, effectively tied at `1.000×`).
12. **GPU Telemetry & Resource Usage:** Across `282` 1 Hz samples during `D_eval`, temperature ranged `54.0–66.0 °C` (mean `58.32 °C`), GPU utilization `2.0–100.0%` (mean `85.22%`), system GPU memory `413.0–1230.0 MiB` (mean `1066.42 MiB` of `4096 MiB`), power `5.05–48.78 W` (mean `22.75 W`), SM clock `210.0–1702.0 MHz`.
13. **Eager-versus-Graph Output Equivalence:** `9 / 9` `(variant, batch)` pairs passed `eager_vs_graph_assert_close` (`rtol=1e-4, atol=1e-5`) with `max_abs_diff = 0.0` and `max_rel_diff = 0.0`.
14. **Workload-Dependent CUDA Graph Selection:** Graph selection adapted strongly by workload: `33.33%` on `mlp_baseline`, `16.67%` on `cnn_baseline`, and `25.00%` on `transformer_baseline` (where `B=32` and `B=128` are compute-bound on RTX 2050 and offer near-zero Graph speedup).
15. **Research Limitations & Threats to Validity:**
    - Single-GPU scope (`RTX 2050`, `4 GB` VRAM); cross-GPU synthesis is deferred to Stage 4C-5.
    - `interp_1_64` locally pooled conformal intervals do not guarantee `90%` conditional coverage at intermediate batches (`41.67%` `HIGH` Normal coverage observed here).
    - `D_fit` single-round (`r0`) anchor drift at `B=16` caused systematic Normal over-prediction on `mlp_baseline` and `cnn_baseline`.
    - Small `D_eval` sample size (`n=36` total, `n=24` `HIGH`).

---

## 5. Stop Gate

Stage 4C-4 is **complete and verified**. Per instructions, Stage 4C-5 has **not** been started.
