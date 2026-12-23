# Unified A + B + C Cross-GPU Synthesis Report

**Project:** Reducing AI Inference Overhead with CUDA Graphs — Workload-Dependent Adaptive Execution Selection  
**Analysis Type:** Evidence-only post-execution synthesis (no benchmarks rerun, no source/result files modified)  
**Authoritative Evidence:** Raw CSV/JSON files across Experiments A (`results/extended_workloads/`), B (`results/rtx5060ti/comparison_b/`), and C (`results/rtx5060ti/extended_workloads/`), plus 48-config generalized baseline context (`results/generalized/`, `results/rtx5060ti/generalized/`).

---

## 1. Executive Summary

This synthesis integrates three controlled 156-configuration evaluations of the adaptive CUDA execution selector (`ProfileBasedGeneralizingSelector` / `AdaptiveExecutor`) spanning **two GPU architectures** (`NVIDIA GeForce RTX 2050`, Ampere CC `8.6`, 4 GB VRAM vs `NVIDIA GeForce RTX 5060 Ti`, Blackwell CC `12.0`, 16 GB VRAM) and **three calibration regimes**:

- **Experiment A (RTX 2050 local → RTX 2050):** `88.46%` accuracy (`138/156`), `13` harmful misses (`0` flagged `confident_graph`), `5` conservative misses, `2,405.75 ms` total regret (`1,933.44 ms` from one conservative outlier).
- **Experiment B (RTX 2050 transferred → RTX 5060 Ti, zero target recalibration):** `83.97%` accuracy (`131/156`), **`20` harmful misses (`6` wrongly flagged `confident_graph`)**, `5` conservative misses, **`142.64 ms`** total regret (`1.84×` Experiment C).
- **Experiment C (RTX 5060 Ti local → RTX 5060 Ti):** `85.90%` accuracy (`134/156`), `13` harmful misses (`1` flagged `confident_graph`), `9` conservative misses, **`77.52 ms`** total regret.

**Bottom line:** All headline B vs C metrics match raw per-trial recalculations identically (`1,092` raw trials each). Cross-GPU transfer **does not preserve calibration fidelity**: although overall accuracy drops only `1.92 pp` (`83.97%` vs `85.90%`), **harmful mispredictions rise `+53.8%` (`20` vs `13`), total regret increases `1.84×` (`142.64` vs `77.52 ms`), `unseen_config_known_arch` accuracy drops `-11.11 pp` (`77.78%` vs `88.89%`), `N=10` boundary accuracy collapses to `53.85%` (`21/39`, `18` harmful misses), and absolute latency predictions exhibit severe systematic upward bias (`5.14×` median Normal CUDA overall, `5.21×` at `N=10`; `2.70×` Graph E2E).**

---

## 2. Research Objective

Evaluate whether a workload-aware adaptive CUDA execution selector (`Normal CUDA` vs `CUDA Graph`) maintains accurate, low-regret, well-calibrated decisions across diverse neural-network workloads, batch sizes, replay counts, and GPU architectures — and specifically test whether calibration anchors measured on a lower-tier GPU (RTX 2050) can safely transfer to a higher-tier GPU (RTX 5060 Ti) without target-GPU recalibration.

---

## 3. Research Questions

1. **RQ1 (Cross-GPU accuracy & regret):** How does transferred calibration (B) compare against local target calibration (C) on identical workloads?
2. **RQ2 (Decision-boundary fragility):** Where do transferred predictions fail most severely (endpoints vs `N=10` crossover vs unseen batches)?
3. **RQ3 (Workload-family sensitivity):** Do launch-bound MLPs and compute-heavier CNNs/Transformers exhibit different transfer behaviors?
4. **RQ4 (Confidence calibration):** Do existing confidence/uncertainty labels (`confident_graph`, `uncertain_unseen_arch`, `uncertain_extrapolated`) reliably flag harmful decisions under cross-GPU transfer?
5. **RQ5 (Metric adequacy):** Why is top-line decision accuracy insufficient as a standalone measure of adaptive selector quality?

---

## 4. Experiment A — RTX 2050 Baseline

- **Authoritative 156-config dataset:** `results/extended_workloads/` (`extended_mlp_results.csv`, `extended_cnn_results.csv`, `extended_transformer_results.csv`, `extended_generalization_summary.csv`, `extended_skipped_configs.csv`, `extended_config.json`).
- **Companion report:** `reports/EXTENDED_WORKLOAD_EXPERIMENTS.md`.
- **Role:** Local RTX 2050 baseline evaluating 3 baseline architectures at anchor batches `[1, 16, 64]`, 3 baselines at held-out batches `[4, 32, 128]`, and 7 unseen architectures zero-shot at `[1, 16, 64]`, all × `N ∈ {1, 10, 100, 1000}`.
- **Relationship to earlier 48-config generalized suite (`results/generalized/`):** The earlier 48-config suite tested only the 3 baseline architectures at `B ∈ {1, 16, 64, 256}` × `N ∈ {1, 10, 100, 1000}` using direct per-config `AdaptiveExecutor.select_execution()` (no held-out batches, no unseen architectures). On RTX 2050 it achieved **`45/48` (`93.75%`) accuracy, `0` harmful misses, `3` conservative misses, `246.97 ms` total regret, peak speedup `12.30×`**. The 156-config extended suite strictly supersedes it for A/B/C comparison because it evaluates generalization to unseen batch sizes and unseen architectures.
- **Evidence limitation:** `results/extended_workloads/` stores aggregated per-config medians/stds **without raw per-trial CSVs**, omits `graph_capture_ms` and `is_cross_gpu_transfer` columns, and has no continuous GPU telemetry log.

---

## 5. Experiment B — Transferred Calibration (RTX 2050 → RTX 5060 Ti)

- **Authoritative dataset:** `results/rtx5060ti/comparison_b/` (`extended_*_results.csv`, `extended_config.json`, `comparison_b_config.json`, `summaries/`) and `results/rtx5060ti/comparison_b/raw/` (`1,092` raw per-trial rows = `156 × 7`).
- **Transferred profile:** `profiles/rtx2050/extended_anchors_v1.json` (`9` anchors: 3 MLP, 3 CNN, 3 Transformer; lossless schema-v1 conversion of `profiles/rtx2050/extended_anchors.json`, preserving all 15 source fields and provenance).
- **Execution mode:** `--allow-transfer` with `register_anchors=False` and `use_selector_for_calibrated=True`; **zero RTX 5060 Ti calibration anchors registered**. Every row (`156/156`) records `is_cross_gpu_transfer == True` and the `[CROSS-GPU TRANSFER: NVIDIA GeForce RTX 2050 -> NVIDIA GeForce RTX 5060 Ti]` reason prefix.
- **Companion report:** `reports/comparison_b/COMPARISON_B_RESULTS.md`.

---

## 6. Experiment C — Local Calibration (RTX 5060 Ti)

- **Authoritative 156-config dataset:** `results/rtx5060ti/extended_workloads/` and `results/rtx5060ti/raw/` (`1,092` raw trials + `213` 1-second `nvidia-smi` telemetry samples in `gpu_monitor_extended.csv`).
- **Local anchor profile:** `profiles/rtx5060ti/extended_anchors.json` (`9` anchors calibrated locally on RTX 5060 Ti).
- **Companion 48-config generalized suite (`results/rtx5060ti/generalized/`):** Achieved **`45/48` (`93.75%`) accuracy, `1` harmful miss, `2` conservative misses, `62.96 ms` total regret, peak speedup `8.30×`**.
- **Companion reports:** `reports/RTX5060TI_VALIDATION.md`, `reports/RTX2050_VS_RTX5060TI.md`.

---

## 7. Experimental Methodology

- **Workloads (A, B, C):** Identical 156 `(eval_group, family, variant_name, batch_size, expected_replays)` keys verified programmatically across all three experiments:
  - `mlp`: `mlp_baseline` (`previously_calibrated`, `unseen_config_known_arch`), `mlp_deep`, `mlp_wide`.
  - `cnn`: `cnn_baseline` (`previously_calibrated`, `unseen_config_known_arch`), `cnn_deep_channels`, `cnn_highres`.
  - `transformer`: `transformer_baseline` (`previously_calibrated`, `unseen_config_known_arch`), `transformer_short_seq`, `transformer_long_seq`, `transformer_wide`.
- **Timing & Setup Treatment:** Synchronized wall-clock `time.perf_counter()` (plus CUDA events) over `7` alternating Normal ↔ Graph trials per configuration. Graph end-to-end latency includes capture/setup time (`C_setup + N × L_graph`). Raw-trial median recalculations matched both B and C summary CSVs within `atol=1e-9`.
- **Warmup / calibration difference (documented):**
  - `benchmarks/run_extended_experiments.py` uses `WARMUP_ITERATIONS = 30`, `calibration_trials = 5` (for local `executor.select_execution`), and `TRIALS = 7` for ground-truth measurement.
  - The transferred RTX 2050 anchor profile used in B (`profiles/rtx2050/extended_anchors_v1.json`) was collected separately with `warmup_iterations = 50`, `calibration_trials = 7`, `post_capture_warmup_replays = 3`, `expected_replays_calibration = 100`, `seed = 42`.
- **Selection-path difference for `previously_calibrated` (36 configs):** In A and C, `previously_calibrated` used `executor.select_execution(expected_replays=n)` directly (`use_selector_for_calibrated=False`). In B, `previously_calibrated` used `selector.predict_from_anchors(...)` from the transferred RTX 2050 anchors (`use_selector_for_calibrated=True`).

---

## 8. Hardware and Software Environment

| Component | Experiment A (RTX 2050) | Experiment B (Transfer → RTX 5060 Ti) | Experiment C (RTX 5060 Ti Local) |
|---|---|---|---|
| Evaluation GPU | `NVIDIA GeForce RTX 2050` | `NVIDIA GeForce RTX 5060 Ti` | `NVIDIA GeForce RTX 5060 Ti` |
| Compute Capability | `8.6` | `12.0` | `12.0` |
| Total VRAM | `4 GB` (`4,294,443,008` B source profile) | `16311 MiB` | `16311 MiB` |
| Source Calibration GPU | RTX 2050 (local) | **RTX 2050 (transferred)** | RTX 5060 Ti (local) |
| PyTorch / CUDA Runtime | `2.14.1+cu130` / `13.0` | `2.14.1+cu130` / `13.0` | `2.14.1+cu130` / `13.0` |
| Python | `3.14.7` *(from report/profile; omitted in `extended_config.json`)* | `3.12.10` | `3.12.10` |
| Driver | `581.29` *(from exported profile)* | `610.88` | `610.88` |
| Raw Trial CSVs Saved | **No** (aggregated only) | **Yes** (`1,092` rows) | **Yes** (`1,092` rows) |
| GPU Telemetry | **None saved** | Pre-/post-run `nvidia-smi` snapshots | Continuous 1s CSV (`213` samples) |

---

## 9. Configuration Comparability

| Dimension | A vs B/C | B vs C |
|---|---|---|
| 156 Config Keys Identical | **Yes** | **Yes** |
| Same Evaluation Hardware | **No** (RTX 2050 vs RTX 5060 Ti) | **Yes** (same RTX 5060 Ti) |
| Absolute ms Regret Comparable | **No** (RTX 2050 latencies are ~4–7× larger) | **Yes** |
| Relative Accuracy / Miss Counts / Bias Comparable | **Yes (with caveats)** | **Yes (direct A/B test)** |
| Raw-Trial Recalculation Verified | **Unverifiable** (no raw trial CSVs for A) | **Yes** (`1,092` trials each) |
| `graph_capture_ms` Column Present | Absent in A | Present in B & C |

Accordingly, **B vs C** is a direct, controlled same-hardware comparison of transferred vs local calibration, while **A** provides cross-hardware reference context (especially for relative accuracy, speedup distributions, and confidence behavior) rather than direct millisecond-regret parity.

---

## 10. Consolidated Results (156 Configurations Each)

*(See `graphs/unified_abc/01_overall_decision_accuracy_abc.png`, `02_harmful_vs_conservative_mispredictions.png`, `03_total_regret_comparison.png`, and `07_actual_speedup_distributions.png`.)*

| Metric | A: RTX 2050 Local | B: RTX 2050 → RTX 5060 Ti | C: RTX 5060 Ti Local |
|---|---:|---:|---:|
| Completed / Skipped | `156` / `0` | `156` / `0` | `156` / `0` |
| Decision Accuracy | **88.46%** (`138/156`) | **83.97%** (`131/156`) | **85.90%** (`134/156`) |
| Harmful Mispredictions | `13` (`0` `confident_graph`) | **`20` (`6` `confident_graph`)** | `13` (`1` `confident_graph`) |
| Conservative Mispredictions | `5` | `5` | `9` |
| Graph Selected Freq. | `66.03%` (`103/156`) | **`69.23%` (`108/156`)** | `62.82%` (`98/156`) |
| Actual Graph Faster Freq. | `60.90%` (`95/156`) | `59.62%` (`93/156`) | `60.26%` (`94/156`) |
| Total Regret (ms) | `2,405.75`* | **`142.6440`** | **`77.5164`** |
| Mean Regret (ms) | `15.4215`* | **`0.9144`** | **`0.4969`** |
| Max Regret (ms) | `1,933.4437`* | `53.8691` | `49.1096` |
| Speedup Min / P25 / Median / P75 / Max | `0.10× / 0.79× / 1.45× / 4.76× / 16.11×` | `0.09× / 0.50× / 1.10× / 2.88× / 9.46×` | `0.06× / 0.48× / 1.18× / 2.84× / 9.47×` |
| Median `pred_normal / actual_normal` | `1.04×` | **`5.14×`** | `1.12×` |
| Median `pred_graph / actual_graph_e2e` | `0.97×` | **`2.70×`** | `1.01×` |
| Median `pred_speedup / actual_speedup` | `1.18×` | **`1.84×`** | `1.13×` |

*\*Single-outlier dominance in A:* `cnn_baseline B=1, N=1000` (`confidence="uncertain"`, actual `2068.99 ms` vs `135.55 ms`, `15.26×` speedup) contributed **`1,933.44 ms` (80.4%)** of A's total regret.

**Verification of requested B vs C headline figures:** Every reported number matches raw CSV/trial recalculation exactly — B accuracy `83.97%` (`131/156`), C accuracy `85.90%` (`134/156`), B harmful `20`, C harmful `13`, B conservative `5`, C conservative `9`, B total regret `142.6440 ms` (`142.64 ms`), C total regret `77.5164 ms` (`77.52 ms`). **Zero discrepancies found.**

### Results by Evaluation Group

| Eval Group | A Acc (H / C) | B Acc (H / C) | C Acc (H / C) | B Regret (ms) | C Regret (ms) |
|---|---:|---:|---:|---:|---:|
| `previously_calibrated` (36) | `88.89%` (0 / 4) | `88.89%` (**3** / 1) | `88.89%` (0 / 4) | **18.73** | 6.01 |
| `unseen_config_known_arch` (36) | `97.22%` (0 / 1) | **`77.78%` (4 / 4)** | `88.89%` (1 / 3) | **105.26** | 52.75 |
| `new_architecture_in_family` (84) | `84.52%` (13 / 0) | `84.52%` (13 / 0) | `83.33%` (12 / 2) | 18.66 | 18.75 |

---

## 11. Workload-Level Analysis

*(See `graphs/unified_abc/04_regret_by_workload_family.png`.)*

| Family | Regime | Correct / Configs | Accuracy | Harmful | Conservative | Total Regret (ms) | Median Speedup | Median Pred/Actual Normal | Median Pred/Actual Graph |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MLP** | A | `48/48` | `100.00%` | 0 | 0 | `0.00` | `2.61×` | `1.11×` | `0.99×` |
| **MLP** | B | `38/48` | **`79.17%`** | **10** | 0 | `9.64` | `1.07×` | **`6.19×`** | `2.57×` |
| **MLP** | C | `40/48` | `83.33%` | 4 | 4 | `9.79` | `1.15×` | `1.01×` | `1.09×` |
| **CNN** | A | `39/48` | `81.25%` | 6 | 3 | `2,065.61`* | `1.00×` | `1.16×` | `0.98×` |
| **CNN** | B | `38/48` | `79.17%` | 7 | 3 | **`71.93`** | `1.03×` | **`5.03×`** | `3.09×` |
| **CNN** | C | `39/48` | `81.25%` | 6 | 3 | `10.17` | `1.10×` | `1.18×` | `1.05×` |
| **Transformer** | A | `51/60` | `85.00%` | 7 | 2 | `340.14` | `1.16×` | `1.00×` | `0.95×` |
| **Transformer** | B | `55/60` | `91.67%` | 3 | 2 | **`61.07`** | `1.26×` | **`4.79×`** | `2.92×` |
| **Transformer** | C | `55/60` | `91.67%` | 3 | 2 | `57.56` | `1.33×` | `1.17×` | `0.96×` |

**Interpretation (grounded in evidence):**
- **MLP** suffers the largest **relative transfer accuracy drop** (`100.0%` in A → `83.3%` in C → **`79.2%` in B**, with **10 harmful misses** vs 4 in C). MLP has the highest Normal-vs-Graph over-prediction ratio (`6.19×` Normal vs `2.57×` Graph, **`2.47×` speedup bias**; **`17.80×`** Normal bias on `mlp_wide`).
- **CNN** incurs the highest **absolute regret penalty under transfer** (**`71.93 ms` in B vs `10.17 ms` in C — `7.07×` higher**), driven by two conservative misses at `B=64, N=100` (`16.75 ms`) and `B=128, N=1000` (`44.88 ms`) where RTX 2050 saturates earlier than RTX 5060 Ti.
- **Transformer** matches accuracy (`91.67%`) between B and C, yet B still shows `4.79×` Normal latency over-prediction and `53.87 ms` conservative regret at `B=128, N=1000`.

### Performance by Architecture Variant (`24` configs for baselines, `12` configs for unseen variants)

| Variant | A Acc (H/C) | B Acc (H/C) | C Acc (H/C) | B Regret (ms) | C Regret (ms) | B Med Pred/Act Normal |
|---|---:|---:|---:|---:|---:|---:|
| `mlp_baseline` (24) | `100.0%` (0/0) | `79.2%` (5/0) | `91.7%` (0/2) | `3.92` | `4.95` | `5.83×` |
| `mlp_deep` (12) | `100.0%` (0/0) | `91.7%` (1/0) | `83.3%` (0/2) | `0.29` | `0.87` | `4.59×` |
| `mlp_wide` (12) | `100.0%` (0/0) | `66.7%` (4/0) | `66.7%` (4/0) | `5.43` | `3.97` | **`17.80×`** |
| `cnn_baseline` (24) | `87.5%` (0/3) | `79.2%` (2/3) | `83.3%` (1/3) | **`64.52`** | `2.60` | `4.44×` |
| `cnn_deep_channels` (12) | `83.3%` (2/0) | `83.3%` (2/0) | `83.3%` (2/0) | `2.78` | `3.52` | **`10.31×`** |
| `cnn_highres` (12) | `66.7%` (4/0) | `75.0%` (3/0) | `75.0%` (3/0) | `4.63` | `4.04` | `6.69×` |
| `transformer_baseline` (24) | `91.7%` (0/2) | `91.7%` (0/2) | `91.7%` (0/2) | **`55.53`** | `51.21` | `4.12×` |
| `transformer_short_seq` (12) | `100.0%` (0/0) | `100.0%` (0/0) | `100.0%` (0/0) | `0.00` | `0.00` | `4.49×` |
| `transformer_long_seq` (12) | `75.0%` (3/0) | `91.7%` (1/0) | `91.7%` (1/0) | `2.33` | `3.59` | `6.12×` |
| `transformer_wide` (12) | `66.7%` (4/0) | `83.3%` (2/0) | `83.3%` (2/0) | `3.21` | `2.76` | `5.84×` |

---

## 12. Batch-Size Analysis

*(See `graphs/unified_abc/06_accuracy_by_batch_size.png`.)*

| Batch Size | Anchor / Unseen | Configs | A Acc (H/C) | B Acc (H/C) | C Acc (H/C) | B Regret (ms) | C Regret (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|
| `1` | Anchor | 40 | `97.5%` (0/1) | `95.0%` (2/0) | `92.5%` (1/2) | `1.86` | `1.83` |
| `4` | Unseen | 12 | `100.0%` (0/0) | `91.7%` (1/0) | `100.0%` (0/0) | `0.75` | `0.00` |
| `16` | Anchor | 40 | `90.0%` (3/1) | `80.0%` (**8**/0) | `85.0%` (4/2) | `5.61` | `7.23` |
| `32` | Unseen | 12 | `100.0%` (0/0) | `83.3%` (2/0) | `91.7%` (1/0) | `1.02` | `0.05` |
| `64` | Anchor | 40 | `70.0%` (10/2) | `82.5%` (6/1) | `77.5%` (7/2) | `29.92` | `15.70` |
| `128` | **Unseen (extrap.)** | 12 | `91.7%` (0/1) | **`58.3%` (1/4)** | `75.0%` (0/3) | **`103.49`** | `52.70` |

**Unseen-batch generalization degrades sharply under transfer:** At `B=128` (extrapolated beyond the `[1, 16, 64]` anchor span), B collapses to **`58.3%` (`7/12`)** and accumulates **`103.49 ms` (72.6% of B's entire regret!)**, nearly double C's `52.70 ms` (`75.0%`). Even at interpolated batches (`B=4`, `B=32`), B drops to `91.7%` and `83.3%` vs C's `100.0%` and `91.7%` (and A's `100.0%` on both).

---

## 13. Replay-Count Analysis

*(See `graphs/unified_abc/05_accuracy_by_expected_replays.png` and `09_n10_boundary_failure_analysis.png`.)*

| `N` | Configs | A Acc (H/C) | B Acc (H/C) | C Acc (H/C) | B Actual Graph Faster | B Graph Selected | B Med Pred/Act Normal |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | 39 | `100.0%` (0/0) | `100.0%` (0/0) | `100.0%` (0/0) | `0.0%` | `0.0%` | `4.29×` |
| **`10`** | 39 | `82.05%` (6/1) | **`53.85%` (18/0)** | `61.54%` (10/5) | `43.59%` | **`89.74%`** | **`5.21×`** |
| `100` | 39 | `87.18%` (5/0) | `87.18%` (2/3) | `84.62%` (3/3) | `94.87%` | `92.31%` | `5.52×` |
| `1000` | 39 | `84.62%` (2/4) | `94.87%` (0/2) | `97.44%` (0/1) | `100.0%` | `94.87%` | `5.85×` |

**Verification of reported `N=10` findings:**
- `21/39` correct (`53.85%`): **CONFIRMED exactly.**
- `18` harmful misses (`0` conservative): **CONFIRMED exactly.**
- Normal CUDA prediction bias: **Precision note —** the **`5.14×`** (`5.1368×`) ratio is the median across **all `156` configs** in B, whereas specifically on the **`N=10` subset (`39` configs)** the median ratio is **`5.21×`** (`5.2081×`). Both confirm severe ~5× over-prediction of Normal CUDA latency (vs `1.04×`/`1.05×` in A and `1.12×`/`1.15×` in C).

---

## 14. Cross-GPU Transfer Analysis (B vs C Decision Matrix)

*(See `graphs/unified_abc/10_b_vs_c_decision_comparison_matrix.png`.)*

| Agreement Dimension | Count / 156 | Share |
|---|---:|---:|
| Both chose `CUDA Graph` | `96` | `61.5%` |
| Both chose `Normal CUDA` | `46` | `29.5%` |
| **B chose `CUDA Graph`, C chose `Normal CUDA`** | **`12`** | **`7.7%`** |
| B chose `Normal CUDA`, C chose `CUDA Graph` | `2` | `1.3%` |
| Both correct | `126` | `80.8%` |
| B only correct | `5` | `3.2%` |
| C only correct | `8` | `5.1%` |
| Neither correct | `17` | `10.9%` |

The asymmetry is striking: **`12/14` disagreements (`85.7%`)** are cases where B aggressively chose `CUDA Graph` while C chose `Normal CUDA`, matching the measured `2.47×` MLP / `1.75×` CNN / `1.65×` Transformer speedup over-prediction bias.

---

## 15. Prediction Bias and Boundary Failures

*(See `graphs/unified_abc/08_b_vs_c_prediction_bias.png` and `09_n10_boundary_failure_analysis.png`.)*

- **Asymmetric hardware scaling causes directional speedup bias:** Moving from RTX 2050 to RTX 5060 Ti reduces **Normal CUDA** total latency by a median factor of **`5.14×`**, whereas **Graph E2E** latency shrinks by only **`2.70×`**. Because `5.14 / 2.70 ≈ 1.90×` (verified directly: median `pred_speedup / actual_speedup = 1.84×` overall, `2.03×` at `N=10`), transferred RTX 2050 anchors systematically make CUDA Graphs look ~`2×` more profitable than they truly are on RTX 5060 Ti.
- **Endpoints mask the failure:** Because `N=1` (`0%` Graph faster) and `N=1000` (`100%` Graph faster on RTX 5060 Ti) represent `50%` of the benchmark grid (`78/156`), almost any monotonic cost model achieves near-100% accuracy on them — leaving overall accuracy looking deceptively close (`83.97%` vs `85.90%`).

---

## 16. Harmful vs Conservative Decisions & Confidence Calibration

| Regime | Harmful Misses Flagged `confident_graph` | Harmful Misses Flagged `uncertain_unseen_arch` | Harmful Misses Flagged `uncertain_extrapolated` | Total `confident_graph` Decisions | False-Confidence Rate |
|---|---:|---:|---:|---:|---:|
| **A (RTX 2050 Local)** | **`0`** | `13` | `0` | `37` | **`0.0%`** |
| **B (RTX 2050 Transfer)** | **`6`** | `13` | `1` | `42` | **`14.3%`** |
| **C (RTX 5060 Ti Local)** | **`1`** | `12` | `0` | `36` | **`2.8%`** |

**Evidence verdict on confidence flags:** Under local calibration (A and C), `confident_graph` is highly reliable (`0.0%` and `2.8%` harmful error rates). Under cross-GPU transfer (B), **the selector emits `confident_graph` on `6` harmful misses (`14.3%` error rate — all 6 at `N=10` on baseline MLP/CNN architectures!)**, proving that current confidence labels do **not** reliably detect cross-GPU calibration mismatch.

---

## 17. Research Findings

1. **Finding 1 (Confirmed):** Cross-GPU calibration transfer causes systematic **upward bias** in both absolute latency (`5.14×` Normal, `2.70×` Graph) and predicted speedup (`1.84×` overall, `2.03×` at `N=10`).
2. **Finding 2 (Confirmed):** Overall accuracy (`83.97%` vs `85.90%`) hides severe operational degradation: **`+53.8%` harmful decisions**, **`1.84×` total regret**, **`-11.11 pp` on unseen batch sizes**, and **`53.85%` at `N=10`**.
3. **Finding 3 (Confirmed):** Hardware-dependent compute saturation flips large-batch crossover points (`B=64`–`128` CNN/Transformer profitable on RTX 5060 Ti but near-saturated on RTX 2050), causing `115.5 ms` of conservative regret in B (`cnn_baseline B=64/128`, `transformer_baseline B=128`).
4. **Finding 4 (Confirmed):** Confidence labels fail silently under cross-GPU transfer (`6` `confident_graph` harmful misses vs `0` in A and `1` in C).
5. **Finding 5 (Confirmed):** Even under **local** calibration, zero-shot cross-architecture transfer (`new_architecture_in_family`) remains weak on compute-heavy variants (`13` harmful in A, `13` in B, `12` in C), though consistently flagged `uncertain_unseen_arch`.

---

## 18. Threats to Validity

- **Separate measurement sessions:** B and C ground-truth timings on RTX 5060 Ti were collected in separate runs, introducing minor WDDM scheduling drift on near-tie configs (e.g., `mlp_baseline B=1, N=10`, `mlp_deep B=1/64, N=10`).
- **Anchor vs runner warmup mismatch:** RTX 2050 anchors in B used `warmup=50, trials=7` (Python `3.14.7`, driver `581.29`), while `run_extended_experiments.py` used `warmup=30, trials=7` (Python `3.12.10`, driver `610.88`).
- **Missing raw trials for A:** Experiment A medians cannot be independently recomputed from raw trial logs.
- **Unchanged selector heuristics:** `predict_from_anchors()` applies linear regression at boundary anchor batches (`B=1, 64`) and uses `anchors[0]` (`B=1`) for `launch_saving` scaling across unseen architectures; these behaviors affect all three regimes equally for Group B/C and A→B comparison.

---

## 19. Limitations

- **Two-GPU scope:** Only Ampere (`RTX 2050`, CC `8.6`) → Blackwell (`RTX 5060 Ti`, CC `12.0`) transfer was evaluated; reverse transfer (5060 Ti → 2050) and multi-vendor/Linux environments remain untested.
- **Synthetic CUDA-resident inputs:** Excludes H2D copy latency, host data loading, and dynamic sequence lengths.
- **Fixed `N` grid:** Tested only `N ∈ {1, 10, 100, 1000}`; finer grids (e.g., `N ∈ [5, 30]`) would map the exact crossover shift more precisely.
- **Telemetry asymmetry:** Continuous 1s telemetry exists only for C (`213` samples); B recorded pre-/post-run snapshots only; A has none saved.

---

## 20. Conclusion

**Central hypothesis evaluation:**
> *"An adaptive CUDA execution selector should account for workload characteristics and GPU-specific calibration rather than assuming that calibration transfers reliably across hardware architectures."*

**Supported by empirical evidence.** The unified A+B+C results demonstrate that:
1. Execution-strategy optimality is jointly **workload-dependent** (family, architecture compute intensity, batch size, replay count) and **hardware-dependent** (launch overhead vs compute throughput scaling across Ampere and Blackwell).
2. Transferring RTX 2050 calibration anchors to RTX 5060 Ti **introduces severe latency and speedup bias** (`5.14×` / `2.70×` / `1.84×`), degrades unseen-batch accuracy (`77.8%` vs `88.9%`), collapses `N=10` boundary accuracy (`53.85%`), nearly doubles regret (`142.64` vs `77.52 ms`), and triggers overconfident harmful choices (`6` `confident_graph` harmful misses).
3. Top-line accuracy alone masks boundary and confidence failures; rigorous evaluation requires **regret, harmful/conservative breakdown, bias ratios, and confidence calibration**.

---

## 21. Future Work *(Proposed Only — NOT Implemented)*

1. **Confidence- & transfer-aware fallback policy:** Treat `is_cross_gpu_transfer=True`, `uncertain_unseen_arch`, and near-crossover predictions as triggers for either conservative `Normal CUDA` execution or a lightweight on-target micro-calibration probe.
2. **Compute-aware scaling model:** Replace the additive invariant `launch_saving` heuristic for `new_architecture_in_family` with FLOP/kernel-count-aware or single-probe calibration.
3. **Anchor-exact interpolation:** Return exact measured anchors at `B ∈ {1, 16, 64}` instead of fitting linear regression across boundary anchor batches.
4. **Finer crossover evaluation & reverse transfer:** Evaluate `N ∈ [5, 50]` on both GPUs, test `RTX 5060 Ti → RTX 2050` reverse transfer, and save raw per-trial logs + continuous telemetry uniformly.
5. **Real-world inference workloads:** Incorporate H2D transfer, dynamic input shapes, and mixed-precision (`fp16`/`bf16`) models.

---

## Unified Graph Index (`graphs/unified_abc/`)

1. `01_overall_decision_accuracy_abc.png`
2. `02_harmful_vs_conservative_mispredictions.png`
3. `03_total_regret_comparison.png`
4. `04_regret_by_workload_family.png`
5. `05_accuracy_by_expected_replays.png`
6. `06_accuracy_by_batch_size.png`
7. `07_actual_speedup_distributions.png`
8. `08_b_vs_c_prediction_bias.png`
9. `09_n10_boundary_failure_analysis.png`
10. `10_b_vs_c_decision_comparison_matrix.png`
