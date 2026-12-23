# Comparison B Results — RTX 2050 → RTX 5060 Ti (No Target Recalibration)

> **Experimental Verdict:** Cross-GPU transfer **did not fail catastrophically on trivial endpoints** (`N=1` and `N=1000`), achieving **83.97% (131/156)** overall decision accuracy vs **85.90% (134/156)** for locally calibrated Comparison C. **However, transfer degraded severely where calibration actually matters:** predicted absolute latencies are **5.14×** (Normal) and **2.70×** (Graph E2E) too high at the median, **total decision regret nearly doubled (142.64 ms vs 77.52 ms, 1.84×)**, **harmful mispredictions jumped +53.8% (20 vs 13)** — including **6 harmful misses wrongly flagged `confident_graph`**, **`unseen_config_known_arch` dropped -11.1 pp (77.8% vs 88.9%)**, and accuracy **collapsed to 53.85% (21/39, 18 harmful misses) at `N=10`**. Therefore, **we do not claim cross-GPU transfer is reliable or equivalent to local target calibration.**

---

## 1. Experiment Overview & Provenance

| Property | Value |
|---|---|
| Experiment ID | `comparison_b_rtx2050_to_rtx5060ti` |
| Regime | **Comparison B** — RTX 2050 anchors transferred to RTX 5060 Ti, **zero target recalibration** |
| Source Calibration GPU | `NVIDIA GeForce RTX 2050` (CC `8.6`, `4096` MB mapped from `4,294,443,008` B, driver `581.29`, Python `3.14.7`, PyTorch `2.14.1+cu130`, CUDA `13.0`) |
| Target Evaluation GPU | `NVIDIA GeForce RTX 5060 Ti` (CC `12.0`, `16311` MB, driver `610.88`, Python `3.12.10`, PyTorch `2.14.1+cu130`, CUDA `13.0`) |
| Transferred Anchor Profile | `profiles/rtx2050/extended_anchors_v1.json` (`9` anchors: 3 MLP, 3 CNN, 3 Transformer) |
| Transferred Profile SHA-256 | `40FE79EF65B15638515DC28B0BA05ECC097CF589F217E158717B63F65EEF6F85` |
| Raw Source JSON / CSV SHA-256 | `7427F0D7BFBC6CE160C5586DF9EFA8CEA51F573EAA6AD8B753DCBA14F6BF068D` / `E6E47DB912B9A5767ACE2D5216C762344EA600A555A44E97AE5ECB4C417CDCEE` |
| Runner & Flags | `benchmarks/run_extended_experiments.py --anchor-profile profiles/rtx2050/extended_anchors_v1.json --allow-transfer --results-dir results/rtx5060ti/comparison_b --graphs-dir graphs/rtx5060ti/comparison_b --raw-dir results/rtx5060ti/comparison_b/raw` |
| Target Recalibration Performed? | **No** (`register_anchors=False`, `use_selector_for_calibrated=True`, `--profile-dir` omitted) |
| Duration / Exit Status | `3m 50s` / exit code `0` |
| GPU Telemetry (`nvidia-smi` snapshot) | Pre-run: `50 °C`, `0%` util, `1065/16311 MiB`, `29.17 W`, SM `2617 MHz`, Mem `14001 MHz` · Post-run: `47 °C`, `0%` util, `1058/16311 MiB`, `28.98 W`, SM `2617 MHz`, Mem `14001 MHz` *(Note: `run_extended_experiments.py` does not record continuous per-trial GPU telemetry.)* |

---

## 2. Methodology & Verification

- **Workloads:** 3 families (`mlp`, `cnn`, `transformer`), 10 architecture variants, **156 configurations**, **0 skipped/OOM**.
- **Evaluation groups:**
  - `previously_calibrated`: 3 baseline architectures × anchor batches `[1, 16, 64]` × `N=[1, 10, 100, 1000]` = `36` configs.
  - `unseen_config_known_arch`: 3 baseline architectures × unseen batches `[4, 32, 128]` × `N=[1, 10, 100, 1000]` = `36` configs.
  - `new_architecture_in_family`: 7 unseen architectures × `[1, 16, 64]` × `N=[1, 10, 100, 1000]` = `84` configs.
- **Measurement:** 7 alternating Normal ↔ Graph trials per configuration (`1,092` raw trials saved in `results/rtx5060ti/comparison_b/raw/`).
- **Transfer provenance verification:** All `156/156` rows have `is_cross_gpu_transfer == True` and `selection_reason` prefixed with `[CROSS-GPU TRANSFER: NVIDIA GeForce RTX 2050 -> NVIDIA GeForce RTX 5060 Ti]`.
- **Independent recalculation:** Recomputing median `actual_normal_ms` and `actual_graph_e2e_ms` directly from all `1,092` raw trial rows matched the runner CSVs identically (`atol=1e-9`) across all 156 configurations.

---

## 3. Overall Summary & Comparison B vs Comparison C (Read-Only)

| Regime | Scope | Configs | Correct | Accuracy | Harmful Misses | Conservative Misses | Graph Selected | Total Regret (ms) | Mean Regret (ms) | Max Regret (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B: RTX 2050 → RTX 5060 Ti** | **ALL** | **156** | **131** | **83.97%** | **20** | **5** | **69.23%** | **142.6440** | **0.9144** | **53.8691** |
| C: RTX 5060 Ti Local | ALL | 156 | 134 | 85.90% | 13 | 9 | 62.82% | 77.5164 | 0.4969 | 49.1096 |
| **B: RTX 2050 → RTX 5060 Ti** | `previously_calibrated` | 36 | 32 | 88.89% | **3** | 1 | 66.67% | **18.7255** | **0.5202** | **16.7519** |
| C: RTX 5060 Ti Local | `previously_calibrated` | 36 | 32 | 88.89% | 0 | 4 | 55.56% | 6.0084 | 0.1669 | 4.7887 |
| **B: RTX 2050 → RTX 5060 Ti** | `unseen_config_known_arch` | 36 | 28 | **77.78%** | **4** | 4 | 58.33% | **105.2561** | **2.9238** | **53.8691** |
| C: RTX 5060 Ti Local | `unseen_config_known_arch` | 36 | 32 | 88.89% | 1 | 3 | 52.78% | 52.7542 | 1.4654 | 49.1096 |
| **B: RTX 2050 → RTX 5060 Ti** | `new_architecture_in_family` | 84 | 71 | 84.52% | 13 | 0 | 75.00% | 18.6624 | 0.2222 | 3.4856 |
| C: RTX 5060 Ti Local | `new_architecture_in_family` | 84 | 70 | 83.33% | 12 | 2 | 70.24% | 18.7538 | 0.2233 | 3.5864 |

**Key contrast:**
- **Overall speedup distribution (measured ground truth on RTX 5060 Ti):** min `0.090x`, P25 `0.504x`, median `1.102x`, P75 `2.878x`, mean `1.989x`, max `9.464x`. CUDA Graph was actually faster on `93/156` (`59.62%`) configs, while Comparison B selected CUDA Graph on `108/156` (`69.23%`).
- **Predicted vs measured latency calibration bias:** Median `pred_normal_ms / actual_normal_ms` = **`5.14x`**; median `pred_graph_ms / actual_graph_e2e_ms` = **`2.70x`**. Because RTX 2050's Normal CUDA launch overhead shrinks more than its graph replay overhead on RTX 5060 Ti, the transferred selector systematically **over-predicts CUDA Graph speedup**, triggering aggressive over-selection of CUDA Graph at small `N`.
- **Strategy disagreements between B and C:** `14 / 156` configs (`9.0%`) — primarily `N=10` (where B wrongly picked CUDA Graph on 7 configs where C correctly picked Normal CUDA) and two large-batch CNN configs (`B=64, N=100` and `B=128, N=1000`) where B wrongly stayed on Normal CUDA while C correctly picked CUDA Graph (costing `61.63 ms` combined regret).

---

## 4. Breakdown by Workload Family, Evaluation Group, Architecture, Batch Size & Replay Count

### By Workload Family

| Family | Configs | Correct | Accuracy | Harmful | Conservative | Graph Selected | Total Regret (ms) | Mean Regret (ms) | Median Speedup | Max Speedup | Median Pred/Actual Normal | Median Pred/Actual Graph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN | 48 | 38 | 79.17% | 7 | 3 | 64.58% | 71.9292 | 1.4985 | 1.03x | 7.15x | 5.03x | 3.09x |
| MLP | 48 | 38 | 79.17% | 10 | 0 | 75.00% | 9.6414 | 0.2009 | 1.07x | 6.31x | 6.19x | 2.57x |
| Transformer | 60 | 55 | 91.67% | 3 | 2 | 68.33% | 61.0734 | 1.0179 | 1.26x | 9.46x | 4.79x | 2.92x |

### By Architecture Variant (`12` Configs Each)

| Family | Group | Variant | Correct | Accuracy | Harmful | Conservative | Total Regret (ms) | Median Actual Speedup | Max Actual Speedup | Median Pred/Actual Normal |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | `previously_calibrated` | `mlp_baseline` | 10 | 83.33% | 2 | 0 | 1.7036 | 1.63x | 4.83x | 5.67x |
| MLP | `unseen_config_known_arch` | `mlp_baseline` | 9 | 75.00% | 3 | 0 | 2.2201 | 1.17x | 6.31x | 6.19x |
| MLP | `new_architecture_in_family` | `mlp_deep` | 11 | 91.67% | 1 | 0 | 0.2862 | 1.83x | 5.29x | 4.59x |
| MLP | `new_architecture_in_family` | `mlp_wide` | 8 | **66.67%** | **4** | 0 | 5.4315 | 0.72x | 1.66x | **17.80x** |
| CNN | `previously_calibrated` | `cnn_baseline` | 10 | 83.33% | 1 | 1 | 17.0219 | 1.49x | 7.15x | 4.70x |
| CNN | `unseen_config_known_arch` | `cnn_baseline` | 9 | 75.00% | 1 | 2 | 47.5017 | 1.08x | 6.26x | 3.95x |
| CNN | `new_architecture_in_family` | `cnn_deep_channels` | 10 | 83.33% | 2 | 0 | 2.7755 | 1.02x | 4.20x | 10.31x |
| CNN | `new_architecture_in_family` | `cnn_highres` | 9 | 75.00% | 3 | 0 | 4.6301 | 1.00x | 7.08x | 6.69x |
| Transformer | `previously_calibrated` | `transformer_baseline` | 12 | 100.00% | 0 | 0 | 0.0000 | 1.36x | 7.92x | 4.36x |
| Transformer | `unseen_config_known_arch` | `transformer_baseline` | 10 | 83.33% | 0 | 2 | **55.5343** | 1.15x | 5.84x | 3.93x |
| Transformer | `new_architecture_in_family` | `transformer_short_seq` | 12 | 100.00% | 0 | 0 | 0.0000 | 2.27x | **9.46x** | 4.49x |
| Transformer | `new_architecture_in_family` | `transformer_long_seq` | 11 | 91.67% | 1 | 0 | 2.3271 | 1.11x | 7.07x | 6.12x |
| Transformer | `new_architecture_in_family` | `transformer_wide` | 10 | 83.33% | 2 | 0 | 3.2120 | 1.03x | 7.20x | 5.84x |

### By Batch Size

| Batch Size | Configs | Correct | Accuracy | Harmful | Conservative | Graph Selected | Total Regret (ms) | Median Actual Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 40 | 38 | 95.00% | 2 | 0 | 75.0% | 1.8550 | 2.76x |
| 4 | 12 | 11 | 91.67% | 1 | 0 | 75.0% | 0.7478 | 2.80x |
| 16 | 40 | 32 | 80.00% | 8 | 0 | 75.0% | 5.6130 | 1.30x |
| 32 | 12 | 10 | 83.33% | 2 | 0 | 75.0% | 1.0172 | 1.73x |
| 64 | 40 | 33 | 82.50% | 6 | 1 | 67.5% | 29.9199 | 1.02x |
| 128 | 12 | 7 | **58.33%** | 1 | **4** | 25.0% | **103.4911** | 0.86x |

### By Expected Replay Count (`N`)

| `expected_replays` | Configs | Correct | Accuracy | Harmful | Conservative | Graph Selected | Total Regret (ms) | Median Actual Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 39 | 39 | **100.00%** | 0 | 0 | 0.0% | 0.0000 | 0.21x |
| **10** | **39** | **21** | **53.85%** | **18** | **0** | **89.7%** | **21.5943** | **0.92x** |
| 100 | 39 | 34 | 87.18% | 2 | 3 | 92.3% | 22.3035 | 2.44x |
| 1000 | 39 | 37 | 94.87% | 0 | 2 | 94.9% | 98.7462 | 3.06x |

---

## 5. Mispredictions & Notable Failure Modes (25 Total: 20 Harmful, 5 Conservative)

Full per-config records are preserved in [comparison_b_mispredictions.csv](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/results/rtx5060ti/comparison_b/summaries/comparison_b_mispredictions.csv). Top regret cases:

1. **Largest conservative misses (RTX 2050 saturates earlier at large batch):**
   - `transformer_baseline B=128, N=1000`: pred `0.55x` → Normal CUDA; actual `1.07x` (`845.10` vs `791.23 ms`) → **`53.87 ms` regret** (`uncertain_extrapolated`).
   - `cnn_baseline B=128, N=1000`: pred `0.55x` → Normal CUDA; actual `1.11x` (`450.71` vs `405.83 ms`) → **`44.88 ms` regret** (`uncertain_extrapolated`).
   - `cnn_baseline B=64, N=100`: pred `1.03x` → Normal CUDA (`uncertain_below_threshold`); actual `1.72x` (`39.91` vs `23.16 ms`) → **`16.75 ms` regret**.
2. **Harmful misses falsely labeled `confident_graph` (6 cases — silent overconfidence):**
   - `mlp_baseline`: `B=1, N=10`, `B=4, N=10`, `B=16, N=10`, `B=32, N=10`
   - `cnn_baseline`: `B=16, N=10`, `B=32, N=10`
   - All 6 occurred at `N=10`, where RTX 2050 predicted `1.16x–2.15x` Graph speedup while RTX 5060 Ti measured `0.53x–0.93x` slowdown.
   - The remaining 14 harmful misses were flagged `uncertain_unseen_arch` (13) or `uncertain_extrapolated` (1: `mlp_baseline B=128, N=10`).

---

## 6. Generated Graphs (`graphs/rtx5060ti/comparison_b/`)

- `generalization_accuracy_by_group.png`
- `family_speedup_diversity.png`
- `comparison_b_vs_c_accuracy.png`
- `predicted_vs_actual_speedup.png`
- `regret_by_architecture.png`
- `accuracy_by_expected_replays.png`
- `actual_speedup_distribution.png`

---

## 7. Limitations

1. **Source vs target methodology difference:** The transferred RTX 2050 anchors were collected with `warmup_iterations=50, calibration_trials=7` (Python `3.14.7`, driver `581.29`), while `run_extended_experiments.py` evaluates with `warmup_iterations=30, measurement_trials=7` (Python `3.12.10`, driver `610.88`).
2. **Existing selector behavior (unchanged):** `ProfileBasedGeneralizingSelector.predict_from_anchors()` fits a linear regression across `[1, 16, 64]` even at boundary anchor batch sizes `B=1` and `B=64`, and scales `launch_saving` using `anchors[0]` (`B=1`) for unseen architectures.
3. **No continuous per-trial GPU telemetry:** `run_extended_experiments.py` does not invoke `gpu_monitor`; only pre-/post-run `nvidia-smi` snapshots were recorded.
4. **Separate measurement sessions:** Comparison B vs C ground-truth timings were measured in separate runs on the same RTX 5060 Ti (explaining tiny flips on razor-thin boundary configs like `mlp_baseline B=1, N=10` and `mlp_deep B=1/64, N=10`).

---

## 8. Integrity Verification

Verified via SHA-256 comparison against the pre-run workspace snapshot (see final task output for exact counts and hashes). All RTX 2050 raw/CSV/v1 profiles, the RTX 5060 Ti local profile, all Comparison C files, all historical V1–V4.1 files, and all `engine/`, `benchmarks/`, and `tests/` files remain unchanged. All Comparison B outputs reside strictly under `results/rtx5060ti/comparison_b/`, `graphs/rtx5060ti/comparison_b/`, and `reports/comparison_b/`.
