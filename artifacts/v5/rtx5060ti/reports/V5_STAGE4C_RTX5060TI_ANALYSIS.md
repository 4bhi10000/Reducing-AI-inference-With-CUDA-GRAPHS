# V5 Stage 4C-4 — RTX 5060 Ti Results Analysis & Visualization

**Status:** COMPLETE — Analysis and visualization only (zero modifications to raw calibration data, evaluation records, manifests, or the frozen profile)  
**Target Hardware:** `NVIDIA GeForce RTX 5060 Ti` (`CC 12.0`, `16,311 MiB` VRAM, driver `610.88`, CUDA runtime `13.0`, PyTorch `2.14.1+cu130`, Python `3.12.10`, `Windows-11-10.0.26300-SP0`)  
**Frozen Profile:** [profiles/rtx5060ti/v5_calibration_v2.json](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/profiles/rtx5060ti/v5_calibration_v2.json) (`SHA-256: 22280D5B800A9701532285C35BCDDC633D9F11CEC44D3E23E36A2D243132DDB5`)  
**Source Scope:** Strictly the RTX 5060 Ti V5 Stage 4C dataset (`405` calibration/eval matrix configs, `2,835` Stage 4C-1 trials, `36` held-out `D_eval` configs, `252` Stage 4C-3 evaluation trials). **Zero historical A/B/C values are merged into this analysis.**  
**Cross-Hardware Status:** **RTX 2050 V5 calibration and cross-hardware validation are still pending.** Do not generalize these single-GPU results to other GPUs, software stacks, or workloads.

---

## 1. Research Objective

This report analyses the completed **V5 confidence-aware adaptive CUDA execution framework** on the **RTX 5060 Ti** to evaluate whether split-conformal prediction intervals, strict hardware/architecture matching, batch-extrapolation gating, and a conservative end-to-end cost inequality eliminate **harmful CUDA Graph selections** on strictly held-out unseen batch sizes while quantifying the resulting conservatism and regret.

Specifically, we address nine empirical questions:
1. When do CUDA Graphs deliver a measurable end-to-end speedup?
2. When is Normal CUDA faster?
3. How does replay count `N` shift the break-even point?
4. How does capture/setup overhead reshape the optimal decision?
5. Does confidence-aware fallback reduce/eliminate harmful decisions?
6. Which architecture is hardest to predict?
7. How does local batch interpolation (`locally_pooled`) behave compared with exact-batch calibration (`exact_batch`)?
8. Where is the selector conservative, and why?
9. Are the split-conformal prediction intervals empirically calibrated on held-out `D_eval`?

---

## 2. Experimental Hardware, Software & Provenance Verification

All source manifests were independently re-verified via Python `hashlib.sha256` **before** generating any metrics or figures:

| Artifact | Manifest Verified | Key SHA-256 |
|---|---|---|
| Stage 4C-1 Calibration Dataset (`results/v5/rtx5060ti/`) | **`6 / 6` PASS** | `raw/v5_raw_trials.csv`: `33E3F3903035111F528526614AA23AD7762473A00F772B304B3D917CB4F8C0EE` |
| Stage 4C-2 Frozen Profile (`profiles/rtx5060ti/`) | **`4 / 4` PASS** | `v5_calibration_v2.json`: `22280D5B800A9701532285C35BCDDC633D9F11CEC44D3E23E36A2D243132DDB5` |
| Stage 4C-3 Evaluation Outputs (`results/v5/rtx5060ti/evaluation/`) | **`8 / 8` PASS** | `d_eval_manifest.json`: `DCD4B1B4F59D63D72EBACC3A3092072150E3AD02BCC2C46902CA7076CCC35351` |

Reference stage reports:
- [V5_STAGE4C_RTX5060TI_CALIBRATION.md](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/reports/V5_STAGE4C_RTX5060TI_CALIBRATION.md) (`405/405` configs, `2,835` raw trials, `313.49 s`, `COMPLETE`)
- [V5_STAGE4C_RTX5060TI_PROFILE.md](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/reports/V5_STAGE4C_RTX5060TI_PROFILE.md) (`schema_version=2`, `frozen: true`, `D_eval` excluded at read time)
- [V5_STAGE4C_RTX5060TI_EVALUATION.md](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/reports/V5_STAGE4C_RTX5060TI_EVALUATION.md) (`36/36` held-out configs, `252` trials, `0` failures/OOMs)

---

## 3. Methodology, Calibration Design, Evaluation Design & Decision Rule

### 3.1 Measurement Protocol
- **Output Clone Policy:** `symmetric_no_clone` across `D_fit`, `D_res`, and `D_eval`.
- **Warmup & Trials:** `warmup=50`, `post_capture_warmup=3`, `trials=7` alternating (`normal->graph` / `graph->normal`), `seed=42`.
- **End-to-End Cost Convention:** Normal CUDA total cost = `normal_wall_ms`; CUDA Graph end-to-end cost = `capture_time_ms + graph_cached_wall_ms`.
- **Output Equivalence:** One-time controlled `eager_vs_graph_assert_close` (`rtol=1e-4, atol=1e-5`) passed `9/9` `(variant, batch_size)` `D_fit` pairs and `9/9` `D_eval` pairs (`max_abs_diff = 0.0`).
- **Pre-Timing Lock:** All `36` V5 decisions were locked in `v5_deval_decisions_locked.json` **before** executing any `D_eval` GPU timing.

### 3.2 Calibration & Held-Out Matrix (`exact_per_batch`)

| Partition | Configs | Trials | Architectures | Batch Sizes | Replay Counts (`N`) | Role |
|---|---:|---:|---|---|---|---|
| `D_fit` | `9` | `63` | `mlp/cnn/transformer_baseline` | `1, 16, 64` | `100` | Anchor point estimates (`r0`) |
| `D_res` (`exact_batch`) | `270` | `1,890` | Same 3 | `1, 16, 64` | `1, 5, 10, 15, 20, 30, 50, 100, 300, 1000` × `3` rounds | `n=30` independent obs per arch × batch × component |
| `D_res` (`locally_pooled`) | `90` | `630` | Same 3 | `2, 6, 8, 12, 24, 48` | `1, 10, 20, 100, 1000` × `1` round | `n=30` pooled obs per arch × component (`[1, 64]`) |
| `D_eval` (held out) | `36` | `252` | Same 3 | **`4, 32, 128`** | `1, 10, 100, 1000` | Strictly unseen evaluation (`0` overlap with `D_fit`/`D_res`) |

### 3.3 Mathematical Decision Rule (Split-Conformal + Conservative Gate)

For each separate component $c \in \{\text{normal\_per\_replay},\ \text{graph\_per\_replay},\ \text{graph\_capture\_setup}\}$ with $n \ge N_{\min} = 30$ independent log-space residuals $r_i = \ln(y_i / \hat{y}_i)$:

$$k = \lceil (n + 1) \times 0.90 \rceil = 28 \quad (\text{at } n = 30,\ \text{0-indexed } |r|_{(27)})$$

$$F_c = \exp\!\left(|r|_{(k)}\right), \qquad [\hat{y}_c^-, \hat{y}_c^+] = \left[\hat{y}_c / F_c,\ \hat{y}_c \cdot F_c\right]$$

Total end-to-end cost bounds and safety margin:

$$T_{\text{normal,lower}}(N) = N \cdot L_{\text{normal}}^-, \qquad T_{\text{graph,upper}}(N) = C_{\text{setup}}^+ + N \cdot L_{\text{graph}}^+, \qquad M(N) = 0.05 \cdot T_{\text{normal,lower}}(N)$$

CUDA Graph is selected **only if** confidence is `HIGH` (native hardware match, exact/interpolated validated architecture & batch range, all 3 component intervals valid with $n \ge 30$, output validation passed) **and**:

$$T_{\text{graph,upper}}(N) + M(N) < T_{\text{normal,lower}}(N)$$

Otherwise, the executor selects `Normal CUDA`. This gate is a **heuristic safety rule**, not a formal simultaneous decision guarantee.

---

## 4. Quantitative Results Tables

### 4.1 Overall & Confidence-Stratified Held-Out Metrics (`n=36`)

| Subset | `n` | Correct (%) | Correct G / N | Harmful G | Conservative N | Graph Sel % | Actual G Win % | Total Regret (ms) | Mean (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All `D_eval`** | 36 | **24 (66.67%)** | 10 / 14 | **0** | 12 | 27.78% | 61.11% | **217.3509** | 6.0375 | 59.4553 |
| **`HIGH` (`B ∈ {4, 32}`)** | 24 | **18 (75.00%)** | 10 / 8 | **0** | 6 | 41.67% | 66.67% | **42.1335** | 1.7556 | 21.6533 |
| **`LOW` (`B = 128`, extrap.)** | 12 | **6 (50.00%)** | 0 / 6 | **0** | 6 | 0.00% | 50.00% | **175.2174** | 14.6014 | 59.4553 |
| **`MEDIUM`** | 0 | — | — | — | — | — | — | — | — | — |

### 4.2 Empirical Break-Even & Speedup Matrix (`D_eval`, 9 Variant × Batch Pairs)

Per-replay latencies $L_n, L_g$ and capture overhead $C_{\text{setup}}$ are taken from measured `N=100` rows; $N^* = C_{\text{setup}} / (L_n - L_g)$ is the **derived empirical break-even point**.

| Architecture | `B` | $L_n$ (µs) | $L_g$ (µs) | $C_{\text{setup}}$ (ms) | Empirical $N^*$ | E2E `N=1` | E2E `N=10` | E2E `N=100` | E2E `N=1000` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlp_baseline` | 4 | 117.7 | 17.8 | 1.339 | **13.4** | 0.210× | 0.911× | 3.773× | 5.614× |
| `mlp_baseline` | 32 | 144.7 | 37.8 | 1.327 | **12.4** | 0.116× | 1.002× | 2.835× | 3.779× |
| `mlp_baseline` | 128 | 126.6 | 61.7 | 1.326 | **20.4** | 0.124× | 0.761× | 1.688× | 1.907× |
| `cnn_baseline` | 4 | 396.0 | 50.2 | 1.880 | **5.4** | 0.174× | 1.242× | 5.739× | 6.571× |
| `cnn_baseline` | 32 | 368.7 | 123.3 | 2.884 | **11.8** | 0.306× | 0.956× | 2.423× | 2.805× |
| `cnn_baseline` | 128 | 454.1 | 404.8 | 2.197 | **44.5** | 0.175× | 0.722× | 1.064× | 1.137× |
| `transformer_baseline` | 4 | 709.1 | 109.2 | 2.297 | **3.8** | 0.367× | 2.499× | 5.365× | 5.764× |
| `transformer_baseline` | 32 | 696.2 | 255.3 | 3.049 | **6.9** | 0.217× | 1.338× | 2.436× | 2.504× |
| `transformer_baseline` | 128 | 840.5 | 780.2 | 3.351 | **55.6** | 0.207× | 0.794× | 1.033× | 1.062× |

### 4.3 Residual & Expansion-Factor Comparison (`exact_batch` vs `locally_pooled`, `n=30, k=28`)

| Architecture | Group | Pooling Mode | `F_N` | `F_G` | `F_S` | `D_res` med $\|r\|$ (`N`/`G`/`S`) |
|---|---|---|---:|---:|---:|---|
| `mlp_baseline` | `exact_b1` / `b16` / `b64` | `exact_batch` | `2.649 / 2.143 / 2.084` | `2.804 / 1.894 / 1.682` | `1.491 / 1.812 / 1.465` | `0.198 / 0.052 / 0.315` *(all 3)* |
| `mlp_baseline` | `interp_1_64` | `locally_pooled` | `1.593` | `1.846` | `1.775` | `0.186 / 0.256 / 0.395` |
| `cnn_baseline` | `exact_b1` / `b16` / `b64` | `exact_batch` | `2.294 / 1.639 / 1.295` | `1.705 / 1.469 / 1.111` | `1.812 / 1.761 / 1.335` | `0.216 / 0.030 / 0.366` *(all 3)* |
| `cnn_baseline` | `interp_1_64` | `locally_pooled` | `1.869` | `1.596` | `1.714` | `0.372 / 0.050 / 0.430` |
| `transformer_baseline` | `exact_b1` / `b16` / `b64` | `exact_batch` | `1.456 / 1.892 / 1.733` | `1.495 / 1.240 / 1.095` | `1.372 / 1.345 / 1.385` | `0.219 / 0.021 / 0.138` *(all 3)* |
| `transformer_baseline` | `interp_1_64` | `locally_pooled` | `1.365` | `1.536` | `1.314` | `0.133 / 0.218 / 0.175` |

### 4.4 True Point-Prediction Error on Held-Out `D_eval` (`HIGH`, `B ∈ {4, 32}`, `n=8` per Arch)

| Architecture | Normal med $\|r\|$ (med $r$) | Graph Replay med $\|r\|$ (med $r$) | Capture Setup med $\|r\|$ (med $r$) | Graph E2E med $\|r\|$ |
|---|---:|---:|---:|---:|
| `mlp_baseline` | `0.126` (`-0.059`) | **`0.358`** (`+0.183`) | `0.347` (`-0.347`) | `0.308` |
| `cnn_baseline` | **`0.492`** (`-0.349`) | `0.045` (`+0.013`) | `0.359` (`-0.359`) | `0.240` |
| `transformer_baseline` | `0.171` (`-0.163`) | `0.069` (`+0.069`) | `0.133` (`-0.039`) | **`0.055`** |

*(Negative median $r = \ln(y/\hat{y})$ indicates the predictor over-estimated actual latency; positive indicates under-estimation.)*

### 4.5 Trial-to-Trial Variability (`D_eval`, Median CV% Across 7 Alternating Trials)

| `N` | Normal CUDA Median CV% (Max) | CUDA Graph E2E Median CV% (Max) |
|---:|---:|---:|
| **1** | **25.95%** (`78.97%`) | **0.47%** (`2.12%`) |
| **10** | 7.64% (`52.93%`) | 1.11% (`7.54%`) |
| **100** | 7.31% (`22.86%`) | 1.61% (`2.62%`) |
| **1000** | 4.92% (`5.95%`) | 0.73% (`8.92%`) |

---

## 5. Visualizations (All 15 Graphs — `graphs/v5/rtx5060ti/`)

1. **Normal CUDA vs CUDA Graph End-to-End Latency**
   ![Normal vs Graph E2E Latency](../graphs/v5/rtx5060ti/01_normal_vs_graph_e2e_latency.png)
2. **Latency vs Replay Count**
   ![Latency vs Replay Count](../graphs/v5/rtx5060ti/02_latency_vs_replay_count.png)
3. **Graph Capture/Setup Overhead**
   ![Graph Capture Setup Overhead](../graphs/v5/rtx5060ti/03_graph_capture_setup_overhead.png)
4. **Graph Replay Latency vs Normal CUDA Latency**
   ![Graph Replay vs Normal Latency](../graphs/v5/rtx5060ti/04_graph_replay_vs_normal_latency.png)
5. **Predicted vs Actual Latency (`HIGH`, `B ∈ {4, 32}`)**
   ![Predicted vs Actual Latency](../graphs/v5/rtx5060ti/05_predicted_vs_actual_latency.png)
6. **Prediction Interval Coverage (`HIGH`, `B ∈ {4, 32}`)**
   ![Prediction Interval Coverage](../graphs/v5/rtx5060ti/06_prediction_interval_coverage.png)
7. **Decision Accuracy by Architecture**
   ![Decision Accuracy by Architecture](../graphs/v5/rtx5060ti/07_decision_accuracy_by_architecture.png)
8. **Decision Accuracy by Batch Size**
   ![Decision Accuracy by Batch Size](../graphs/v5/rtx5060ti/08_decision_accuracy_by_batch_size.png)
9. **Decision Accuracy by Replay Count**
   ![Decision Accuracy by Replay Count](../graphs/v5/rtx5060ti/09_decision_accuracy_by_replay_count.png)
10. **Harmful vs Conservative Decisions**
    ![Harmful vs Conservative Decisions](../graphs/v5/rtx5060ti/10_harmful_vs_conservative_decisions.png)
11. **Regret by Architecture**
    ![Regret by Architecture](../graphs/v5/rtx5060ti/11_regret_by_architecture.png)
12. **Regret by Replay Count**
    ![Regret by Replay Count](../graphs/v5/rtx5060ti/12_regret_by_replay_count.png)
13. **HIGH / MEDIUM / LOW Confidence Distribution**
    ![Confidence Distribution](../graphs/v5/rtx5060ti/13_confidence_distribution.png)
14. **Graph Selection Rate vs Actual Graph-Win Rate**
    ![Graph Selection vs Actual Win Rate](../graphs/v5/rtx5060ti/14_graph_selection_vs_actual_win_rate.png)
15. **GPU Memory & Utilization During Evaluation**
    ![GPU Memory and Utilization](../graphs/v5/rtx5060ti/15_gpu_memory_and_utilization.png)

---

## 6. Research Interpretation (Measured Findings vs Explanations)

### 6.1 When CUDA Graphs Deliver a Measurable Benefit vs When Normal CUDA Wins
- **Measured finding:** Excluding capture overhead, cached CUDA Graph replay was **faster than Normal CUDA on all `36/36` configurations** (replay-only speedup `1.067×–7.889×`, median `2.734×–2.989×`). Including capture overhead (`1.12–4.21 ms`), however, **Normal CUDA won `14/36` configurations**: all `9/9` at `N=1` (`0.116×–0.367×`), `5/9` at `N=10` (with `mlp_baseline B=32, N=10` effectively tied at `1.002×`, `0.183%` difference), and `0/9` at `N ∈ {100, 1000}`.
- **Measured finding:** Capture cost accounted for **`93.1%`** (median) of Graph E2E at `N=1`, **`64.6%`** at `N=10`, **`17.7%`** at `N=100`, and **`1.9%`** at `N=1000`.
- **Explanation:** On the RTX 5060 Ti, Python/driver launch overhead dominates small-batch, multi-kernel eager execution. Capturing amortizes those launches into a single replay, but the fixed `~1.3–3.4 ms` capture cost requires multiple replays to pay back. At `B=128`, kernels become more compute-bound, shrinking the per-replay saving (`L_n - L_g`) and pushing break-even $N^*$ from `3.8–13.4` (`B=4`) up to **`20.4–55.6` (`B=128`)**.

### 6.2 Does Confidence-Aware Fallback Eliminate Harmful Decisions?
- **Measured finding:** **`0/36` harmful CUDA Graph selections** and **`0/24` confident (`HIGH`) harmful selections**. Graph precision was **`10/10 = 100%`** (`2.436×–6.571×` actual speedup on every selected Graph).
- **Measured finding:** This zero-harm property came at the cost of **`12` conservative Normal CUDA decisions** (`217.3509 ms` total regret), of which **`175.2174 ms` (`80.6%`)** came strictly from deliberate extrapolation refusal at `B=128` (`LOW`, `BATCH_EXTRAPOLATED`), and **`42.1335 ms` (`19.4%`)** came from `HIGH` safety-margin gating at `B ∈ {4, 32}` (1 of which is effectively tied `<1%`).
- **Interpretation:** Separating safety (`LOW` fallback outside validated domain) from cost dominance (`T_g^+ + M < T_n^-`) produced zero false positives, though at a measurable recall penalty (`10/22 = 45.5%` overall Graph recall; `10/16 = 62.5%` on `HIGH` configs).

### 6.3 Which Architecture Is Most Difficult to Predict?
- **Measured finding (calibration `D_res`):** `mlp_baseline` showed the widest `exact_batch` conformal factors (`exact_b1`: `F_N = 2.649, F_G = 2.804`; `exact_b16`: `F_N = 2.143, F_G = 1.894`). Across `locally_pooled` (`interp_1_64`), `cnn_baseline` had the largest Normal residual spread (`med |r| = 0.372`, `F_N = 1.869`), and `mlp_baseline` had the largest Graph replay residual spread (`med |r| = 0.256`, `F_G = 1.846`).
- **Measured finding (held-out `D_eval` `HIGH`):** `cnn_baseline` had the largest Normal point-prediction error (`med |r| = 0.492`, median signed `-0.349`, systematic over-prediction), while `mlp_baseline` had the largest Graph replay error (`med |r| = 0.358`) and widest variance at `N=1`. `transformer_baseline` was consistently easiest to predict (`D_eval` `G_e2e med |r| = 0.055`, `F_N = 1.365`, `F_S = 1.314`).
- **Hypothesis:** Sub-`50 µs` MLP kernels are disproportionately sensitive to CPU scheduling jitter and unamortized `N=1` launch cost (confirmed by `Normal CV%` reaching `25.95%` median / `78.97%` max at `N=1`), while Transformer's longer, more regular kernel sequence yields tighter log-space ratios.

### 6.4 Exact-Batch vs Locally Pooled Interpolation
- **Measured finding (`D_res`):** For `graph_per_replay`, `exact_batch` residuals are **`1.7×–10.4×` tighter** than `locally_pooled` residuals across all three architectures (`0.021–0.052` vs `0.050–0.256`).
- **Measured finding (`D_res` vs `N`):** Pooled across `D_res`, `graph_per_replay` `med |r|` drops **`33×`** from `N=1` (`0.495`) to `N=50–100` (`0.015`), because `D_fit` fits per-replay cost solely at `N=100`.
- **Explanation:** Mixing `N=1` and `N=1000` into one residual distribution against an `N=100` anchor artificially inflates $F_G$ at moderate/large $N$ (`100–1000`), directly causing the conservative misses at `mlp_baseline B ∈ {4, 32}, N=100` (which missed the gate by only `+0.299 ms` and `+0.204 ms`, respectively).

### 6.5 Where Is the Selector Conservative?
- **`B=128` (`LOW`, `BATCH_EXTRAPOLATED`):** `6/6` Graph-optimal configs (`N ∈ {100, 1000}`) fell back to Normal (`175.22 ms` regret; `80.6%` of total). This is intentional policy behavior because `B=128 > 64` lies outside the calibrated `[1, 64]` range.
- **`HIGH` `N ∈ {10, 100}` (`NORMAL_BELOW_SAFETY_MARGIN`):** `5` substantive misses (`42.13 ms` regret) plus `1` effectively tied config (`mlp_baseline B=32, N=10`, `0.0028 ms`). Both `N=1` (`6/6`) and `N=1000` (`6/6`) on `HIGH` were `100%` accurate with `0.00 ms` regret.

### 6.6 Are the Prediction Intervals Empirically Calibrated?
- **Measured finding (`D_eval` `HIGH`, `n=24`):**
  - **Graph E2E total cost:** `24/24` (**100.0%**) — conservative across both `B=4` (`12/12`) and `B=32` (`12/12`).
  - **Normal CUDA total cost:** `19/24` (**79.2%**) — **below the 90% nominal marginal target**.
  - **Batch-stratified split:** `B=32` achieved **`12/12` (100.0%)** on both components and jointly; **`B=4` dropped to `7/12` (58.3%) on Normal CUDA** (`4` slight over-predictions where actual Normal was *faster* than the lower bound, plus `1` under-prediction: `mlp_baseline B=4, N=1`, `0.363 ms` vs `[0.088, 0.222] ms`).
  - **Joint coverage:** `19/24` (**79.2%**), above the Bonferroni `70%` bound (note small sample `n=24`).
- **Interpretation:** This empirically confirms the theoretical caveat stated in `reports/V5_DESIGN.md`: **locally pooled batch-range conformal calibration does not guarantee 90% marginal coverage at every individual intermediate batch size**, even when the pooled calibration sample satisfies `n = 30`.

---

## 7. Limitations & Threats to Validity

1. **Single-GPU Scope (External Validity):** All measurements come from one `NVIDIA GeForce RTX 5060 Ti` (`CC 12.0`, PyTorch `2.14.1+cu130`). **RTX 2050 V5 calibration and cross-hardware validation remain pending.** Nothing in this report establishes cross-GPU generalization.
2. **Small Held-Out Sample (`n=36` total, `n=24` `HIGH`):** Coverage percentages on `B=4` (`n=12`) or per-architecture (`n=8`) carry wide binomial sampling uncertainty.
3. **Single-Anchor Replay-Count Fitting (`N=100`):** Fitting `D_fit` exclusively at `N=100` inflates `D_res` residuals at `N=1`, widening intervals at `N ∈ {10, 100}` (hypothesis: conditioning or separating `N`-regimes could tighten intervals without lowering $N_{\min}$).
4. **System-Wide Memory Telemetry Only:** `gpu_telemetry_1hz.csv` records `nvidia-smi` system-wide `memory.used` (`1,179–1,470 MiB`, peak `9.0%` of `16,311 MiB`), **not** per-config PyTorch allocator peaks (`torch.cuda.max_memory_allocated` / `max_memory_reserved`).
5. **Architecture Coverage:** Evaluation covers only the 3 baseline architectures (`mlp_baseline`, `cnn_baseline`, `transformer_baseline`); unseen architectures (`family_only`) were unit-tested for `LOW` fallback during Stage 4C-2 but not timed in `D_eval`.
6. **Non-Overlapping Batch Split vs Tuple Reuse in `D_fit`/`D_res`:** `D_eval` (`B ∈ {4, 32, 128}`) has zero overlap with `D_fit` and `D_res` by both `observation_id` and `(variant, B, N)` tuple. `D_fit` (`r0`) and `D_res` (`r1–r3`) have zero `observation_id` overlap but share 9 `(variant, B ∈ {1, 16, 64}, N=100)` tuples by design across independent model-instantiation rounds.
7. **Thermal & Clock Drift:** Telemetry recorded `48–71 °C` and `2,610–2,812 MHz` SM clocks across the `46 s` run; alternating trial order mitigates monotonic drift within a config but cannot eliminate all cross-config thermal effects.

---

## 8. Integrity Verification

- **Source Checksums Verified Before Analysis:** Calibration manifest (`6/6`), Evaluation manifest (`8/8`), Frozen profile manifest (`4/4`) all **PASS**.
- **Historical Isolation:** No legacy A/B/C CSV/JSON results or RTX 2050 profiles were read or merged into any calculation or graph.
- **No `D_eval` Leakage:** Provenance in the frozen profile confirms `d_eval_excluded_config_count: 36`, `d_eval_excluded_trial_count: 252`, `d_eval_batches_excluded: [4, 32, 128]`.
- **No Modifications to Existing Data:** Only new files created are the 15 PNGs in `graphs/v5/rtx5060ti/` and this report (`reports/V5_STAGE4C_RTX5060TI_ANALYSIS.md`).

---

## 9. Conclusion & Future Work

On the RTX 5060 Ti held-out `D_eval` benchmark (`36` unseen-batch configurations), **V5 achieved zero harmful CUDA Graph selections (`0/36`, `0/24` `HIGH`)**, **`100%` Graph precision (`10/10` selections genuinely faster, `2.436×–6.571×`)**, and **`100%` accuracy at `HIGH` `N=1` and `N=1000`**. Its `217.3509 ms` total regret is cleanly explained: `80.6%` (`175.22 ms`) from deliberate extrapolation refusal at `B=128` (`LOW`), and `19.4%` (`42.13 ms`) from wide `locally_pooled` conformal intervals rejecting moderate-margin Graph wins at `N ∈ {10, 100}`.

### Recommended Future Work
1. **RTX 2050 V5 Calibration & Cross-Hardware Validation (Pending):** Run Stage 4D fresh native V5 calibration on the RTX 2050 (`4 GB` VRAM) and test both native RTX 2050 evaluation and cross-GPU transfer (`MEDIUM` cap) before claiming multi-GPU robustness.
2. **Replay-Regime-Aware Residual Calibration:** Evaluate a separately versioned `v3` schema separating small-$N$ (`N ≤ 10`) from amortized-$N$ (`N ≥ 30`) residual distributions (or modelling `C_launch + N·L_steady`) to reduce conservatism at `N=100` without relaxing $N_{\min}=30$.
3. **Expanded Validated Batch Range:** Add `B=128` anchors (where safe for target VRAM) in a future separately versioned profile if large-batch Graph speedups matter for deployment.
4. **Per-Config PyTorch Allocator Telemetry:** Log `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` alongside `nvidia-smi` telemetry in future collection scripts.
5. **Larger Held-Out Evaluation & Unseen Architectures:** Evaluate on additional intermediate batch sizes and unseen architecture variants to tighten binomial confidence bounds on empirical interval coverage.
