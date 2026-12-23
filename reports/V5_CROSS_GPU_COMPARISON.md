# Stage 5 — V5 Cross-GPU Evaluation and Comparative Analysis (RTX 2050 vs RTX 5060 Ti)

**Status:** **`COMPLETE`** — Read-only cross-GPU comparison from independently verified Stage 4C artifacts  
**Comparison Script:** [generate_v5_cross_gpu_comparison.py](file:///E:/AISD%20theory/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/scripts/generate_v5_cross_gpu_comparison.py)  
**Evidence Audit Report:** [V5_CROSS_GPU_EVIDENCE_AUDIT.md](file:///E:/AISD%20theory/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/reports/V5_CROSS_GPU_EVIDENCE_AUDIT.md)  
**Packaged Comparison Artifacts:** `artifacts/v5/cross_gpu/`  

---

## 1. Executive Summary

We evaluated the **V5 confidence-aware, hardware-specific adaptive CUDA execution framework** independently on two distinct GPUs — **NVIDIA GeForce RTX 2050 (4 GB VRAM)** and **NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)** — using the exact same `36`-configuration held-out `D_eval` matrix (`3` architectures × `B ∈ {4, 32, 128}` × `N ∈ {1, 10, 100, 1000}`, `252` raw trials per GPU) and each GPU's own frozen native calibration profile.

- **Primary Safety Objective Met on Both GPUs:** **`0 / 36` harmful CUDA Graph selections** on RTX 2050 and **`0 / 36` harmful CUDA Graph selections** on RTX 5060 Ti (`100%` Graph precision on both hardware targets).
- **Decision Accuracy:** **`72.22%` (`26/36`)** on RTX 2050 vs **`66.67%` (`24/36`)** on RTX 5060 Ti, with **`10`** and **`12`** conservative Normal CUDA fallbacks, respectively.
- **Scale-Invariant Normalized Regret (`regret / oracle_best_cost`):** Despite `6.0×` higher absolute regret on RTX 2050 (`1309.8393 ms` vs `217.3509 ms`), **mean normalized regret is nearly identical (`26.04%` vs `23.62%`)** and **median normalized regret is `0.00%` on both GPUs**.
- **Confidence & Interval Calibration:** Both GPUs produced identical confidence gating (`24 HIGH`, `0 MEDIUM`, `12 LOW`). `HIGH`-confidence Graph E2E coverage met/exceeded the 90% nominal target on both GPUs (**`95.83%`** RTX 2050, **`100.0%`** RTX 5060 Ti), whereas `HIGH`-confidence Normal CUDA coverage fell short on both (**`41.67%`** RTX 2050, **`79.17%`** RTX 5060 Ti), confirming that locally pooled batch-range conformal calibration does not guarantee 90% conditional coverage at every intermediate batch size.

---

## 2. Research Objective

Determine whether the V5 confidence-aware adaptive selector (split-conformal log-residual uncertainty intervals, strict hardware/architecture/batch-range gating, and conservative end-to-end cost dominance) generalizes across disparate GPU architectures without sharing latency distributions or recalibrating on `D_eval`.

---

## 3. Hardware and Software Environments *(Directly Measured)*

| Property | NVIDIA GeForce RTX 2050 | NVIDIA GeForce RTX 5060 Ti |
|---|---|---|
| Architecture / Compute Capability | Ampere (`8.6`) | Blackwell (`12.0`) |
| Total VRAM | `4096 MiB` (4 GB) | `16311 MiB` (16 GB) |
| NVIDIA Driver Version | `581.29` | `610.88` |
| CUDA Runtime / PyTorch | `13.0` / `2.14.1+cu130` | `13.0` / `2.14.1+cu130` |
| Python / OS | `3.14.7` / Windows 11 | `3.12.10` / Windows 11 |
| Frozen Profile SHA-256 | `EE26800B...614F681C3` | `22280D5B...3132DDB5` |

---

## 4. Evidence Integrity Audit

All manifests, frozen profile checksums, `D_eval` disjointness checks (`0` leakage), `9/9` eager-vs-Graph output validations (`max_abs_diff = 0.0`), and `36`-config / `252`-trial counts passed for both GPUs. Two RTX 5060 Ti packaging gaps were documented without alteration: (1) no consolidated `artifacts/v5/rtx5060ti/` bundle/ZIP exists, and (2) its Stage 4C-4 script is not in the synced repository. See [V5_CROSS_GPU_EVIDENCE_AUDIT.md](file:///E:/AISD%20theory/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/reports/V5_CROSS_GPU_EVIDENCE_AUDIT.md).

---

## 5. Per-GPU Evaluation Results *(Recalculated from Raw Trials & Results)*

| Metric | RTX 2050 (Recalculated) | RTX 5060 Ti (Recalculated) | Metric Type |
|---|---:|---:|---|
| Configurations / Raw Trials | `36` / `252` | `36` / `252` | Measured |
| Decision Accuracy | **26 / 36 (72.22%)** | **24 / 36 (66.67%)** | Recalculated |
| Correct Graph / Correct Normal | `9` / `17` | `10` / `14` | Recalculated |
| Harmful Graph Selections | **`0 (0.00%)`** | **`0 (0.00%)`** | Recalculated |
| Conservative Normal Selections | `10` (`6` `HIGH`, `4` `LOW`) | `12` (`6` `HIGH`, `6` `LOW`) | Recalculated |
| Graph Selection Rate / Actual Win Rate | `25.00%` / `52.78%` | `27.78%` / `61.11%` | Recalculated |
| Total Regret (ms) | `1309.8393 ms` | `217.3509 ms` | Recalculated |
| Mean Regret (ms) | `36.3844 ms` | `6.0375 ms` | Recalculated |
| Max Regret (ms) & Config | `638.8130 ms` (`cnn B=32 N=1000`, `HIGH`) | `59.4553 ms` (`mlp B=128 N=1000`, `LOW`) | Recalculated |
| Confidence Counts (`HIGH` / `MED` / `LOW`) | `24` / `0` / `12` | `24` / `0` / `12` | Measured |
| `HIGH` Normal / Graph E2E / Joint Coverage | `41.67%` / `95.83%` / `41.67%` | `79.17%` / `100.00%` / `79.17%` | Recalculated |
| Overall Normal / Graph E2E / Joint Coverage | `27.78%` / `63.89%` / `27.78%` | `52.78%` / `66.67%` / `52.78%` | Recalculated |
| Output Validation / Failures / Fallbacks | `9/9` pass / `0` / `0` | `9/9` pass / `0` / `0` | Measured |

All recalculated figures match the published Stage 4C-3/4C-4 reports (`0` discrepancies).

---

## 6. Cross-GPU Comparison Methodology

Each GPU was calibrated, frozen, and evaluated independently; **no raw latency distributions were pooled across GPUs**. To compare regret fairly across GPUs with different absolute compute speeds, we compute per-configuration **normalized regret** (a derived metric):

$$\text{normalized\_regret} = \frac{\text{regret\_ms}}{\min(T_{\text{normal}}, T_{\text{graph\_e2e}})}$$

We report both **mean** and **median** normalized regret across all `36` configurations and stratified by confidence and workload family.

---

## 7. Decision Quality Comparison

![Decision Accuracy Comparison](../graphs/v5/cross_gpu/01_decision_accuracy_comparison.png)
![Harmful vs Conservative Decisions](../graphs/v5/cross_gpu/02_harmful_vs_conservative_decisions.png)

- **Why Accuracy Alone Is Insufficient:** RTX 2050 achieved higher raw accuracy (`72.22%` vs `66.67%`), **not** because its predictions were tighter, but because `cnn_baseline B=128` and `transformer_baseline B=128` saturated RTX 2050 compute and lost Graph advantage (`0.949×–1.000×`), turning `8/12` `LOW`-confidence extrapolation fallbacks into "correct" Normal selections (vs `6/12` on RTX 5060 Ti).
- **Safety Symmetry:** Both GPUs achieved **`0` harmful Graph selections** (`100%` Graph precision), demonstrating that the conservative V5 gate transfers its zero-harm safety property across hardware generations.

---

## 8. Normalized Regret Analysis *(Derived Metric)*

![Normalized Regret Comparison](../graphs/v5/cross_gpu/03_normalized_regret_comparison.png)

| Subset | RTX 2050 Mean / Median / Max Norm. Regret | RTX 5060 Ti Mean / Median / Max Norm. Regret |
|---|---:|---:|
| **All `D_eval` (`n=36`)** | **26.04%** / **0.00%** / `294.56%` | **23.62%** / **0.00%** / `277.27%` |
| **`HIGH` Confidence (`n=24`)** | **16.49%** / **0.00%** / `133.70%` | **27.55%** / **0.00%** / `277.27%` |
| **`LOW` Confidence (`n=12`, `B=128`)** | **45.14%** / **0.00%** / `294.56%` | **15.76%** / **1.64%** / `90.66%` |

- Although RTX 2050's absolute regret (`1309.84 ms`) is `6.0×` larger than RTX 5060 Ti's (`217.35 ms`), **mean normalized regret differs by only `2.42` percentage points (`26.04%` vs `23.62%`)** and median normalized regret is `0.00%` on both GPUs.
- On `HIGH`-confidence configurations, RTX 2050 actually had **lower** mean normalized regret (`16.49%` vs `27.55%`), whereas on `LOW`-confidence `B=128`, RTX 2050 suffered a `294.56%` normalized regret spike on `mlp_baseline B=128, N=1000` (where Graph replay remained `3.946×` faster).

---

## 9. Confidence and Interval Coverage Analysis

![Confidence Distribution Comparison](../graphs/v5/cross_gpu/04_confidence_distribution_comparison.png)
![HIGH-Confidence Interval Coverage Comparison](../graphs/v5/cross_gpu/05_high_confidence_interval_coverage.png)

- **Confidence Gating:** Identical `24 HIGH` (`B ∈ {4, 32}`), `0 MEDIUM`, `12 LOW` (`B = 128`) on both GPUs.
- **Marginal 90% Target vs Empirical Coverage (`HIGH`, `n=24`):**
  - **Graph E2E:** `95.83%` (`23/24`) on RTX 2050 and `100.00%` (`24/24`) on RTX 5060 Ti — empirical target achieved on both GPUs.
  - **Normal CUDA:** `41.67%` (`10/24`) on RTX 2050 and `79.17%` (`19/24`) on RTX 5060 Ti — **below 90% on both GPUs**.
- **Joint Coverage Caveat:** Even if all three component intervals (`normal_per_replay`, `graph_per_replay`, `graph_capture_setup`) each achieved 90% marginal coverage, **three marginal 90% intervals do not imply 90% joint coverage** (by Bonferroni, simultaneous coverage is bounded below by $1 - 3(0.10) = 70\%$ under exact calibration, and locally pooled `interp_1_64` intervals are not conditionally calibrated at every individual intermediate batch size).

---

## 10. MLP / CNN / Transformer Breakdown

![Workload Normalized Regret Comparison](../graphs/v5/cross_gpu/06_workload_normalized_regret_comparison.png)
![Workload Graph Selection vs Win Rate](../graphs/v5/cross_gpu/07_workload_graph_selection_vs_win_rate.png)

| Workload | GPU | Accuracy | Graph Sel / Win % | Mean Norm. Regret | Max Regret Config |
|---|---|---:|---:|---:|---|
| **`mlp_baseline`** | RTX 2050 | `58.33%` | `33.33%` / `75.00%` | **56.87%** | `B=128 N=1000` (`LOW`, `479.19 ms`, `294.56%`) |
| **`mlp_baseline`** | RTX 5060 Ti | `58.33%` | `16.67%` / `58.33%` | **51.70%** | `B=128 N=1000` (`LOW`, `59.46 ms`, `90.66%`) |
| **`cnn_baseline`** | RTX 2050 | `66.67%` | `16.67%` / `50.00%` | **21.07%** | `B=32 N=1000` (`HIGH`, `638.81 ms`, `129.10%`) |
| **`cnn_baseline`** | RTX 5060 Ti | `66.67%` | `25.00%` / `58.33%` | **15.55%** | `B=128 N=1000` (`LOW`, `55.83 ms`, `42.29%`) |
| **`transformer_baseline`** | RTX 2050 | **`91.67%`** | `25.00%` / `33.33%` | **0.17%** | `B=32 N=1000` (`HIGH`, `84.32 ms`, `2.06%`) |
| **`transformer_baseline`** | RTX 5060 Ti | **`75.00%`** | `41.67%` / `66.67%` | **3.61%** | `B=128 N=1000` (`LOW`, `49.36 ms`, `33.81%`) |

- **Consistently Beneficial for Graph Replay:** Small-to-medium batch `mlp_baseline` (`B ∈ {4, 32}`, `N ≥ 100`) and `cnn_baseline B=4` (`N ≥ 10`) on both GPUs.
- **Preferable for Normal CUDA:** `N=1` across all `18` configurations on both GPUs (`100%` Normal win), plus compute-bound `cnn_baseline B=128` and `transformer_baseline B ∈ {32, 128}` on RTX 2050.
- **Hardware-Specific Behavior *(Interpretation)*:** On the lower-SM-count RTX 2050 (Ampere, 4 GB), `cnn_baseline` and `transformer_baseline` become compute-bound at smaller batch sizes (`B=32–128`) than on the RTX 5060 Ti (Blackwell, 16 GB), shrinking the launch-overhead fraction and shifting break-even $N^*$ higher (up to $\infty$ at `B=128`).

---

## 11. Major Failure Cases and Limitations

1. **Low `HIGH`-Confidence Normal Coverage on RTX 2050 (`41.67%`) and RTX 5060 Ti (`79.17%`):** Driven by single-round `D_fit` (`r0`) anchor drift (especially `B=16` over-prediction on RTX 2050) combined with locally pooled `interp_1_64` residuals not guaranteeing conditional coverage at `B=4` or `B=32`.
2. **Large `HIGH` Safety-Gate Miss on RTX 2050 (`cnn_baseline B=32, N=1000`, `638.8130 ms` regret):** Wide `interp_1_64` intervals rejected a genuine `1.701×` Graph speedup.
3. **Extrapolation Regret at `B=128` (`LOW`):** Deliberate policy refusal cost `528.34 ms` (`45.14%` mean normalized regret) on RTX 2050 and `175.22 ms` (`15.76%`) on RTX 5060 Ti.

---

## 12. Threats to Validity

- **Different OS/Python/Driver Stacks:** RTX 2050 used Python `3.14.7` / Driver `581.29`, while RTX 5060 Ti used Python `3.12.10` / Driver `610.88` (both used PyTorch `2.14.1+cu130` and CUDA `13.0`).
- **Limited Workload & Batch Scope:** Only `3` baseline architectures and `3` held-out batch sizes (`n=36` per GPU) were evaluated; unseen architectures (`family_only`) were not timed in `D_eval`.
- **Single-Anchor `N=100` Fitting:** Fitting `D_fit` only at `N=100` widens `D_res` residuals across `N ∈ [1, 1000]`.

---

## 13. Final Findings and Conclusion

Across two architecturally distinct GPUs (**RTX 2050 4 GB** and **RTX 5060 Ti 16 GB**), the V5 confidence-aware adaptive framework **completely eliminated harmful CUDA Graph selections (`0 / 72` combined)** while maintaining comparable normalized regret (**`26.04%` vs `23.62%` mean**, **`0.00%` median** on both). Hardware differences directly alter where kernels transition from launch-bound to compute-bound (e.g., `transformer_baseline B=32/128` on RTX 2050 vs RTX 5060 Ti), confirming that **per-hardware native calibration is essential**. Future V5 iterations should target multi-round `D_fit` anchoring and replay-regime-separated residual calibration to raise `HIGH`-confidence Normal interval coverage toward the 90% nominal target without sacrificing zero-harm safety.
