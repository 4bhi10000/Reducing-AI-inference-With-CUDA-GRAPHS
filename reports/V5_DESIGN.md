# V5 Mathematical Specification, Module Contracts & Test Specification

**Phase:** V5 — Confidence-Aware, Hardware-Specific Adaptive CUDA Execution  
**Schema Version:** `2.0` (`v5_profile_v2`)  
**Status:** Finalized Stage 2 design specification (documentation only — no V5 Python modules implemented).  
**Companion Documents:**
- Data schemas: [V5_DATA_CONTRACTS.md](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/reports/V5_DATA_CONTRACTS.md)
- Collection protocol: [V5_CALIBRATION_PROTOCOL.md](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/reports/V5_CALIBRATION_PROTOCOL.md)
- Stage 1 audit: [V5_ARCHITECTURE_AUDIT.md](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/reports/V5_ARCHITECTURE_AUDIT.md)

---

## 1. Mathematical Equations & Notation

Let $N \in \mathbb{Z}_{\ge 1}$ denote `expected_replays`, and for any workload configuration $w$ on hardware $h$, let the three latency components (all in milliseconds, strictly finite and $> 0$) be:

- $L_{\text{normal}}(w, h)$: Normal eager CUDA per-replay latency (ms/replay)
- $L_{\text{graph}}(w, h)$: CUDA Graph per-replay latency including `static_input.copy_()` (ms/replay)
- $C_{\text{setup}}(w, h)$: CUDA Graph one-time capture/setup cost (ms)

Predicted point estimates from the calibration profile are denoted $\hat{L}_{\text{normal}}, \hat{L}_{\text{graph}}, \hat{C}_{\text{setup}}$, and independently measured ground-truth observations are denoted $L_{\text{normal}}, L_{\text{graph}}, C_{\text{setup}}$.

---

## 2. Multiplicative Log-Space Residual Estimation

For each latency component $c \in \{\text{normal\_per\_replay}, \text{graph\_per\_replay}, \text{graph\_capture\_setup}\}$ independently:

1. **Strict positivity & finiteness guard:** Every pair $(y_i, \hat{y}_i)$ in the residual set must satisfy:
   $$y_i \in \mathbb{R}, \quad \hat{y}_i \in \mathbb{R}, \quad \text{isfinite}(y_i), \quad \text{isfinite}(\hat{y}_i), \quad y_i > 0, \quad \hat{y}_i > 0$$
   Any violation marks the residual invalid (must be rejected with `INVALID_LATENCY` / `INVALID_INTERVAL`; never clamped silently).

2. **Log-space multiplicative residual:**
   $$r_i^{(c)} = \ln\!\left(\frac{y_i^{(c)}}{\hat{y}_i^{(c)}}\right)$$

   Log-space multiplicative residuals are scale-invariant across latencies spanning `0.03 ms` (`MLP B=1`) to `800+ ms` (`Transformer B=128, N=1000`), avoiding the distortion of constant additive ms errors.

3. **Finite-sample `split_conformal` quantile & expansion factor:**
   Sort the absolute residuals in ascending order (1-indexed):
   $$\left|r^{(c)}\right|_{(1)} \le \left|r^{(c)}\right|_{(2)} \le \dots \le \left|r^{(c)}\right|_{(n)}$$
   For target marginal coverage $1 - \alpha = 0.90$ ($\alpha = 0.10$), compute the finite-sample order-statistic rank:
   $$k = \left\lceil (n + 1) \times 0.90 \right\rceil$$
   - At $n = 30$: $k = \lceil 31 \times 0.90 \rceil = \lceil 27.9 \rceil = 28$, so $q^{(c)} = \left|r^{(c)}\right|_{(28)}$ (0-indexed: `sorted_abs_r[27]`).
   - **If $k > n$** (e.g., for $\alpha = 0.10$ when $n \le 8$, where $\lceil 9 \times 0.90 \rceil = 9 > 8$, or for extreme $\alpha$): **do not silently clamp $k$ to $n$.** The finite-sample quantile is formally $+\infty$ (undefined finite bound); set `q_abs_log = None`, `expansion_factor = None`, `interval_valid = False`, `confidence = LOW`, and fall back to `Normal CUDA` (`INSUFFICIENT_CALIBRATION` when $n < 30$, else `INVALID_INTERVAL`).
   - Otherwise ($k \le n$):
     $$q^{(c)} = \left|r^{(c)}\right|_{(k)}, \qquad F^{(c)} = \exp\!\left(q^{(c)}\right) \ge 1.0$$

   *Required metadata:* Record `quantile_method = "split_conformal"`, `quantile_level = 0.90`, `conformal_rank_k = k`, and `n_observations = n` in every `ResidualDistribution`.

   *Coverage caveat:* Marginal 90% split-conformal coverage holds **only under exchangeability** between calibration residuals and future observations. Component-wise marginal coverage across three separate components does **not** imply 90% simultaneous joint coverage across `(normal_per_replay, graph_per_replay, graph_capture_setup)` (under Bonferroni, three 90% marginal intervals correspond to at least $1 - 3 \times 0.10 = 70\%$ joint coverage even if exchangeability held).

---

## 3. Prediction Interval Construction

For each component $c$ with point prediction $\hat{y}^{(c)} > 0$ and expansion factor $F^{(c)} \ge 1$:

$$\text{lower}^{(c)} = \frac{\hat{y}^{(c)}}{F^{(c)}}, \qquad \text{upper}^{(c)} = \hat{y}^{(c)} \cdot F^{(c)}$$

Invariants checked at runtime:
- $0 < \text{lower}^{(c)} \le \hat{y}^{(c)} \le \text{upper}^{(c)} < \infty$
- All three bounds are finite floats (`math.isfinite`).
- Any violation sets `interval_valid = False` and forces `LOW` confidence + `Normal CUDA` fallback (`INVALID_INTERVAL`).

---

## 4. Residual Sample Requirements

- **Threshold:** `N_MIN = 30` **independent out-of-sample** residual observations **per applicable calibration group** (separately for each of `normal_per_replay`, `graph_per_replay`, `graph_capture_setup`).
- **Independence rule:** Repeated timing trials of the same configuration used to compute the anchor median $\hat{y}$ **must not** be counted as independent out-of-sample prediction residuals.
- **Insufficient-sample behavior:** If $n^{(c)} < 30$ for **any** of the three components:
  - `confidence = LOW`
  - `selected_strategy = "Normal CUDA"`
  - `reason_code = INSUFFICIENT_CALIBRATION`
- **No fabrication / no leakage:** Missing residuals are never synthesized, defaulted to zero, or borrowed from evaluation CSVs (A/B/C).

---

## 5. Total Cost Intervals

For expected replay count $N \in \mathbb{Z}_{\ge 1}$ (validated and propagated end-to-end into `execute()`):

$$T_{\text{graph\_upper}}(N) = C_{\text{setup\_upper}} + N \cdot L_{\text{graph\_upper}}$$

$$T_{\text{normal\_lower}}(N) = N \cdot L_{\text{normal\_lower}}$$

For complete explainability logging, the engine also records point and complementary bounds:

$$T_{\text{graph\_lower}}(N) = C_{\text{setup\_lower}} + N \cdot L_{\text{graph\_lower}}, \qquad T_{\text{normal\_upper}}(N) = N \cdot L_{\text{normal\_upper}}$$

$$\hat{T}_{\text{graph}}(N) = \hat{C}_{\text{setup}} + N \cdot \hat{L}_{\text{graph}}, \qquad \hat{T}_{\text{normal}}(N) = N \cdot \hat{L}_{\text{normal}}$$

---

## 6. Conservative Decision Inequality & Safety Margin

Safety margin:

$$M(N) = 0.05 \cdot T_{\text{normal\_lower}}(N)$$

**CUDA Graph selection rule:** Select `CUDA Graph` **if and only if ALL** of the following hold:
1. Valid hardware profile loaded (`EXACT_NATIVE`).
2. Architecture identity matches calibrated descriptor (not family-only similarity).
3. Batch size is within validated anchor range (not extrapolated).
4. Residual count $n^{(c)} \ge 30$ for all three components in the applicable calibration group.
5. All prediction intervals are valid, finite, positive, and ordered.
6. `confidence == HIGH`.
7. **Conservative inequality:**
   $$T_{\text{graph\_upper}}(N) + M(N) < T_{\text{normal\_lower}}(N)$$
   *(Equivalently: $T_{\text{graph\_upper}}(N) < 0.95 \cdot T_{\text{normal\_lower}}(N)$.)*
8. Compatibility dry-run, graph capture, and output equivalence check succeed at execution time.

Otherwise, select `Normal CUDA` and emit the most specific explainability `reason_code`.

---

## 7. Confidence Eligibility Rules

| Level | Necessary Conditions | Eligible to Select `CUDA Graph`? |
|---|---|---|
| **`HIGH`** | `EXACT_NATIVE` hardware match **AND** exact hierarchical architecture match (`workload_family`, `model_signature`, `architecture_variant`, `input_shape` or validated interpolation region) **AND** batch in calibrated range **AND** all 3 residual groups have $n \ge 30$ independent out-of-sample residuals **AND** all intervals valid **AND** profile not transferred | **Yes** (only if inequality + margin pass) |
| **`MEDIUM`** | Valid intervals + $n \ge 30$ residuals, **but** one of: `SAME_GPU_DIFF_SW` minor software difference, `CROSS_GPU_TRANSFER` with explicit `--allow-transfer` + transfer-specific residuals, or validated regional interpolation lacking exact-config confirmation | **No** (conservative `Normal CUDA` fallback) |
| **`LOW`** | Missing profile, hardware mismatch (`allow_transfer=False`), any residual group $n < 30$, invalid latency/interval, extrapolated batch size, unseen architecture (family-only match), or legacy schema-v1 profile without residuals | **No** (conservative `Normal CUDA` fallback) |

---

## 8. Hardware Transfer Restrictions

- Hardware matching classifies `(source_hw, target_hw)` as one of:
  - `EXACT_NATIVE`: `device_type`, `gpu_name`, `compute_capability`, `total_vram_mb`, `pytorch_version`, `cuda_runtime_version` match strictly (plus optional `driver_version` warning if recorded and different).
  - `SAME_GPU_DIFF_SW`: Physical GPU matches (`gpu_name`, `compute_capability`, `total_vram_mb`), software differs (`pytorch_version` or `cuda_runtime_version`). Max confidence: `MEDIUM`.
  - `CROSS_GPU_TRANSFER`: Physical GPU differs. **Hard cap: cannot produce `HIGH` confidence.** Requires explicit `allow_transfer=True`; otherwise rejected with `HARDWARE_MISMATCH`.
  - `UNKNOWN`: Missing or malformed hardware metadata. Forced `LOW`.
- Legacy 9-anchor profiles (`profiles/rtx2050/extended_anchors_v1.json`, `profiles/rtx5060ti/extended_anchors.json`) remain preserved read-only and **always** report `n_residuals = 0` → `LOW` confidence (`INSUFFICIENT_CALIBRATION`).

---

## 9. Interpolation, Extrapolation & Architecture Matching Policy

### Batch-Size Calibration, Interpolation & Residual Pooling Policy
- **Exact anchor batch** ($B \in \mathcal{B}_{\text{anchor}}$): Always return the exact anchor measurement (no `np.polyfit` distortion at boundary anchors `B=1` and `B=64`).
- **Interpolated batch** ($\min \mathcal{B}_{\text{anchor}} < B < \max \mathcal{B}_{\text{anchor}}$): Piecewise linear interpolation between bracketing anchors $[B_{\text{low}}, B_{\text{high}}]$ is permitted. Interpolation alone **does not** establish `HIGH`.
- **Local interpolation neighbourhood residual pooling (strict rules):** Residual pooling across a local interpolation neighbourhood $[B_{\text{pool\_min}}, B_{\text{pool\_max}}]$ is permitted **only** when **every** pooled observation shares:
  1. Compatible hardware identity (`EXACT_NATIVE` for `HIGH`),
  2. The same `workload_family`,
  3. The same canonical `model_signature`,
  4. The same `architecture_variant`,
  5. The same measurement `component` (`normal_per_replay`, `graph_per_replay`, or `graph_capture_setup`), and
  6. A documented and validated batch interpolation range covering $B$.
- **Strict prohibition:** Never pool residuals across unrelated architectures, workload families, hardware devices, or measurement components.
- **Neighbourhood selection & reproducibility:** Select the smallest validated neighbourhood bracket $[B_{\text{low}}, B_{\text{high}}]$ containing $B$ (expanding only to the pre-declared validated interpolation range recorded in the profile when needed) and record `pooling_neighbourhood = [B_pool_min, B_pool_max]`, `pooled_batch_sizes`, and `residual_observation_ids` in `LatencyPrediction` / `ExplainabilityRecord`.
- **Insufficient interpolation evidence:** Fewer than `30` eligible independent out-of-sample residuals per component in the neighbourhood → `LOW` confidence + `Normal CUDA` (`INTERPOLATION_UNVALIDATED` / `INSUFFICIENT_CALIBRATION`).
- **No blanket guarantee:** Local residual pooling does **not** guarantee exact coverage at every intermediate batch size.
- **Extrapolated batch** ($B < \min \mathcal{B}_{\text{anchor}}$ or $B > \max \mathcal{B}_{\text{anchor}}$): **Always** `LOW` confidence + `Normal CUDA` fallback (`BATCH_EXTRAPOLATED`).

### Hierarchical Architecture Matching
Match in strict specificity order:
1. `workload_family` (e.g., `mlp`, `cnn`, `transformer`)
2. `model_signature` (e.g., `MLP:512->512->512->512->10`)
3. `architecture_variant` (e.g., `mlp_baseline`)
4. `input_shape` (ignoring batch dim for anchor interpolation, checked strictly for exact match)

**Family-level similarity alone (`mlp_wide` matching `mlp_baseline` via `workload_family="mlp"`) MUST NOT establish `HIGH` confidence** → logs `ARCHITECTURE_MISMATCH_FAMILY_ONLY` and falls back to `Normal CUDA`.

---

## 10. Explainability Reason Codes

Every `ExecutionDecision` emits a single primary `reason_code` (plus secondary `flags: list[str]` for multiple simultaneous conditions) clearly separating **cost-based Normal CUDA decisions** from **uncertainty-/safety-driven fallbacks**:

| `reason_code` | Category | Selected Strategy | Meaning |
|---|---|---|---|
| `GRAPH_HIGH_CONF_DOMINATES` | Cost + High Confidence | `CUDA Graph` | `HIGH` confidence and `T_graph_upper + M < T_normal_lower` |
| `NORMAL_COST_FASTER` | **Cost-Based Normal** | `Normal CUDA` | Point estimate $\hat{T}_{\text{graph}} \ge \hat{T}_{\text{normal}}$ (even before margin/uncertainty) |
| `NORMAL_BELOW_SAFETY_MARGIN` | **Cost/Margin Normal** | `Normal CUDA` | `HIGH` confidence, graph point-faster, but `T_graph_upper + M >= T_normal_lower` |
| `MISSING_PROFILE` | Uncertainty Fallback | `Normal CUDA` | Calibration profile file not found |
| `HARDWARE_MISMATCH` | Safety Fallback | `Normal CUDA` | Source ≠ target hardware and transfer disallowed |
| `TRANSFERRED_PROFILE_CAP` | Uncertainty Fallback | `Normal CUDA` | Transferred profile cannot achieve `HIGH` confidence |
| `SAME_GPU_DIFF_SW_CAP` | Uncertainty Fallback | `Normal CUDA` | Software stack differs from calibration profile |
| `ARCHITECTURE_MISMATCH_FAMILY_ONLY` | Uncertainty Fallback | `Normal CUDA` | Only `workload_family` matches; `model_signature`/`variant` unseen |
| `BATCH_EXTRAPOLATED` | Uncertainty Fallback | `Normal CUDA` | Batch size outside calibrated anchor range |
| `INTERPOLATION_UNVALIDATED` | Uncertainty Fallback | `Normal CUDA` | Interpolated batch lacks sufficient regional residuals |
| `INSUFFICIENT_CALIBRATION` | Uncertainty Fallback | `Normal CUDA` | Any component has `< 30` independent out-of-sample residuals |
| `INVALID_LATENCY` | Safety Fallback | `Normal CUDA` | Non-positive, NaN, or infinite latency encountered |
| `INVALID_INTERVAL` | Safety Fallback | `Normal CUDA` | Inverted (`lower > upper`), NaN, Inf, or non-positive bound |
| `MEDIUM_CONFIDENCE_FALLBACK` | Uncertainty Fallback | `Normal CUDA` | Overall confidence is `MEDIUM` (below `HIGH` gate) |
| `GRAPH_INCOMPATIBLE` | Execution Fallback | `Normal CUDA` | Compatibility dry-run rejected CUDA Graph capture |
| `GRAPH_CAPTURE_FAILURE` | Execution Fallback | `Normal CUDA` | Runtime exception during `CUDAGraphExecutor.capture()` |
| `GRAPH_OUTPUT_MISMATCH` | Execution Fallback | `Normal CUDA` | Graph vs eager output failed `assert_close` equivalence |
| `GRAPH_REPLAY_FAILURE` | Execution Fallback | `Normal CUDA` | Runtime exception during `replay_once()` / `replay_n()` |

---

## 11. Calibration / Training / Evaluation Data Separation

1. **Three strictly disjoint partitions per GPU:**
   - **Anchor-fitting partition ($D_{\text{fit}}$):** Used strictly to compute anchor point medians $\hat{L}_{\text{normal}}, \hat{L}_{\text{graph}}, \hat{C}_{\text{setup}}$.
   - **Residual-calibration partition ($D_{\text{res}}$):** Independent configurations/sessions predicted using $D_{\text{fit}}$ (never included in $D_{\text{fit}}$) to measure out-of-sample residuals $r_i = \ln(y_i / \hat{y}_i)$ (`n >= 30` per group).
   - **Held-out evaluation partition ($D_{\text{eval}}$):** Disjoint test configurations/sessions never used in $D_{\text{fit}}$ or $D_{\text{res}}$.
2. **Legacy A/B/C isolation:** Existing `results/extended_workloads/`, `results/rtx5060ti/extended_workloads/`, and `results/rtx5060ti/comparison_b/` are frozen evaluation artifacts and **must not** be converted into `D_res` for re-evaluating those same configurations.

---

## 12. Known Statistical Limitations

1. **Empirical bounds ≠ formal coverage or decision guarantees:** Finite-sample `split_conformal` log-space intervals ($k = \lceil (n+1)\times 0.90\rceil$, e.g., $k=28$ at $n=30$) are empirical uncertainty bounds relying on **exchangeability** between calibration residuals ($D_{\text{res}}$) and future observations. They do **not** guarantee exact coverage under distribution shift, thermal throttling, WDDM scheduling jitter, or unseen architectures, and the conservative decision inequality $T_{\text{graph\_upper}}(N) + M(N) < T_{\text{normal\_lower}}(N)$ is a **conservative heuristic decision gate, not a formal correctness guarantee**.
2. **Marginal vs joint coverage:** Component-wise 90% marginal coverage across `normal_per_replay`, `graph_per_replay`, and `graph_capture_setup` does **not** imply 90% simultaneous joint coverage across all three components (Bonferroni lower bound under exchangeability would be $1 - 3\times 0.10 = 70\%$).
3. **Local pooling caveat:** Pooling independent residuals across a validated batch interpolation neighbourhood does **not** guarantee coverage at every intermediate batch size.
4. **No exchangeability across GPUs:** RTX 2050 → RTX 5060 Ti shifts Normal launch cost (`5.14×`) differently from Graph replay (`2.70×`), breaking exchangeability across hardware architectures.
5. **Symmetric multiplicative interval assumption:** $\hat{y}/F$ and $\hat{y}\cdot F$ assume symmetric log-space error around $\hat{y}$, which can be wider than asymmetric bounds when skewness is strong.
6. **Conservative simultaneous upper/lower summation:** Summing $C_{\text{setup\_upper}} + N \cdot L_{\text{graph\_upper}}$ against $N \cdot L_{\text{normal\_lower}}$ is intentionally conservative and may increase conservative misses near `N=10`.
7. **No temporal drift modeling:** Driver updates, background GPU load, or power-state changes can invalidate previously valid residual distributions.

---

## 13. Module Contracts (`engine/v5/`)

All V5 modules live strictly under `engine/v5/` and **do not modify** existing `engine/`, `models/`, `benchmarks/`, or `profiles/` modules.

| Module | Primary Inputs | Primary Outputs | Exceptions | Responsibilities & Existing Reuse |
|---|---|---|---|---|
| `hardware_matcher.py` | `source: HardwareFingerprint`, `target: HardwareFingerprint`, `allow_transfer: bool` | `HardwareMatchResult(status, mismatch_reasons, warnings, is_transfer)` | Never raises for mismatch (returns status); `ValueError` only on malformed input types | Reuses `engine.hardware_profile.HardwareFingerprint` unmodified; classifies `EXACT_NATIVE`, `SAME_GPU_DIFF_SW`, `CROSS_GPU_TRANSFER`, `UNKNOWN`. |
| `calibration_manager.py` | `profile_path: Path`, `target_hw: HardwareFingerprint`, `allow_transfer: bool` | `LoadedCalibration(profile, match_result, schema_version, has_v5_residuals)` | `FileNotFoundError` (optional safe return mode in executor), `ValueError` on corrupted JSON/schema | Reads `v5_profile_v2` natively and legacy `schema_version: 1` read-only (with empty residuals, never fabricating them). |
| `latency_predictor.py` | `descriptor: WorkloadDescriptor`, `calibration: LoadedCalibration` | `LatencyPrediction` (`l_normal_ms`, `l_graph_ms`, `c_setup_ms`, `match_level`, `batch_mode`, `extrapolated`) | `ValueError` on non-positive predicted values | Exact anchor lookup at anchor batches; piecewise linear interpolation inside span; flags extrapolation & unseen architectures cleanly. |
| `uncertainty_estimator.py` | `prediction: LatencyPrediction`, `residuals: dict[str, ResidualDistribution]`, `n_min: int = 30` | `dict[str, PredictionInterval]` + `validity_flags` | `ValueError` only if called directly with invalid `n_min`; returns invalid-flagged interval on bad data | Computes `r = ln(y / y_hat)`, `q = Q0.90(|r|)`, `F = exp(q)`, `lower = y_hat / F`, `upper = y_hat * F` independently per component. |
| `confidence_estimator.py` | `match_result`, `prediction`, `intervals`, `residuals`, `n_min=30` | `ConfidenceAssessment(level, blocking_reasons, flags)` | None (pure deterministic function) | Enforces all hard caps: `EXACT_NATIVE`, exact arch match, non-extrapolated batch, `n >= 30` per component, valid intervals. |
| `decision_engine.py` | `descriptor`, `prediction`, `intervals`, `confidence`, `expected_replays: int`, `margin_pct=0.05` | `ExecutionDecision` + `ExplainabilityRecord` | `ValueError` if `expected_replays < 1` | Computes `T_graph_upper`, `T_normal_lower`, `M = 0.05 * T_normal_lower`, checks `HIGH` + strict inequality, emits exact `reason_code`. |
| `v5_executor.py` | `model`, `input_factory`, `profile_path`, `expected_replays`, `allow_transfer`, `device` | `ExecutionOutcome` (output tensor, strategy used, fallback info, `ExplainabilityRecord`) | Never crashes on graph capture/replay errors (falls back to `Normal CUDA`) | Reuses `CompatibilityChecker`, `NormalCUDAExecutor`, `CUDAGraphExecutor` unmodified; preserves `expected_replays` end-to-end. |

---

## 14. CPU-Only Test Specification (Proposed — NOT Executed)

All tests below run **100% on CPU with synthetic data and mocked executors** (zero CUDA initialization, zero benchmarks):

1. **Log residual calculation:** Verify `r = ln(actual / predicted)` matches exact analytic values for `actual > pred`, `actual == pred` (`r=0`), and `actual < pred`.
2. **Split-conformal quantile calculation:** Verify `split_conformal` rank `k = ceil((n + 1) * 0.90)` — specifically at `n = 30`, `k = 28` (28th 1-indexed / index `27` 0-indexed sorted `|r|`), `F = exp(q) >= 1.0`, and when `k > n` (e.g., `n = 8` at `0.90` where `k = 9 > 8`), verify NO clamping occurs and the estimator returns `q_abs_log = None`, `expansion_factor = None`, `interval_valid = False`, forcing `LOW` confidence + `Normal CUDA`.
3. **Insufficient residual count (`N_MIN=30`):** Verify `n=0`, `n=9` (legacy profile simulation), and `n=29` all yield `LOW` confidence, `Normal CUDA`, and `INSUFFICIENT_CALIBRATION`; verify `n=30` passes sample sufficiency.
4. **Invalid latency values:** Verify `0.0`, `-1.0`, `NaN`, `+Inf`, `-Inf` in either actual or predicted inputs are rejected (`INVALID_LATENCY`) without silent clamping.
5. **Interval construction & validation:** Verify `lower = pred / F`, `upper = pred * F`, ordering `0 < lower <= pred <= upper`, and rejection of inverted/NaN bounds (`INVALID_INTERVAL`).
6. **Total cost intervals:** Verify `T_graph_upper = C_setup_upper + N * L_graph_upper` and `T_normal_lower = N * L_normal_lower` across `N ∈ {1, 10, 100, 1000}`.
7. **Safety margin boundary:** Test strict boundary around `M = 0.05 * T_normal_lower`: exact equality (`T_graph_upper + M == T_normal_lower`) selects `Normal CUDA` (`NORMAL_BELOW_SAFETY_MARGIN`); strictly less selects `CUDA Graph` (`GRAPH_HIGH_CONF_DOMINATES`).
8. **Transferred profile restriction:** Even with `n=50` synthetic residuals and winning interval, `CROSS_GPU_TRANSFER` (`allow_transfer=True`) caps confidence below `HIGH` and selects `Normal CUDA` (`TRANSFERRED_PROFILE_CAP`); `allow_transfer=False` blocks with `HARDWARE_MISMATCH`.
9. **Batch interpolation & pooling:** With anchor batches `[1, 16, 64]`, verify `B=1`, `B=16`, and `B=64` return exact anchors; verify `B=4, 32` interpolate linearly, pool residuals ONLY when hardware, `workload_family`, `model_signature`, `architecture_variant`, `component`, and validated interpolation range all match (rejecting cross-arch/cross-family/cross-component pooling), record `pooling_neighbourhood` & `pooled_batch_sizes`, fall back to `LOW` / `Normal CUDA` (`INTERPOLATION_UNVALIDATED` / `INSUFFICIENT_CALIBRATION`) when `< 30` eligible residuals exist, and become `HIGH`-eligible only when `>= 30` eligible residuals exist.
10. **Extrapolation fallback:** Verify `B=128` (and `B=0` invalid / `B < min_anchor`) yields `LOW` confidence + `Normal CUDA` + `BATCH_EXTRAPOLATED`.
11. **Architecture mismatch:** Verify `mlp_wide` against `mlp_baseline` (`workload_family="mlp"` matches, `model_signature` differs) yields `LOW` confidence + `Normal CUDA` + `ARCHITECTURE_MISMATCH_FAMILY_ONLY`.
12. **Explainability record generation:** Verify JSON round-trip, presence of all bounds/codes/provenance, preserved `expected_replays`, and clean separation between `NORMAL_COST_FASTER` vs `NORMAL_FALLBACK_*` / `INSUFFICIENT_CALIBRATION` codes.
13. **Capture & replay fallback (mocked):** Verify mocked exceptions in `capture()` and `replay_once()` / `replay_n()` reset graph state, log `GRAPH_CAPTURE_FAILURE` / `GRAPH_REPLAY_FAILURE`, and execute eager `Normal CUDA`.
