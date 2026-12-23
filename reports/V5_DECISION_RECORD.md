# V5 Stage 2.1 — Finalized Statistical & Measurement Decision Record

**Date:** `2026-12-20`  
**Status:** Finalized (documentation only — Stage 3 implementation not started).  
**Applies to:** [V5_DESIGN.md](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/reports/V5_DESIGN.md), [V5_DATA_CONTRACTS.md](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/reports/V5_DATA_CONTRACTS.md), [V5_CALIBRATION_PROTOCOL.md](file:///c:/Users/admin/Desktop/Abhizit/Reducing%20AI%20inference%20With%20CUDA-GRAPHS/reports/V5_CALIBRATION_PROTOCOL.md).

---

## Decision 1 — Quantile Estimator: `split_conformal`

- **Formula:** For $r_i = \ln(y_i / \hat{y}_i)$ and ascending absolute residuals $|r|_{(1)} \le \dots \le |r|_{(n)}$, target marginal coverage $90\%$ ($\alpha = 0.10$) uses $k = \lceil (n + 1) \times 0.90 \rceil$.
- **At $n = 30$:** $k = 28$ (`sorted_abs_r[27]`, 0-indexed).
- **If $k > n$ (e.g., $n \le 8$ at $\alpha = 0.10$):** Do **not** clamp $k$ to $n$. Return `q_abs_log = None`, `expansion_factor = None`, `interval_valid = False`, `confidence = LOW`, and `Normal CUDA` (`INSUFFICIENT_CALIBRATION` when $n < 30$, else `INVALID_INTERVAL`).
- **Caveats:** Relies on exchangeability between calibration and future observations. Component-wise 90% marginal coverage does **not** imply 90% simultaneous joint coverage across `(normal_per_replay, graph_per_replay, graph_capture_setup)` (Bonferroni bound: $\ge 70\%$). The decision inequality is **not** a formal guarantee.

## Decision 2 — Batch Calibration & Local Interpolation Pooling

- **Exact anchors first:** Always return exact measured anchor values when $B \in \mathcal{B}_{\text{anchor}}$.
- **Strict local pooling rules:** Pooling independent out-of-sample residuals across a validated batch interpolation neighbourhood is permitted **only** when every observation shares: (1) compatible hardware identity, (2) same `workload_family`, (3) same canonical `model_signature`, (4) same `architecture_variant`, (5) same measurement `component`, and (6) documented validated batch interpolation range.
- **No cross-group pooling:** Never pool across unrelated architectures, families, hardware devices, or components.
- **Sample requirement:** At least `N_MIN = 30` eligible independent out-of-sample residuals per component; otherwise `LOW` confidence + `Normal CUDA`.
- **Extrapolation:** Always `LOW` confidence + `Normal CUDA` (`BATCH_EXTRAPOLATED`).
- **Reproducibility:** Record `pooling_neighbourhood`, `pooled_batch_sizes`, and `validated_batch_range`. Local pooling does **not** guarantee coverage at every intermediate batch size.

## Decision 3 — Output Clone Policy: `symmetric_no_clone`

- **Policy:** Symmetric no-`.clone()` batched measurement across **`D_fit`, `D_res`, and `D_eval`**, matching existing `benchmark_runner.py` / `run_extended_experiments.py` (`run_n` vs `replay_n` with `static_input.copy_(x)` + `graph.replay()`).
- **Existing benchmark files:** Unmodified.
- **Provenance key:** `"output_clone_policy": "symmetric_no_clone"`.

---

## Cross-Document Consistency Verification

| Check | `V5_DESIGN.md` | `V5_DATA_CONTRACTS.md` | `V5_CALIBRATION_PROTOCOL.md` |
|---|---|---|---|
| `split_conformal` ($k=\lceil(n+1)\times 0.90\rceil$, $k=28$ at $n=30$, $k>n$ unhandled → `null`/`LOW`) | Consistent | Consistent | Consistent |
| `N_MIN = 30` independent out-of-sample residuals per component | Consistent | Consistent | Consistent |
| Exact anchors + strict local pooling + no cross-group pooling + extrapolation `LOW` | Consistent | Consistent | Consistent |
| `symmetric_no_clone` across `D_fit`, `D_res`, `D_eval` | Consistent | Consistent | Consistent |
| Exchangeability / marginal-vs-joint / non-guarantee disclaimers | Consistent | Consistent | Consistent |
