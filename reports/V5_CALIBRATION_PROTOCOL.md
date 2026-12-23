# V5 Calibration & Out-of-Sample Residual Collection Protocol

**Phase:** V5 — Future Calibration Protocol (RTX 2050 & RTX 5060 Ti)  
**Status:** Documentation only — **no measurements collected or executed.**  
**Purpose:** Obtain statistically defensible, **independent out-of-sample** multiplicative log-space residuals ($N_{\text{MIN}} = 30$ per calibration group) for V5 without contaminating held-out evaluation sets or altering existing A/B/C archives.

---

## 1. Three-Partition Experimental Design (Zero Data Leakage)

For **each GPU independently** (RTX 2050 and RTX 5060 Ti), define three strictly disjoint partitions before collecting any timings:

| Partition | Purpose | Allowed Usage | Prohibited Usage |
|---|---|---|---|
| **`D_fit`** (Anchor Fitting) | Measure baseline anchor medians $\hat{L}_{\text{normal}}, \hat{L}_{\text{graph}}, \hat{C}_{\text{setup}}$ | Fit `anchors` in `v5_calibration_v2.json` | Must **not** generate residual entries in `D_res` |
| **`D_res`** (Out-of-Sample Residuals) | Collect $\ge 30$ independent `(predicted, actual)` pairs per applicable calibration group | Fit `ResidualDistribution` (`r = ln(y / y_hat)`, `split_conformal` $k = \lceil (n+1)\times 0.90 \rceil$, `F = exp(|r|_(k))`) | Must **not** be included in `D_fit` or `D_eval` |
| **`D_eval`** (Final V5 Evaluation) | Measure final V5 accuracy, regret, harmful/conservative rate, and coverage | Reported strictly as final V5 performance | Must **not** tune `anchors`, `q`, `F`, or `n_min` |

*Legacy rule:* Existing A/B/C CSVs (`results/extended_workloads/`, `results/rtx5060ti/extended_workloads/`, `results/rtx5060ti/comparison_b/`) remain frozen and must **not** be repurposed as `D_res` for re-evaluating those same configurations.

---

## 2. Sampling Plan to Satisfy `N_MIN = 30`

For each GPU, collect **independent session/configuration observations** so every group eligible for `HIGH` confidence has **$n \ge 30$** independent out-of-sample residuals per component (`normal_per_replay`, `graph_per_replay`, `graph_capture_setup`):

1. **Exact baseline anchor region** (per architecture variant: `mlp_baseline`, `cnn_baseline`, `transformer_baseline`):
   - At least `30` independent measurement rounds across anchor batches (`B ∈ {1, 16, 64}`) and replay counts spanning the crossover (`N ∈ {1, 5, 10, 20, 50, 100, 500, 1000}`), run in separate randomized sessions/sweeps disjoint from `D_fit` (so each round yields an independent out-of-sample residual against the frozen `D_fit` predictor).
2. **Interpolation region** (`min_anchor_B < B < max_anchor_B`):
   - Separate `D_res` batch sizes **distinct** from both `D_fit` anchors (`{1, 16, 64}`) and `D_eval` held-out batches (e.g., `D_res`: `B ∈ {2, 6, 8, 12, 24, 48}` × `N ∈ {1, 10, 20, 100, 1000}` → `30` distinct `(B, N)` configs per architecture, leaving `D_eval`: `B ∈ {4, 32, 128}` completely untouched!).
   - **Local neighbourhood pooling rule:** Residuals may be pooled across a validated local interpolation neighbourhood `[b_min, b_max]` **only** when all pooled observations share compatible hardware identity, the same `workload_family`, the same canonical `model_signature`, the same `architecture_variant`, the same `component`, and the documented validated batch interpolation range. Never pool across unrelated architectures, families, GPUs, or components. Record `validated_batch_range`, `pooling_neighbourhood`, and `pooled_batch_sizes` for reproducibility. Local pooling does **not** guarantee coverage at every intermediate batch size.
3. **Cross-GPU transfer residuals (optional, strictly for characterizing `MEDIUM`/transfer bounds):**
   - Predict `D_res` on RTX 5060 Ti using the frozen RTX 2050 `D_fit` anchors; store under a transfer-tagged group key. Never unlocks `HIGH` confidence.

---

## 3. Warmup Policy

- **Pre-measurement warmup:** `WARMUP_ITERATIONS = 50` eager forward passes (`torch.inference_mode()`) before any capture or timing, followed by `torch.cuda.synchronize(device)`.
- **Post-capture warmup:** `post_capture_warmup_replays = 3` graph replays **excluded** from `capture_time_ms` and from timed replay loops, followed by `torch.cuda.synchronize(device)`.
- **Thermal stabilization:** `5 s` idle cooldown between workload families; log idle temperature before each run.
- **Unification note:** Use identical warmup (`50`) and trial count (`7`) on **both** RTX 2050 and RTX 5060 Ti to eliminate the A/B warmup mismatch (`50` vs `30`).

---

## 4. Trial Counts & Measurement Boundaries

- **Trials per configuration:** `7` alternating trials (`normal -> graph` on odd trials, `graph -> normal` on even trials) to cancel thermal/clock drift.
- **Single-point aggregation:** Use the **median** of the 7 trials as the configuration's `actual_normal_ms` / `actual_graph_e2e_ms` / `actual_graph_cached_ms`, preserving **all 7 raw trials** in raw CSVs.
- **Explicit timing boundaries:**
  - **Normal CUDA (`L_normal_ms`):** `torch.cuda.synchronize()` → record `start_ev` & `t0 = perf_counter()` → `N` eager `model(x)` calls → record `end_ev` → `end_ev.synchronize()` → `wall_ms / N`.
  - **Graph capture/setup (`C_setup_ms`):** `torch.cuda.synchronize()` → `t0 = perf_counter()` → allocate `static_input`, copy sample, side-stream `torch.cuda.graph` capture, `current_stream.wait_stream`, 1 initial replay, `torch.cuda.synchronize()` → `capture_ms`. *(Exclude the 3 post-capture warmup replays.)*
  - **Graph replay (`L_graph_ms`):** Same synchronized boundary as Normal CUDA, executing `static_input.copy_(x)` + `graph.replay()` inside the timed loop for `N` iterations → `wall_ms / N`.
  - **Numerical equivalence gate:** Verify `torch.testing.assert_close(ref_out, graph_out, rtol=1e-4, atol=1e-5)` before accepting a configuration into `D_fit` or `D_res`.
  - **Output clone policy (FINALIZED):** Use **symmetric no-`.clone()`** measurement across **`D_fit`, `D_res`, and `D_eval`** identically — matching the existing batched `run_n()` / `replay_n()` methodology in `benchmark_runner.py` and `run_extended_experiments.py` without modifying existing benchmark files. Both Normal CUDA and CUDA Graph measure equivalent forward-pass semantics (`model(x)` vs `static_input.copy_(x)` + `graph.replay()`, no output `.clone()` on either timed path). Record `"output_clone_policy": "symmetric_no_clone"` in `provenance`.

---

## 5. Out-of-Sample Residual Generation

1. Collect and **freeze** `D_fit` anchors first; record SHA-256 hash of `D_fit`.
2. Instantiate the frozen predictor using `D_fit` only (no updates allowed during `D_res`).
3. For each configuration `i` in `D_res`:
   - Generate point predictions $(\hat{L}_{\text{normal},i}, \hat{L}_{\text{graph},i}, \hat{C}_{\text{setup},i})$ **before** measuring configuration `i`.
   - Measure actuals $(L_{\text{normal},i}, L_{\text{graph},i}, C_{\text{setup},i})$ via the exact protocol in §4.
   - Validate all 6 values are finite and `> 0`.
   - Compute:
     $$r_i^{(c)} = \ln\!\left(\frac{y_i^{(c)}}{\hat{y}_i^{(c)}}\right)$$
     separately for `normal_per_replay`, `graph_per_replay`, and `graph_capture_setup`.
4. Store every individual residual $r_i^{(c)}$ and its `(partition_id, config_id, pred, actual)` provenance in `v5_calibration_v2.json`.
5. Compute finite-sample `split_conformal` rank $k = \lceil (n + 1) \times 0.90 \rceil$ (at $n = 30$, $k = 28$ → $q^{(c)} = |r^{(c)}|_{(28)}$; if $k > n$, leave undefined `null` without clamping) and $F^{(c)} = \exp(q^{(c)})$ **without** touching `D_eval`. Remember component-wise 90% marginal coverage depends on exchangeability and does **not** imply 90% simultaneous joint coverage across all three components.

---

## 6. Required Hardware & Software Metadata

Record per session in both `provenance` and raw trial sidecars:
- `gpu_name`, `compute_capability`, `total_vram_bytes` & `total_vram_mb`
- `driver_version` (KMD), CUDA driver version (UMD), `cuda_runtime_version`, `cudnn_version`
- `pytorch_version`, `python_version`, OS build/platform (`WDDM` vs `TCC` / Linux)
- `device_index`, `device_type`
- `nvidia-smi` telemetry at `1 s` sampling (`temp_c`, `util_gpu_pct`, `mem_used_mib`, `power_w`, `clocks.sm`, `clocks.mem`)
- Random `seed`, `warmup_iterations`, `post_capture_warmup_replays`, `calibration_trials`, exact `output_clone_policy`, and UTC start/end timestamps.

---

## 7. Raw Trial Storage & Directory Layout (Future Approved Phase)

Isolate all V5 calibration artifacts from legacy profiles and A/B/C results:

```
profiles/<gpu_slug>/v5_calibration_v2.json       # Frozen schema-v2 profile (D_fit + D_res)
results/v5_calibration/<gpu_slug>/
  d_fit_raw_trials.csv
  d_res_raw_trials.csv
  d_res_residuals.csv                             # (group_key, config_id, component, pred, actual, r_log)
  gpu_telemetry_1hz.csv
  session_metadata.json
  sha256_manifest.txt
results/v5_evaluation/<gpu_slug>/                 # Strictly disjoint D_eval outputs
```

---

## 8. Reproducibility Checklist

- Fix `torch.manual_seed(42)` and `torch.cuda.manual_seed_all(42)`.
- Record exact Python executable path and package versions (`torch`, `numpy`, `pandas`).
- Record SHA-256 hashes of `D_fit` raw trials, `D_res` raw trials, `D_res` residuals, and the frozen `v5_calibration_v2.json`.
- Close GPU-heavy background applications; verify idle utilization `< 5%` before starting.
- Archive failed/OOM/incompatible configurations in a dedicated `skipped_configs.csv` — never drop them silently.
- Validate `D_fit ∩ D_res = ∅`, `D_fit ∩ D_eval = ∅`, and `D_res ∩ D_eval = ∅` programmatically before computing any final V5 metrics.
