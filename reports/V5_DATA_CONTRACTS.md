# V5 Data Contracts & Schema Specification

**Schema Version:** `2.0` (`v5_profile_v2`)  
**Scope:** Formal JSON/dataclass schemas for V5 (documentation only — no Python files created).  
**Compatibility Rule:** All timestamps are ISO-8601 UTC strings. All latency fields are floating-point milliseconds (`float`, finite, `> 0` unless explicitly nullable). Legacy `schema_version: 1` profiles remain untouched and are read strictly in legacy mode (`has_v5_residuals=False`).

---

## 1. `WorkloadDescriptor`

Describes the exact model and tensor configuration being evaluated or calibrated.

| Field | Type | Req | Validation Rules | Example Value | Meaning |
|---|---|---|---|---|---|
| `workload_family` | `str` | Yes | Non-empty lowercase (`mlp`, `cnn`, `transformer`, or custom) | `"mlp"` | Coarse architecture family |
| `model_signature` | `str` | Yes | Non-empty structural signature | `"MLP:512->512->512->512->10"` | Exact layer/shape topology key |
| `architecture_variant` | `str` | Yes | Non-empty identifier | `"mlp_baseline"` | Named variant within family |
| `input_shape` | `list[int]` | Yes | Non-empty list of ints `>= 1` | `[16, 512]` | Full tensor shape incl. batch dim |
| `batch_size` | `int` | Yes | `>= 1`, equals `input_shape[0]` | `16` | Inference batch size |
| `dtype` | `str` | Yes | PyTorch dtype string | `"torch.float32"` | Input tensor dtype |
| `parameter_count` | `int` | Yes | `>= 0` | `793098` | Total model parameter count |
| `input_elements` | `int` | Yes | `>= 1`, equals product(`input_shape`) | `8192` | Total scalar input elements |
| `sequence_length` | `int \| None` | No | `>= 1` if present | `null` | Token sequence length (Transformers) |
| `expected_replays` | `int` | Yes | `>= 1` | `100` | Planned number of inference replays (`N`) |

---

## 2. `HardwareFingerprint`

Compatible with existing `engine/hardware_profile.py::HardwareFingerprint` with optional provenance fields.

| Field | Type | Req | Validation Rules | Example Value | Meaning |
|---|---|---|---|---|---|
| `gpu_name` | `str` | Yes | Non-empty string | `"NVIDIA GeForce RTX 5060 Ti"` | CUDA device product name |
| `compute_capability` | `str` | Yes | `"major.minor"` or `"none"` | `"12.0"` | SM compute capability string |
| `total_vram_mb` | `int` | Yes | `>= 0` | `16311` | Total VRAM in MiB (`round(bytes / 1024^2)`) |
| `pytorch_version` | `str` | Yes | Non-empty string | `"2.14.1+cu130"` | PyTorch build version |
| `cuda_runtime_version` | `str` | Yes | Non-empty string | `"13.0"` | Bundled CUDA runtime version |
| `device_index` | `int \| None` | No | `>= 0` if set | `0` | CUDA device ordinal |
| `device_type` | `str` | Yes | `"cuda"` or `"cpu"` | `"cuda"` | PyTorch device type |
| `driver_version` | `str \| None` | No | Non-empty if set | `"610.88"` | NVIDIA KMD driver version (provenance/warning) |
| `python_version` | `str \| None` | No | Non-empty if set | `"3.12.10"` | Python interpreter version (provenance) |
| `slug` | `str` | Yes | Filesystem-safe lowercase | `"rtx5060ti"` | Profile directory identifier |
| `key` | `str` | Yes | Canonical pipe-delimited string | `"NVIDIA GeForce RTX 5060 Ti\|cc=12.0\|..."` | Exact matching & cache key |

---

## 3. `CalibrationProfile` (`schema_version: 2`)

Top-level JSON document stored at `profiles/<gpu_slug>/v5_calibration_v2.json` (separate from untouched legacy v1 profiles).

| Field | Type | Req | Validation Rules | Example Value | Meaning |
|---|---|---|---|---|---|
| `schema_version` | `int` | Yes | Must equal `2` | `2` | Schema version discriminator |
| `profile_id` | `str` | Yes | Unique UUID or slug+timestamp | `"rtx5060ti_v5_20261220"` | Audit identifier |
| `created_utc` | `str` | Yes | ISO-8601 UTC | `"2026-12-20T08:00:00+00:00"` | Creation timestamp |
| `hardware_profile` | `HardwareFingerprint` | Yes | Valid `HardwareFingerprint` | *(object)* | Calibration hardware identity |
| `provenance` | `dict` | Yes | Contains `warmup_iterations`, `calibration_trials`, `post_capture_warmup_replays`, `seed`, `partition_id`, `raw_trials_sha256`, `output_clone_policy` (`"symmetric_no_clone"`) | *(object)* | Full reproducibility metadata |
| `anchors` | `list[dict]` | Yes | Non-empty; each anchor has descriptor + median `l_normal_ms`, `l_graph_ms`, `c_setup_ms` (`> 0`, finite) | `[...]` | Anchor-fitting partition ($D_{\text{fit}}$) summaries |
| `residual_distributions` | `dict[str, ResidualDistribution]` | Yes | Keys identify calibration group (e.g., `"mlp:mlp_baseline:exact"`) | `{...}` | Independent out-of-sample ($D_{\text{res}}$) residuals |
| `n_min_required` | `int` | Yes | Must equal `30` | `30` | Required residuals per component |
| `legacy_source_note` | `str \| None` | No | Optional provenance text | `null` | Records if adapted/referenced (never fabricated) |

---

## 4. `LatencyPrediction`

Output of `latency_predictor.py` before uncertainty intervals are applied.

| Field | Type | Req | Validation Rules | Example Value | Meaning |
|---|---|---|---|---|---|
| `l_normal_ms` | `float` | Yes | Finite, `> 0` | `0.1027` | Predicted Normal CUDA per-replay latency |
| `l_graph_ms` | `float` | Yes | Finite, `> 0` | `0.0302` | Predicted Graph replay latency (incl. input copy) |
| `c_setup_ms` | `float` | Yes | Finite, `> 0` | `2.0604` | Predicted Graph capture/setup cost |
| `expected_replays` | `int` | Yes | `>= 1` | `100` | Replay count propagated from descriptor |
| `t_normal_point_ms` | `float` | Yes | `== N * l_normal_ms` | `10.27` | Point total Normal CUDA cost |
| `t_graph_point_ms` | `float` | Yes | `== c_setup_ms + N * l_graph_ms` | `5.0804` | Point total Graph E2E cost |
| `match_level` | `str` | Yes | Enum: `exact`, `interpolated_batch`, `extrapolated_batch`, `family_only`, `no_match` | `"exact"` | Hierarchical descriptor match level |
| `residual_group_key` | `str \| None` | No | Key into `residual_distributions` | `"mlp:mlp_baseline:exact"` | Applicable residual group |
| `anchor_batches_used` | `list[int]` | Yes | Sorted ints | `[16]` | Anchors contributing to prediction |
| `pooling_neighbourhood` | `list[int] \| None` | No | `[b_min, b_max]` with `b_min <= batch_size <= b_max` when pooled | `[1, 16]` | Validated batch interpolation range used for residual pooling |
| `pooled_batch_sizes` | `list[int]` | Yes | Sorted unique ints (empty if no pooling) | `[]` | Actual batch sizes represented in pooled `D_res` residuals |
| `extrapolated` | `bool` | Yes | Boolean | `false` | True if outside anchor batch span |
| `is_unseen_architecture` | `bool` | Yes | Boolean | `false` | True if `model_signature` / variant unseen |

---

## 5. `ResidualDistribution`

Stores independent out-of-sample multiplicative log-space residuals for one component within a calibration group.

| Field | Type | Req | Validation Rules | Example Value | Meaning |
|---|---|---|---|---|---|
| `component` | `str` | Yes | Enum: `normal_per_replay`, `graph_per_replay`, `graph_capture_setup` | `"normal_per_replay"` | Latency component name |
| `group_key` | `str` | Yes | Non-empty string | `"mlp:mlp_baseline:exact"` | Scope (family/variant/regime) |
| `partition_id` | `str` | Yes | Must differ from `D_fit` & `D_eval` IDs | `"rtx5060ti_dres_01"` | Proves out-of-sample disjointness |
| `residuals_log` | `list[float]` | Yes | All finite floats; length `== n_observations` | `[0.04, -0.02, ...]` | Raw `r = ln(actual / predicted)` values |
| `n_observations` | `int` | Yes | `>= 0`, `== len(residuals_log)` | `32` | Independent residual count |
| `quantile_level` | `float` | Yes | `0.90` | `0.90` | Target marginal coverage $1 - \alpha$ |
| `quantile_method` | `str` | Yes | Must be `"split_conformal"` | `"split_conformal"` | Finite-sample order-statistic quantile estimator |
| `conformal_rank_k` | `int` | Yes | `ceil((n_observations + 1) * quantile_level)` | `28` | 1-indexed rank `k` (`k=28` at `n=30`); if `k > n`, quantile is undefined (`null`) |
| `q_abs_log` | `float \| None` | Yes | Finite `>= 0` if `1 <= k <= n_observations`, else `null` | `0.118` | `|r|_(k)` (never clamped when `k > n`) |
| `expansion_factor` | `float \| None` | Yes | Finite `>= 1.0` if `q_abs_log` is not `null`, else `null` | `1.1252` | `F = exp(q_abs_log)` |
| `is_sufficient` | `bool` | Yes | `n_observations >= 30` and `conformal_rank_k <= n_observations` | `true` | Meets `N_MIN = 30` finite-sample rule |
| `validated_batch_range` | `list[int] \| None` | No | `[b_min, b_max]` if pooled interpolation range | `[2, 16]` | Permitted pooling range (same hw/family/sig/variant/component only) |
| `residual_batch_sizes` | `list[int]` | Yes | Sorted unique ints | `[2, 6, 8, 12]` | Batch sizes contributing to `residuals_log` |
| `marginal_coverage_only` | `bool` | Yes | Always `true` | `true` | Notes component-wise marginal coverage ≠ joint simultaneous coverage |
| `empirically_bounded_only` | `bool` | Yes | Always `true` | `true` | Explicitly disclaims formal guarantee |

---

## 6. `PredictionInterval`

Multiplicative uncertainty interval for a single latency component.

| Field | Type | Req | Validation Rules | Example Value | Meaning |
|---|---|---|---|---|---|
| `component` | `str` | Yes | Same enum as `ResidualDistribution` | `"graph_per_replay"` | Latency component |
| `point_ms` | `float` | Yes | Finite, `> 0` | `0.0302` | Point prediction $\hat{y}$ |
| `lower_ms` | `float \| None` | Yes | Finite, `> 0`, `<= point_ms` if valid | `0.0268` | $\hat{y} / F$ |
| `upper_ms` | `float \| None` | Yes | Finite, `>= point_ms` if valid | `0.0340` | $\hat{y} \cdot F$ |
| `expansion_factor` | `float \| None` | Yes | Finite, `>= 1.0` if valid | `1.1252` | Multiplier $F = \exp(q)$ |
| `n_residuals` | `int` | Yes | `>= 0` | `32` | Sample count supporting interval |
| `valid` | `bool` | Yes | True iff all bounds finite, positive, ordered | `true` | Runtime sanity flag |
| `invalid_reason` | `str \| None` | No | Populated if `valid == false` | `null` | Diagnostic string |

---

## 7. `ConfidenceAssessment`

Output of `confidence_estimator.py`.

| Field | Type | Req | Validation Rules | Example Value | Meaning |
|---|---|---|---|---|---|
| `level` | `str` | Yes | Enum: `HIGH`, `MEDIUM`, `LOW` | `"LOW"` | Overall confidence tier |
| `hardware_match_status` | `str` | Yes | `EXACT_NATIVE`, `SAME_GPU_DIFF_SW`, `CROSS_GPU_TRANSFER`, `UNKNOWN` | `"CROSS_GPU_TRANSFER"` | From `hardware_matcher` |
| `is_cross_gpu_transfer` | `bool` | Yes | Boolean | `true` | Explicit transfer flag |
| `has_sufficient_residuals` | `bool` | Yes | True iff all 3 components `>= 30` | `false` | Residual sufficiency check |
| `all_intervals_valid` | `bool` | Yes | Boolean | `true` | Interval sanity check |
| `architecture_matched` | `bool` | Yes | False on family-only/unknown match | `true` | Hierarchical arch check |
| `batch_in_calibrated_range` | `bool` | Yes | False on extrapolation | `true` | Batch-range check |
| `blocking_reasons` | `list[str]` | Yes | Reason codes preventing `HIGH` | `["TRANSFERRED_PROFILE_CAP", "INSUFFICIENT_CALIBRATION"]` | Exact audit trail |

---

## 8. `ExecutionDecision`

Output of `decision_engine.py`.

| Field | Type | Req | Validation Rules | Example Value | Meaning |
|---|---|---|---|---|---|
| `selected_strategy` | `str` | Yes | `"CUDA Graph"` or `"Normal CUDA"` | `"Normal CUDA"` | Chosen strategy |
| `decision_category` | `str` | Yes | `"graph_selected"`, `"cost_based_normal"`, `"uncertainty_fallback"`, `"safety_fallback"` | `"uncertainty_fallback"` | Distinguishes cost vs uncertainty decisions |
| `reason_code` | `str` | Yes | One of the 18 codes in `V5_DESIGN.md §10` | `"INSUFFICIENT_CALIBRATION"` | Primary machine-readable code |
| `confidence` | `ConfidenceAssessment` | Yes | Valid object | *(object)* | Attached confidence tier |
| `expected_replays` | `int` | Yes | `>= 1` | `100` | Preserved `N` |
| `t_normal_lower_ms` | `float \| None` | Yes | `N * L_normal_lower` if valid | `null` | Conservative Normal lower bound |
| `t_normal_upper_ms` | `float \| None` | Yes | `N * L_normal_upper` if valid | `null` | Normal upper bound |
| `t_graph_lower_ms` | `float \| None` | Yes | `C_setup_lower + N * L_graph_lower` if valid | `null` | Graph lower bound |
| `t_graph_upper_ms` | `float \| None` | Yes | `C_setup_upper + N * L_graph_upper` if valid | `null` | Conservative Graph upper bound |
| `safety_margin_ms` | `float \| None` | Yes | `0.05 * t_normal_lower_ms` if valid | `null` | Margin $M$ |
| `conservative_inequality_passed` | `bool` | Yes | `t_graph_upper + M < t_normal_lower` | `false` | Core decision gate |

---

## 9. `ExplainabilityRecord`

Serializable JSONL audit record emitted per decision/execution.

| Field | Type | Req | Validation Rules | Example Value | Meaning |
|---|---|---|---|---|---|
| `schema_version` | `int` | Yes | `2` | `2` | Record format version |
| `timestamp_utc` | `str` | Yes | ISO-8601 UTC | `"2026-12-20T09:00:00+00:00"` | Decision timestamp |
| `workload` | `WorkloadDescriptor` | Yes | Valid object | *(object)* | Exact workload descriptor |
| `source_hardware` | `HardwareFingerprint \| None` | No | Null if profile missing | *(object)* | Calibration GPU identity |
| `target_hardware` | `HardwareFingerprint` | Yes | Valid object | *(object)* | Execution GPU identity |
| `profile_id` | `str \| None` | No | Profile identifier | `"rtx5060ti_v5_20261220"` | Provenance link |
| `profile_sha256` | `str \| None` | No | 64-char hex if loaded | `"..."` | Exact profile integrity hash |
| `prediction` | `LatencyPrediction \| None` | No | Null if missing profile | *(object)* | Point predictions |
| `intervals` | `dict[str, PredictionInterval]` | Yes | Keys = 3 components | `{...}` | Component intervals |
| `decision` | `ExecutionDecision` | Yes | Valid object | *(object)* | Strategy, category, codes, bounds |
| `human_explanation` | `str` | Yes | Non-empty sentence | `"Fallback to Normal CUDA: insufficient independent residuals (9 < 30)."` | Readable summary |

---

## 10. `ExecutionOutcome`

Output of `v5_executor.py` after executing (or safely falling back on) inference.

| Field | Type | Req | Validation Rules | Example Value | Meaning |
|---|---|---|---|---|---|
| `selected_strategy` | `str` | Yes | From `ExecutionDecision` | `"CUDA Graph"` | Initially planned strategy |
| `executed_strategy` | `str` | Yes | `"CUDA Graph"` or `"Normal CUDA"` | `"Normal CUDA"` | Actually executed strategy |
| `runtime_fallback_occurred` | `bool` | Yes | True iff `executed != selected` | `true` | Tracks runtime capture/replay fallback |
| `fallback_reason_code` | `str \| None` | No | `GRAPH_CAPTURE_FAILURE`, `GRAPH_REPLAY_FAILURE`, `GRAPH_OUTPUT_MISMATCH`, `GRAPH_INCOMPATIBLE` | `"GRAPH_REPLAY_FAILURE"` | Why runtime fallback triggered |
| `fallback_error_message` | `str \| None` | No | Exception message if failed | `"RuntimeError: ..."` | Diagnostic message |
| `expected_replays` | `int` | Yes | `>= 1` | `100` | Propagated `N` |
| `output_validated` | `bool` | Yes | Boolean | `true` | Equivalence validation status |
| `explainability` | `ExplainabilityRecord` | Yes | Valid object | *(object)* | Complete audit record |
| `output_tensor` | `torch.Tensor \| None` | No | Excluded from JSON serialization | `<Tensor>` | Returned inference output |
