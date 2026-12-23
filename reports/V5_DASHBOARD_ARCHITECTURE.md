# V5 Combined Live Execution and Research Dashboard — Integration Architecture

**Date:** 2026-12-22  
**Project:** Confidence-Aware, Hardware-Specific Adaptive CUDA Execution for AI Inference  

---

## 1. Architectural Principles

1. **Zero Duplicate Execution Engines:** The dashboard delegates all planning, uncertainty estimation, confidence gating, output equivalence validation, and CUDA execution directly to `engine/v5/v5_executor.py::V5AdaptiveExecutor`, `engine/normal_cuda_executor.py::NormalCUDAExecutor`, `engine/cuda_graph_executor.py::CUDAGraphExecutor`, and `engine/compatibility_checker.py::CompatibilityChecker`.
2. **Strict Read-Only Protection on Frozen Evidence:**
   - Frozen profiles (`profiles/rtx2050/v5_calibration_v2.json`, `profiles/rtx5060ti/v5_calibration_v2.json`), `D_fit`/`D_res`/`D_eval` datasets, historical A/B/C experiments, and `artifacts/v5/{rtx2050,rtx5060ti,cross_gpu}/` are opened read-only.
   - Live dashboard runs are written exclusively to `results/v5/dashboard_runs/<run_id>.json` and `results/v5/dashboard_runs/dashboard_runs_index.csv` and never feed back into calibration profiles.
3. **Native-Only Profile Loading (`allow_transfer=False`):**
   - `services/hardware_service.py` detects the active GPU (`torch.cuda` + `nvidia-smi`) and maps it to a `V5HardwareFingerprint`.
   - `services/v5_adapter.py` selects the matching native profile path (`profiles/rtx2050/v5_calibration_v2.json` for RTX 2050, `profiles/rtx5060ti/v5_calibration_v2.json` for RTX 5060 Ti). If no matching native profile exists, `V5AdaptiveExecutor` runs with `profile_missing=True` / mismatch safety (`LOW` confidence → `Normal CUDA` fallback).
4. **No Automatic GPU Execution on Startup:** Importing `dashboard/` or rendering Overview / Research Analytics / Cross-GPU pages never initializes CUDA workloads. Live GPU inference runs **only** when the user explicitly clicks **Run** on Page 2.

---

## 2. Module Layout

```text
dashboard/
├── app.py                        # Streamlit entry point, dark theme CSS, 6-page router
├── config.py                     # Paths, workload limits, GPU profile mapping, colors
├── components/
│   ├── sidebar.py                # Navigation, live GPU badge, active profile status
│   ├── overview.py               # Page 1: Live GPU + frozen profile + historical summary
│   ├── live_execution.py         # Page 2: Workload config, pre-checks, explicit Run
│   ├── decision_explainer.py     # Page 3: 8-step V5 decision & inequality breakdown
│   ├── gpu_monitor.py            # Page 4: On-demand / interval nvidia-smi telemetry
│   ├── research_analytics.py     # Page 5: Verified RTX 2050 & RTX 5060 Ti evidence
│   └── cross_gpu_comparison.py   # Page 6: Side-by-side normalized regret & coverage
├── services/
│   ├── v5_adapter.py             # Wraps V5AdaptiveExecutor, WorkloadDescriptor, timing
│   ├── hardware_service.py       # GPU detection, V5HardwareFingerprint, nvidia-smi
│   ├── research_data_service.py  # Read-only loader for artifacts/v5/{rtx2050,rtx5060ti,cross_gpu}
│   └── result_service.py         # Persists live runs to results/v5/dashboard_runs/
├── utils/
│   ├── validation.py             # Bounded workload & memory validation
│   └── formatting.py             # Metric/table/checksum formatters
└── README.md
```

---

## 3. V5 Engine Integration Flow (Page 2 & Page 3)

1. **Pre-Execution Plan (`V5AdaptiveExecutor.plan`):**
   - Instantiates `WorkloadDescriptor` from `models/variants.py::get_extended_variants()` (`mlp_baseline`, `cnn_baseline`, `transformer_baseline`).
   - Calls `v5_exec.plan(descriptor, profile_path=native_profile_path, allow_transfer=False)` on CPU/metadata to obtain `ExplainabilityRecord` (`prediction`, `intervals`, `decision`, `confidence`, `human_explanation`).
2. **Controlled Execution (`Run` button only):**
   - Checks compatibility via `CompatibilityChecker.check(model, x)`.
   - Performs 1-time `v5_exec.validate_graph_output(model, x, descriptor)` (`rtol=1e-4, atol=1e-5`) and calls `v5_exec.execute(...)` to verify runtime strategy, fallback status, and output validation.
   - Measures `NormalCUDAExecutor.run_n(model, x, N)` and (when selected/available for comparison) `CUDAGraphExecutor.capture(model, x)` + `replay_n(...)` across `trials` alternating trials after `warmup` iterations, handling `torch.cuda.OutOfMemoryError` safely.
   - Saves structured run record to `results/v5/dashboard_runs/`.
