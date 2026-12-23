# System Architecture: Adaptive CUDA Execution Selection

## 1. High-Level Pipeline
```text
Incoming Workload (Model, Input Shape, Batch Size, Dtype, Device, Expected Repetitions N)
       │
       ▼
Workload Profiler (build_workload_profile)
       │
       ├──► Cache Hit in AdaptiveCUDAExecutor._cache? ──(Yes)──► Execute Cached Path
       │
       ▼ (No)
Calibration Phase (once per unique WorkloadProfile)
  ├─► Warmup (N_warmup iterations)
  ├─► Graph Capture & Setup Timing (C_graph) [with try/except fallback]
  ├─► Output Equivalence Check (Normal vs Graph w/ Dynamic Input Copy)
  └─► Alternating Timed Trials (Normal CUDA, Graph Replay + Static Copy, Copy-Only)
       │
       ▼
Cost Model & Reliability Guard
  ├─► Compute T_normal(N), T_graph(N), Break-even N*, Improvement %, Noise Margin
  └─► Select "CUDA Graph" if improvement >= 5% AND > noise margin; else "Normal CUDA"
       │
       ▼
Cached Execution (execute_single / execute_sequence)
```

## 2. Module Responsibilities
- `models/mlp.py`: Shared `InferenceMLP` (`512 -> 512 -> 512 -> 512 -> 10`) and `describe_mlp()` helper.
- `scripts/adaptive_executor.py`: Core `AdaptiveCUDAExecutor`, `WorkloadProfile`, `CalibrationResult`, static-buffer dynamic input updates, cost model, decision caching, and exception-safe Normal CUDA fallback.
- `scripts/benchmark_adaptive.py`: Version 3 three-strategy benchmark (`Always Normal CUDA`, `Always CUDA Graph`, `Adaptive CUDA Selection`) with dynamic input pools and `GPUMonitor` telemetry.
- `scripts/gpu_monitor.py`: Phase-labeled `nvidia-smi` background sampler that gracefully handles unavailable GPU metrics.
- `dashboard/app.py` & `dashboard/data_loader.py`: 8-page interactive Streamlit + Plotly dashboard including a real-time GPU inference demo.
- `tests/`: Automated `pytest` suite covering CPU fallback, CUDA graph capture/replay, dynamic input updates, capture-failure fallback, caching, and dashboard CSV loading.
