# V5 Combined Dashboard — Repair & Completion Report

**Date:** 2026-12-22  
**Status:** **`REPAIRED & VERIFIED`**  

---

## 1. Root Cause of Visual Contrast Issue

- **Root Cause:** `.streamlit/config.toml` was configured with `base = "light"` and `textColor = "#1a1f2c"` (nearly black text), while `dashboard/app.py` overrode `.stApp` and `[data-testid="stMetric"]` backgrounds to dark `#0e1117` / `#161b22` without setting Streamlit's dark theme or explicit `[data-testid="stMetricLabel"]` / `[data-testid="stMetricValue"]` text colors. As a result, Streamlit rendered dark `#1a1f2c` text inside dark metric cards.
- **Fix:**
  - Updated `.streamlit/config.toml` to `base = "dark"`, `backgroundColor = "#0B1120"`, `secondaryBackgroundColor = "#111827"`, `textColor = "#F8FAFC"`, `primaryColor = "#38BDF8"`.
  - Updated `dashboard/config.py` and `dashboard/app.py` CSS to apply consistent dark-theme contrast (`#F8FAFC` primary, `#CBD5E1` secondary, `#172033` metric cards, `#1E293B` elevated borders, `1.25rem` wrapping metric values) and stacked `Research Analytics` Plotly charts full-width to prevent facet label overlap.

---

## 2. Root Cause of CUDA Graph Capture Error (`cudaErrorStreamCaptureInvalidated`)

- **Root Cause:** In `dashboard/services/v5_adapter.py::execute_live_workload()`, `compat_checker.check(model, x)` (which enters `torch.cuda.graph(...)` capture) was called **before** the eager warmup loop (`for _ in range(warmup_iterations): model(x)`). On the first CUDA forward pass in a fresh process, PyTorch/cuBLAS/cuDNN lazily allocate workspaces; performing lazy workspace initialization inside CUDA stream capture invalidates the stream capture (`AcceleratorError: CUDA error: operation failed due to a previous error during capture / cudaErrorStreamCaptureInvalidated`).
- **Fix:**
  - Moved eager warmup + `torch.cuda.synchronize(device)` **before** `compat_checker.check(model, x)` and `validate_graph_output(...)` in `dashboard/services/v5_adapter.py`.
  - Separated `Decision Calculated` (`selected_strategy`, `confidence`, `reason_code`) from `Execution Outcome` (`COMPLETED`, `SAFE_FALLBACK`, `FAILED`) in `dashboard/services/v5_adapter.py` and `dashboard/components/live_execution.py`, setting all measured latencies to `None` (`N/A` in UI) on failure so stale or partial values are never displayed as successful runs.

---

## 3. Files Changed

- `.streamlit/config.toml`
- `dashboard/config.py`
- `dashboard/app.py`
- `dashboard/services/v5_adapter.py`
- `dashboard/components/live_execution.py`
- `dashboard/components/research_analytics.py`
- `reports/V5_DASHBOARD_REPAIR.md`
- `reports/V5_DASHBOARD_VALIDATION.md`

---

## 4. Verification Results

- **CPU-Only Tests (`CUDA_VISIBLE_DEVICES=""`):**
  - `tests/test_v5_dashboard.py`: **9 / 9 passed**
  - `tests/v5`: **79 / 79 passed**
- **Live Execution Diagnostic (`mlp_baseline`, `B=16`, `N=100`, `warmup=20`, `trials=3` in fresh process):**
  - `run_id`: `run_20261222T155908Z_ffabef`
  - `status`: **`COMPLETED`**, `error`: `None`
  - `compatibility`: `{'compatible': True, 'reason': 'CUDA Graph capture succeeded.'}`
  - `decision`: `Normal CUDA` (`HIGH` confidence), `executed`: `Normal CUDA`, `actual_normal_ms`: `64.4398`, `output_validated`: `True`
- **Browser Visual Verification (`http://localhost:8501`):**
  - Verified Overview, Research Analytics, Cross-GPU Comparison, and Live Adaptive Execution pages via browser subagent (`visited_origins: http://localhost:8501`, `0` error banners, high-contrast light text on dark `#172033` metric cards).
- **Frozen Research Evidence Integrity:**
  - RTX 2050 frozen profile (`EE26800B61198A7BF4D99B4BF0969D3206D612C535D3D432BAD796D614F681C3`) and RTX 5060 Ti frozen profile (`22280D5B800A9701532285C35BCDDC633D9F11CEC44D3E23E36A2D243132DDB5`) verified unchanged.
