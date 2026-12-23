# V5 Combined Dashboard — Validation Report

**Date:** 2026-12-22  
**Status:** **`VALIDATED`** (CPU-only tests + live execution diagnostic + browser UI verification passed)  

---

## 1. CPU-Only Validation (`CUDA_VISIBLE_DEVICES=""`)

- `tests/test_v5_dashboard.py`: **9 / 9 passed** (imports, RTX 2050 & RTX 5060 Ti evidence bundles, cross-GPU comparison, missing-file error handling, hardware mismatch safety, invalid config rejection, `LOW` confidence fallback, isolated run storage, frozen profile SHA-256s unchanged).
- `tests/v5`: **79 / 79 passed**.

---

## 2. Live Execution Diagnostic (Post-Repair)

- **Configuration:** `mlp_baseline`, `B=16`, `N=100`, `warmup=20`, `trials=3`
- **Run ID:** `run_20261222T155908Z_ffabef`
- **Result:** `status = COMPLETED`, `error = None`, `compat = CUDA Graph capture succeeded.`, `output_validated = True`, `actual_normal_ms = 64.4398`

---

## 3. Browser UI Verification (`http://localhost:8501`)

- Verified Overview, Research Analytics, Cross-GPU Comparison, and Live Adaptive Execution pages: `0` error banners, readable `#F8FAFC` / `#CBD5E1` text on `#0B1120` / `#172033` dark cards, and clean Plotly chart rendering.

---

## 4. Launch Command

```powershell
& "C:\Users\abhir\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m streamlit run dashboard/app.py
```
