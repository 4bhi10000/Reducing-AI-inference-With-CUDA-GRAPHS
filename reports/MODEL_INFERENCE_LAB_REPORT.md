# Model Inference Lab — Integration & Validation Report

**Date:** 2026-12-22  
**Status:** **`IMPLEMENTED & VERIFIED`**  

---

## 1. Summary of Implementation

Integrated a unified **Model Inference Lab** page into the existing **Adaptive CUDA Dashboard** (`http://localhost:8501`) without introducing version labels or altering frozen research evidence:

- **Tab A — Pretrained Image Classification (`dashboard/components/model_inference_lab.py`, `dashboard/services/inference_lab_service.py`):**
  - Supports `JPG`, `JPEG`, `PNG`, and `WEBP` uploads via `Pillow 12.3.0`.
  - Uses official `torchvision 0.29.1+cu130` pretrained weights (`ResNet18_Weights.DEFAULT`, `MobileNet_V3_Small_Weights.DEFAULT`).
  - Supports safe `.pt`/`.pth`/`.ckpt` checkpoint uploads (`<= 250 MiB`, `torch.load(..., weights_only=True)`, strict `state_dict` validation; unverified provenance clearly labeled).
  - Supports `Normal`, `CUDA Graph`, and `Compare Both (Normal vs CUDA Graph)` with warmup outside capture, static input buffers, output equivalence validation (`rtol=1e-4, atol=1e-5`), Top-1 & Top-5 predictions, latency, throughput, and peak VRAM.
- **Tab B — Synthetic Tensor Workload Testing:**
  - Uses existing `mlp_baseline`, `cnn_baseline`, and `transformer_baseline` models with `Adaptive Selection` (real `V5AdaptiveExecutor`), `Normal CUDA`, or `CUDA Graph`.
- **Performance Comparison & Experiment History:**
  - Dark-themed Plotly charts for Normal vs Graph E2E latency + capture overhead and throughput.
  - Isolated run storage in `results/v5/dashboard_runs/` (`dashboard/services/result_service.py`) with filters by Model, GPU, and Execution Method.

---

## 2. Test & Live Diagnostic Results

- **CPU-Only Unit Tests (`CUDA_VISIBLE_DEVICES=""`):**
  - `tests/test_model_inference_lab.py` + `tests/test_v5_dashboard.py`: **14 / 14 passed** (`13.17s`)
  - `tests/v5`: **79 / 79 passed** (`5.87s`)
- **Controlled Live GPU Diagnostics (RTX 2050):**
  - `mobilenet_v3_small` (`Compare Both`, `N=20`, `warmup=10`, `trials=3`): `COMPLETED`, `normal_ms=387.159 ms`, `capture_ms=25.195 ms`, `graph_e2e_ms=49.505 ms`, `speedup=7.821x`, `peak_vram_mb=29.15 MiB`, `output_validated=True`
  - `mlp_baseline` (`Adaptive Selection`, `B=4, N=100`): `COMPLETED`, `CUDA Graph`, `5.356x`, `output_validated=True`
  - `cnn_baseline` (`Adaptive Selection`, `B=4, N=100`): `COMPLETED`, `CUDA Graph`, `6.724x`, `output_validated=True`
  - `transformer_baseline` (`Adaptive Selection`, `B=4, N=100`): `COMPLETED`, `CUDA Graph`, `5.238x`, `output_validated=True`

---

## 3. Unsupported / Experimental Scope

- Image classification models (`ResNet-18`, `MobileNetV3-Small`) are **not** in the calibrated V5 workload registry and are explicitly labeled `Uncalibrated (Experimental)`.
- `timm` is not installed (`torchvision` provides the supported vision models).
- Frozen RTX 2050 (`EE26800B...`) and RTX 5060 Ti (`22280D5B...`) calibration profiles and historical evidence remain untouched.
